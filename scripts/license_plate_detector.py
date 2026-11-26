import os
import sys
import cv2
import re
import math
import logging
import numpy as np
import pandas as pd
from ultralytics import YOLO

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# ----------------------------------------------------------------------
# CONFIGURATION
# ----------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.normpath(os.path.join(SCRIPT_DIR, "../output/cropped_photos"))
METADATA_CSV = os.path.normpath(os.path.join(SCRIPT_DIR, "../output/crop_metadata.csv"))
POSITIONS_CSV = os.path.normpath(os.path.join(SCRIPT_DIR, "../output/vehicle_positions.csv"))

LPD_CANDIDATES = [
    os.path.normpath(os.path.join(SCRIPT_DIR, "../Models/plate_detector.pt")),
    os.path.normpath(os.path.join(SCRIPT_DIR, "../models/plate_detector.pt")),
]
LPD_MODEL_PATH = next((p for p in LPD_CANDIDATES if os.path.exists(p)), LPD_CANDIDATES[0])

CONFIDENCE_THRESHOLD = 0.35
TOP_K_CROPS = 3                      # Save top 3 sharpest/largest candidate crops for multi-frame OCR voting
MIN_PLATE_WIDTH_PX = 28              # Ignore tiny distant plates too small for character recognition
MIN_PLATE_HEIGHT_PX = 12
TARGET_BOX_MARGIN_RATIO = 0.08       # Allow slight margin around target vehicle's unpadded box
EXCLUDED_VIDEO_TAGS = ("back", "rear")


def parse_numeric_track_id(vehicle_id):
    match = re.search(r"(\d+)$", str(vehicle_id))
    return int(match.group(1)) if match else None


def parse_frame_idx(filename):
    match = re.search(r"frame(\d+)", str(filename))
    return int(match.group(1)) if match else None


def compute_sharpness(img_bgr):
    if img_bgr is None or img_bgr.size == 0:
        return 0.0
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def score_plate_candidate(conf, plate_crop):
    """
    Combines detector confidence, pixel area (readability), and Laplacian sharpness
    so close-up crisp frames beat distant blurry frames with slightly higher raw conf.
    """
    h, w = plate_crop.shape[:2]
    area = float(w * h)
    sharpness = compute_sharpness(plate_crop)
    size_factor = min(2.2, max(0.5, math.sqrt(area) / 48.0))
    sharp_factor = min(1.5, max(0.75, math.log1p(sharpness) / 5.2))
    return conf * size_factor * sharp_factor


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    print("Starting Target-Aware Multi-Crop License Plate Extraction...")
    if not os.path.exists(LPD_MODEL_PATH):
        print(f"Error: Plate detector weights not found at {LPD_MODEL_PATH}")
        return

    try:
        model = YOLO(LPD_MODEL_PATH)
        print(f"Loaded LPD Model: {LPD_MODEL_PATH}")
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    crop_meta = {}
    if os.path.exists(METADATA_CSV):
        try:
            df_meta = pd.read_csv(METADATA_CSV)
            for _, row in df_meta.iterrows():
                crop_meta[(str(row["vehicle_id"]).strip(), str(row["filename"]).strip())] = {
                    "orig_x1": int(row["orig_x1"]),
                    "orig_y1": int(row["orig_y1"]),
                    "orig_x2": int(row["orig_x2"]),
                    "orig_y2": int(row["orig_y2"]),
                    "crop_x1": int(row["crop_x1"]),
                    "crop_y1": int(row["crop_y1"]),
                }
        except Exception as e:
            print(f"Warning: Could not load crop_metadata.csv ({e}); using fallback box checks.")

    vehicles_by_frame = {}
    if os.path.exists(POSITIONS_CSV):
        try:
            df_pos = pd.read_csv(POSITIONS_CSV)
            for _, row in df_pos.iterrows():
                vehicles_by_frame.setdefault(int(row["frame"]), []).append({
                    "id": int(row["id"]),
                    "x1": int(row["x1"]),
                    "y1": int(row["y1"]),
                    "x2": int(row["x2"]),
                    "y2": int(row["y2"]),
                    "cx": 0.5 * (float(row["x1"]) + float(row["x2"])),
                    "cy": 0.5 * (float(row["y1"]) + float(row["y2"])),
                })
        except Exception as e:
            print(f"Warning: Could not load vehicle_positions.csv ({e}).")

    total_vehicles = 0
    total_plates_found = 0

    for category in sorted(os.listdir(BASE_DIR)):
        cat_path = os.path.join(BASE_DIR, category)
        if not os.path.isdir(cat_path):
            continue

        print(f"\n--- Category: {category} ---")

        for vehicle_id in sorted(os.listdir(cat_path)):
            vehicle_path = os.path.join(cat_path, vehicle_id)
            if not os.path.isdir(vehicle_path):
                continue

            # Clean stale candidate crops from prior runs
            for old_fn in os.listdir(vehicle_path):
                if old_fn == "BEST_PLATE_CROP.jpg" or old_fn.startswith("PLATE_CAND_"):
                    try:
                        os.remove(os.path.join(vehicle_path, old_fn))
                    except OSError:
                        pass

            if any(tag in vehicle_id.lower() for tag in EXCLUDED_VIDEO_TAGS):
                continue

            total_vehicles += 1
            target_tid = parse_numeric_track_id(vehicle_id)

            images = sorted([
                f for f in os.listdir(vehicle_path)
                if f.lower().endswith((".jpg", ".jpeg", ".png"))
                and "plate" not in f.lower()
                and "best" not in f.lower()
                and "windshield" not in f.lower()
            ])
            if not images:
                continue

            candidates = []

            for img_file in images:
                img_path = os.path.join(vehicle_path, img_file)
                frame_img = cv2.imread(img_path)
                if frame_img is None:
                    continue

                h, w = frame_img.shape[:2]
                frame_idx = parse_frame_idx(img_file)
                meta = crop_meta.get((vehicle_id, img_file))

                # Unpadded target vehicle box inside the padded crop
                if meta is not None:
                    orig_w = max(1, meta["orig_x2"] - meta["orig_x1"])
                    orig_h = max(1, meta["orig_y2"] - meta["orig_y1"])
                    mx = int(orig_w * TARGET_BOX_MARGIN_RATIO)
                    my = int(orig_h * TARGET_BOX_MARGIN_RATIO)
                    tx1 = max(0, meta["orig_x1"] - meta["crop_x1"] - mx)
                    ty1 = max(0, meta["orig_y1"] - meta["crop_y1"] - my)
                    tx2 = min(w, meta["orig_x2"] - meta["crop_x1"] + mx)
                    ty2 = min(h, meta["orig_y2"] - meta["crop_y1"] + my)
                    target_abs_cx = 0.5 * (meta["orig_x1"] + meta["orig_x2"])
                    target_abs_cy = 0.5 * (meta["orig_y1"] + meta["orig_y2"])
                else:
                    tx1, ty1 = int(w * 0.08), int(h * 0.12)
                    tx2, ty2 = int(w * 0.92), int(h * 0.96)
                    target_abs_cx, target_abs_cy = None, None

                results = model.predict(frame_img, conf=CONFIDENCE_THRESHOLD, verbose=False)
                if not results:
                    continue

                for result in results:
                    for box in result.boxes:
                        conf = float(box.conf[0])
                        bx1, by1, bx2, by2 = box.xyxy[0].tolist()
                        bw, bh = bx2 - bx1, by2 - by1
                        bcx, bcy = 0.5 * (bx1 + bx2), 0.5 * (by1 + by2)

                        if bw < MIN_PLATE_WIDTH_PX or bh < MIN_PLATE_HEIGHT_PX:
                            continue

                        # 1. Plate center must lie inside THIS vehicle's unpadded box (allows front/rear bumpers!)
                        if not (tx1 <= bcx <= tx2 and ty1 <= bcy <= ty2):
                            continue

                        # 2. Reject plates belonging to a closer neighbor/trailing vehicle in padded overlap
                        is_neighbor_plate = False
                        if meta is not None and frame_idx is not None and frame_idx in vehicles_by_frame and target_abs_cx is not None:
                            abs_px = meta["crop_x1"] + bcx
                            abs_py = meta["crop_y1"] + bcy
                            dist_target = math.hypot(abs_px - target_abs_cx, abs_py - target_abs_cy)
                            for nb in vehicles_by_frame[frame_idx]:
                                if target_tid is not None and nb["id"] == target_tid:
                                    continue
                                if nb["x1"] <= abs_px <= nb["x2"] and nb["y1"] <= abs_py <= nb["y2"]:
                                    dist_nb = math.hypot(abs_px - nb["cx"], abs_py - nb["cy"])
                                    if dist_nb < dist_target:
                                        is_neighbor_plate = True
                                        break
                        if is_neighbor_plate:
                            continue

                        # Asymmetric padding so edge characters & two-line bottom digits are never clipped
                        pad_x = max(6, int(bw * 0.12))
                        pad_y = max(5, int(bh * 0.10))
                        cx1 = max(0, int(bx1) - pad_x)
                        cy1 = max(0, int(by1) - pad_y)
                        cx2 = min(w, int(bx2) + pad_x)
                        cy2 = min(h, int(by2) + pad_y)

                        crop = frame_img[cy1:cy2, cx1:cx2]
                        if crop.size == 0:
                            continue

                        q_score = score_plate_candidate(conf, crop)
                        candidates.append((q_score, conf, img_file, crop))

            if candidates:
                candidates.sort(key=lambda x: x[0], reverse=True)
                # Keep distinct frames up to TOP_K_CROPS
                selected = []
                used_frames = set()
                for q_score, conf, img_file, crop in candidates:
                    if img_file in used_frames:
                        continue
                    used_frames.add(img_file)
                    selected.append((q_score, conf, img_file, crop))
                    if len(selected) >= TOP_K_CROPS:
                        break

                for idx, (q_score, conf, img_file, crop) in enumerate(selected, 1):
                    out_name = "BEST_PLATE_CROP.jpg" if idx == 1 else f"PLATE_CAND_{idx}.jpg"
                    cv2.imwrite(os.path.join(vehicle_path, out_name), crop)

                total_plates_found += 1
                best_conf = selected[0][1]
                print(f"  [OK] {vehicle_id}: Saved {len(selected)} plate crop(s) (Best Conf: {best_conf:.2f})")
            else:
                print(f"  [--] {vehicle_id}: No valid target-vehicle plate found.")

    print("\n" + "=" * 56)
    print(f"Processed {total_vehicles} vehicles. Extracted plates for {total_plates_found} tracks.")


if __name__ == "__main__":
    main()