import os
import sys
import csv
import re
import shutil
import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

# Fix Windows console encoding for Unicode/emojis
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.normpath(os.path.join(SCRIPT_DIR, ".."))

# -------------------------
# PATHS (supports both Models/ and models/ directory casing)
# -------------------------
HELMET_MODEL_CANDIDATES = [
    os.path.join(PROJECT_ROOT, "Models", "helmet.pt"),
    os.path.join(PROJECT_ROOT, "models", "helmet.pt"),
]
MODEL_PATH = next((p for p in HELMET_MODEL_CANDIDATES if os.path.exists(p)), HELMET_MODEL_CANDIDATES[0])

BASE_DIR = os.path.join(PROJECT_ROOT, "output", "cropped_photos")
CATEGORY = "Bikes_Motorcycles"
BIKE_DIR = os.path.join(BASE_DIR, CATEGORY)

# Helmet outputs (exact paths & schema preserved)
HELMET_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output", "helmet_results")
HELMET_CSV_PATH = os.path.join(PROJECT_ROOT, "output", "helmet_results.csv")

# Overloading outputs (exact paths & schema preserved)
OVERLOAD_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output", "overloading_results")
OVERLOAD_CSV_PATH = os.path.join(PROJECT_ROOT, "output", "overloading_results.csv")

POSITIONS_CSV = os.path.join(PROJECT_ROOT, "output", "vehicle_positions.csv")
METADATA_CSV = os.path.join(PROJECT_ROOT, "output", "crop_metadata.csv")

# -------------------------
# SHARED & MODULE THRESHOLDS
# -------------------------
RAW_PREDICT_CONF = 0.22               # Low raw floor so covered/abaya 3rd riders are visible
HELMET_CONF_THRES = 0.35              # Original helmet_detection.py confidence threshold
PRIMARY_RIDER_CONF = 0.44             # Standard threshold for Rider 1 & Rider 2 in overloading
ANCHOR_RIDER_CONF = 0.52              # Two strong anchor riders required before abaya 3rd-rider recovery
AGNOSTIC_NMS_IOU = 0.40               # Tighter class-agnostic NMS across with_helmet / without_helmet
CLEAN_OUTPUT_BEFORE_RUN = True

# Rider-spine corridor for overloading
SPINE_INSET_RATIO = 0.16
MAX_HEAD_Y_RATIO_IN_BIKE = 0.48
FALLBACK_MIN_X_RATIO = 0.18
FALLBACK_MAX_X_RATIO = 0.82
FALLBACK_MAX_Y_RATIO = 0.46

# Same-head deduplication thresholds for overloading
DUP_IOMIN_THRES = 0.45
DUP_SAME_ROW_Y_RATIO = 0.32
DUP_SAME_ROW_X_RATIO = 0.62

# Track-level temporal consensus for overloading
MIN_VIOLATION_FRAMES_LONG = 3
MIN_VIOLATION_RATIO_LONG = 0.35
MIN_VIOLATION_FRAMES_SHORT = 2
SINGLE_FRAME_MIN_CONF = 0.62


def load_neighbor_vehicles(positions_csv_path):
    """Loads motorcycles (class 4) and rickshaws (class 5) per frame for cross-vehicle bleed filtering."""
    neighbors_by_frame = {}
    if not os.path.exists(positions_csv_path):
        print(f"Warning: {positions_csv_path} not found; neighbor cross-filtering disabled.")
        return neighbors_by_frame

    try:
        df = pd.read_csv(positions_csv_path)
        df_sub = df[df["class"].isin([4, 5])]
        for _, row in df_sub.iterrows():
            f_idx = int(row["frame"])
            neighbors_by_frame.setdefault(f_idx, []).append({
                "id": int(row["id"]),
                "class": int(row["class"]),
                "x1": int(row["x1"]),
                "y1": int(row["y1"]),
                "x2": int(row["x2"]),
                "y2": int(row["y2"]),
                "cx": 0.5 * (float(row["x1"]) + float(row["x2"])),
            })
        print(f"Loaded {len(df_sub)} motorcycle/rickshaw records across {len(neighbors_by_frame)} frames.")
    except Exception as e:
        print(f"Warning: Could not parse {positions_csv_path}: {e}")

    return neighbors_by_frame


def load_crop_metadata(metadata_csv_path):
    """Maps (vehicle_id, filename) -> original unpadded bike box and crop offsets."""
    meta_map = {}
    if not os.path.exists(metadata_csv_path):
        print(f"Warning: {metadata_csv_path} not found; falling back to proportional crop margins.")
        return meta_map

    try:
        df = pd.read_csv(metadata_csv_path)
        for _, row in df.iterrows():
            key = (str(row["vehicle_id"]).strip(), str(row["filename"]).strip())
            meta_map[key] = {
                "orig_x1": int(row["orig_x1"]),
                "orig_y1": int(row["orig_y1"]),
                "orig_x2": int(row["orig_x2"]),
                "orig_y2": int(row["orig_y2"]),
                "crop_x1": int(row["crop_x1"]),
                "crop_y1": int(row["crop_y1"]),
                "crop_x2": int(row["crop_x2"]),
                "crop_y2": int(row["crop_y2"]),
            }
        print(f"Loaded crop metadata for {len(meta_map)} images.")
    except Exception as e:
        print(f"Warning: Could not parse {metadata_csv_path}: {e}")

    return meta_map


def parse_numeric_track_id(id_folder):
    match = re.search(r"(\d+)$", id_folder)
    return int(match.group(1)) if match else None


def parse_frame_idx(filename):
    match = re.search(r"frame(\d+)", filename)
    return int(match.group(1)) if match else None


def is_asphalt_shadow(img_bgr, box, rel_x_norm):
    """Detects flat, low-saturation road shadows cast onto asphalt near outer bike edges."""
    x1, y1, x2, y2 = box
    patch = img_bgr[max(0, y1):max(1, y2), max(0, x1):max(1, x2)]
    if patch.size == 0:
        return False

    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    mean_s = float(np.mean(hsv[:, :, 1]))

    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    mean_grad = float(np.mean(np.hypot(gx, gy)))

    near_outer_margin = (rel_x_norm < 0.27) or (rel_x_norm > 0.73)
    if near_outer_margin and mean_s < 32.0 and mean_grad < 25.0:
        return True
    if mean_s < 24.0 and mean_grad < 16.0:
        return True
    return False


def deduplicate_same_head(candidates):
    """Suppresses nested ear/cap boxes and horizontal head-splits at the same vertical height."""
    sorted_cands = sorted(candidates, key=lambda c: c[4], reverse=True)
    kept = []
    rejected = []

    for cand in sorted_cands:
        x1, y1, x2, y2, conf, label, rel_x_norm = cand
        c_area = float(max(1, (x2 - x1) * (y2 - y1)))
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)

        dup_reason = None
        for kx1, ky1, kx2, ky2, kconf, klabel, _ in kept:
            k_area = float(max(1, (kx2 - kx1) * (ky2 - ky1)))
            kcx, kcy = 0.5 * (kx1 + kx2), 0.5 * (ky1 + ky2)

            ix1, iy1 = max(x1, kx1), max(y1, ky1)
            ix2, iy2 = min(x2, kx2), min(y2, ky2)
            inter = float(max(0, ix2 - ix1) * max(0, iy2 - iy1))

            iou = inter / max(1.0, c_area + k_area - inter)
            iomin = inter / max(1.0, min(c_area, k_area))

            if iou >= 0.38 or iomin >= DUP_IOMIN_THRES:
                dup_reason = "dup_nest"
                break

            min_w = float(max(1, min(x2 - x1, kx2 - kx1)))
            min_h = float(max(1, min(y2 - y1, ky2 - ky1)))
            if abs(cy - kcy) < (DUP_SAME_ROW_Y_RATIO * min_h) and abs(cx - kcx) < (DUP_SAME_ROW_X_RATIO * min_w):
                dup_reason = "dup_split"
                break

        if dup_reason is not None:
            rejected.append((x1, y1, x2, y2, conf, label, dup_reason))
        else:
            kept.append(cand)

    return kept, rejected


def draw_overloading_annotations(img, valid_riders, filtered_heads, core_box):
    """Draws core bike corridor, kept riders, and rejected bleed/duplicate boxes."""
    annotated = img.copy()
    h, w = annotated.shape[:2]

    cx1, cy1, cx2, cy2 = core_box
    cv2.rectangle(annotated, (cx1, cy1), (cx2, cy2), (255, 220, 0), 1)

    for fx1, fy1, fx2, fy2, fconf, flabel, reason in filtered_heads:
        cv2.rectangle(annotated, (fx1, fy1), (fx2, fy2), (160, 160, 160), 1)
        cv2.putText(
            annotated,
            f"IGN:{reason}",
            (fx1, max(14, fy1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (180, 180, 180),
            1,
        )

    rider_colors = [
        (0, 255, 0),
        (255, 180, 0),
        (0, 0, 255),
        (255, 0, 255),
        (0, 255, 255),
    ]

    for idx, (x1, y1, x2, y2, conf, label) in enumerate(valid_riders):
        color = rider_colors[idx % len(rider_colors)]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        short_lbl = "NoHelmet" if "without" in label.lower() or "no" in label.lower() else "Helmet"
        tag = f"R{idx + 1}:{short_lbl} {conf * 100:.0f}%"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
        cv2.rectangle(annotated, (x1, max(0, y1 - 18)), (x1 + tw + 6, y1), color, -1)
        cv2.putText(
            annotated,
            tag,
            (x1 + 3, max(13, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (0, 0, 0),
            1,
        )

    count = len(valid_riders)
    banner_h = 34
    if count >= 3:
        banner_bg = (0, 0, 200)
        banner_text = f"OVERLOADING ({count} RIDERS)"
    elif count == 2:
        banner_bg = (180, 100, 20)
        banner_text = "DOUBLE RIDING (2 RIDERS)"
    elif count == 1:
        banner_bg = (30, 140, 30)
        banner_text = "SOLO RIDER (1)"
    else:
        banner_bg = (70, 70, 70)
        banner_text = "NO RIDER DETECTED (0)"

    cv2.rectangle(annotated, (0, 0), (w, banner_h), banner_bg, -1)
    cv2.putText(annotated, banner_text, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 2)
    return annotated


def main():
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Helmet/Head model not found at {MODEL_PATH}")
        sys.exit(1)

    if not os.path.isdir(BIKE_DIR):
        print(f"Error: Bikes_Motorcycles folder not found at {BIKE_DIR}")
        sys.exit(1)

    if CLEAN_OUTPUT_BEFORE_RUN:
        for d in (HELMET_OUTPUT_DIR, OVERLOAD_OUTPUT_DIR):
            if os.path.exists(d):
                try:
                    shutil.rmtree(d)
                except PermissionError as e:
                    print(f"Warning: Could not clean {d} ({e}); overwriting in place.")

    os.makedirs(HELMET_OUTPUT_DIR, exist_ok=True)
    os.makedirs(OVERLOAD_OUTPUT_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(HELMET_CSV_PATH), exist_ok=True)

    print(f"Loading shared head/helmet detector (single-pass): {MODEL_PATH}")
    model = YOLO(MODEL_PATH)

    neighbors_by_frame = load_neighbor_vehicles(POSITIONS_CSV)
    crop_meta = load_crop_metadata(METADATA_CSV)

    id_folders = sorted([
        f for f in os.listdir(BIKE_DIR)
        if os.path.isdir(os.path.join(BIKE_DIR, f)) and f.startswith("id_")
    ])

    if not id_folders:
        print(f"No id_ folders found in {BIKE_DIR}")
        sys.exit(0)

    helmet_csv_file = open(HELMET_CSV_PATH, "w", newline="", encoding="utf-8")
    helmet_writer = csv.writer(helmet_csv_file)
    helmet_writer.writerow(["vehicle_id", "image_name", "helmet_status", "confidence", "x1", "y1", "x2", "y2"])

    total_helmet_images = 0
    total_helmet_violations = 0

    all_overload_records = []
    total_filtered_bleed = 0
    track_diag = []

    for id_folder in id_folders:
        folder_path = os.path.join(BIKE_DIR, id_folder)
        overload_id_dir = os.path.join(OVERLOAD_OUTPUT_DIR, id_folder)
        os.makedirs(overload_id_dir, exist_ok=True)

        # Preserve exact vehicle_id formatting expected by helmet_results.csv consumers
        try:
            helmet_vehicle_id = int(id_folder.replace("id_", ""))
        except ValueError:
            helmet_vehicle_id = id_folder

        target_tid = parse_numeric_track_id(id_folder)
        img_files = sorted([
            f for f in os.listdir(folder_path)
            if f.lower().endswith((".jpg", ".png", ".jpeg")) and "plate" not in f.lower()
        ])

        helmet_images_processed = 0
        helmet_detected_count = 0
        no_helmet_count = 0
        track_overload_records = []

        for filename in img_files:
            img_path = os.path.join(folder_path, filename)
            img = cv2.imread(img_path)
            if img is None:
                print(f"  [WARN] Could not load image: {id_folder}/{filename}")
                continue

            img_h, img_w = img.shape[:2]

            # =========================================================
            # SINGLE SHARED YOLO FORWARD PASS
            # =========================================================
            results = model.predict(
                img,
                conf=RAW_PREDICT_CONF,
                iou=AGNOSTIC_NMS_IOU,
                agnostic_nms=True,
                verbose=False,
            )
            boxes = results[0].boxes if results else None

            raw_dets = []
            if boxes is not None and len(boxes) > 0:
                for b in boxes:
                    x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
                    conf = float(b.conf[0])
                    cls_id = int(b.cls[0])
                    label = str(model.names.get(cls_id, f"class_{cls_id}"))
                    raw_dets.append((x1, y1, x2, y2, conf, label))

            # =========================================================
            # BRANCH A: HELMET DETECTION (conf >= 0.35, identical output)
            # =========================================================
            helmet_annotated = img.copy()
            valid_helmet_dets = []
            for x1, y1, x2, y2, conf, label in raw_dets:
                if conf < HELMET_CONF_THRES:
                    continue
                det_center_y = (y1 + y2) / 2.0
                det_center_x = (x1 + x2) / 2.0
                if det_center_y > (img_h * 0.60):
                    continue
                if det_center_x < (img_w * 0.04) or det_center_x > (img_w * 0.96):
                    continue
                valid_helmet_dets.append((x1, y1, x2, y2, conf, label))

            if valid_helmet_dets:
                helmet_detected = False
                best_confidence = 0.0
                best_box = (0, 0, 0, 0)
                for x1, y1, x2, y2, conf, label in valid_helmet_dets:
                    is_with_helmet = "with" in label.lower() and "without" not in label.lower()
                    if conf > best_confidence:
                        best_confidence = conf
                        helmet_detected = is_with_helmet
                        best_box = (x1, y1, x2, y2)

                    color = (0, 255, 0) if is_with_helmet else (0, 0, 255)
                    cv2.rectangle(helmet_annotated, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(
                        helmet_annotated,
                        f"{label} {conf:.2f}",
                        (x1, max(y1 - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        color,
                        2,
                    )

                h_status = "with_helmet" if helmet_detected else "without_helmet"
                bx1, by1, bx2, by2 = best_box
                helmet_writer.writerow([helmet_vehicle_id, filename, h_status, best_confidence, bx1, by1, bx2, by2])

                if helmet_detected:
                    helmet_detected_count += 1
                else:
                    no_helmet_count += 1
                    total_helmet_violations += 1

                helmet_id_out = os.path.join(HELMET_OUTPUT_DIR, CATEGORY, id_folder)
                os.makedirs(helmet_id_out, exist_ok=True)
                cv2.imwrite(os.path.join(helmet_id_out, f"helmet_{filename}"), helmet_annotated)
            else:
                helmet_writer.writerow([helmet_vehicle_id, filename, "no_detection", 0, None, None, None, None])

            helmet_images_processed += 1
            total_helmet_images += 1

            # =========================================================
            # BRANCH B: OVERLOADING DETECTION (conf >= 0.22 + corridor & consensus)
            # =========================================================
            frame_idx = parse_frame_idx(filename)
            meta = crop_meta.get((id_folder, filename))

            if meta is not None:
                rel_x1 = max(0, meta["orig_x1"] - meta["crop_x1"])
                rel_y1 = max(0, meta["orig_y1"] - meta["crop_y1"])
                rel_x2 = min(img_w, meta["orig_x2"] - meta["crop_x1"])
                rel_y2 = min(img_h, meta["orig_y2"] - meta["crop_y1"])

                bike_w = max(1, rel_x2 - rel_x1)
                bike_h = max(1, rel_y2 - rel_y1)
                inset_x = int(bike_w * SPINE_INSET_RATIO)

                core_x1 = max(0, rel_x1 + inset_x)
                core_x2 = min(img_w, rel_x2 - inset_x)
                core_y1 = 0
                core_y2 = min(img_h, rel_y1 + int(bike_h * MAX_HEAD_Y_RATIO_IN_BIKE))
                target_abs_cx = 0.5 * (meta["orig_x1"] + meta["orig_x2"])
            else:
                rel_x1, rel_x2 = 0, img_w
                bike_w = max(1, img_w)
                core_x1 = int(img_w * FALLBACK_MIN_X_RATIO)
                core_x2 = int(img_w * FALLBACK_MAX_X_RATIO)
                core_y1 = 0
                core_y2 = int(img_h * FALLBACK_MAX_Y_RATIO)
                target_abs_cx = None

            spatial_candidates = []
            filtered_heads = []

            for x1, y1, x2, y2, conf, label in raw_dets:
                bw = max(1, x2 - x1)
                bh = max(1, y2 - y1)
                hx = 0.5 * (x1 + x2)
                hy = 0.5 * (y1 + y2)
                rel_x_norm = (hx - rel_x1) / float(bike_w)

                if y1 <= 2 and (bw / float(bh)) > 1.30:
                    filtered_heads.append((x1, y1, x2, y2, conf, label, "top_clip"))
                    total_filtered_bleed += 1
                    continue

                if hx < core_x1 or hx > core_x2:
                    filtered_heads.append((x1, y1, x2, y2, conf, label, "edge_x"))
                    total_filtered_bleed += 1
                    continue
                if hy > core_y2:
                    filtered_heads.append((x1, y1, x2, y2, conf, label, "low_y"))
                    total_filtered_bleed += 1
                    continue

                if is_asphalt_shadow(img, (x1, y1, x2, y2), rel_x_norm):
                    filtered_heads.append((x1, y1, x2, y2, conf, label, "shadow"))
                    total_filtered_bleed += 1
                    continue

                is_neighbor_bleed = False
                if meta is not None and frame_idx is not None and frame_idx in neighbors_by_frame and target_abs_cx is not None:
                    abs_hx = meta["crop_x1"] + hx
                    abs_hy = meta["crop_y1"] + hy
                    dist_to_target = abs(abs_hx - target_abs_cx)

                    for nb in neighbors_by_frame[frame_idx]:
                        if target_tid is not None and nb["id"] == target_tid:
                            continue
                        if nb["x1"] <= abs_hx <= nb["x2"] and nb["y1"] <= abs_hy <= nb["y2"]:
                            if nb["class"] == 5 or abs(abs_hx - nb["cx"]) < dist_to_target:
                                is_neighbor_bleed = True
                                reason_tag = f"rick_{nb['id']}" if nb["class"] == 5 else f"bike_{nb['id']}"
                                filtered_heads.append((x1, y1, x2, y2, conf, label, reason_tag))
                                total_filtered_bleed += 1
                                break

                if is_neighbor_bleed:
                    continue

                spatial_candidates.append((x1, y1, x2, y2, conf, label, rel_x_norm))

            deduped_cands, dup_rejected = deduplicate_same_head(spatial_candidates)
            filtered_heads.extend(dup_rejected)
            total_filtered_bleed += len(dup_rejected)

            primary_riders = [c for c in deduped_cands if c[4] >= PRIMARY_RIDER_CONF]
            strong_anchors = [c for c in primary_riders if c[4] >= ANCHOR_RIDER_CONF]

            valid_riders = [(c[0], c[1], c[2], c[3], c[4], c[5]) for c in primary_riders]
            if len(strong_anchors) >= 2:
                for c in deduped_cands:
                    if RAW_PREDICT_CONF <= c[4] < PRIMARY_RIDER_CONF:
                        if 0.24 <= c[6] <= 0.76:
                            valid_riders.append((c[0], c[1], c[2], c[3], c[4], c[5]))
                        else:
                            filtered_heads.append((c[0], c[1], c[2], c[3], c[4], c[5], "low_edge"))
                            total_filtered_bleed += 1
            else:
                for c in deduped_cands:
                    if c[4] < PRIMARY_RIDER_CONF:
                        filtered_heads.append((c[0], c[1], c[2], c[3], c[4], c[5], "low_conf"))
                        total_filtered_bleed += 1

            valid_riders.sort(key=lambda r: r[0])
            rider_count = len(valid_riders)
            frame_violation = rider_count >= 3

            if rider_count >= 3:
                frame_status = "overloading_frame"
            elif rider_count == 2:
                frame_status = "double_riding"
            elif rider_count == 1:
                frame_status = "solo_rider"
            else:
                frame_status = "no_rider"

            overload_annotated = draw_overloading_annotations(
                img, valid_riders, filtered_heads, (core_x1, core_y1, core_x2, core_y2)
            )
            overload_out_path = os.path.join(overload_id_dir, f"annotated_{filename}")
            cv2.imwrite(overload_out_path, overload_annotated)

            mean_conf = (sum(r[4] for r in valid_riders) / rider_count) if rider_count > 0 else 0.0
            conf_str = ";".join([f"{r[4]:.2f}" for r in valid_riders])
            lbl_str = ";".join([r[5] for r in valid_riders])
            box_str = ";".join([f"{r[0]},{r[1]},{r[2]},{r[3]}" for r in valid_riders])

            track_overload_records.append({
                "vehicle_id": id_folder,
                "filename": filename,
                "rider_count": rider_count,
                "frame_status": frame_status,
                "frame_violation": frame_violation,
                "filtered_bleed_count": len(filtered_heads),
                "mean_conf": round(mean_conf, 3),
                "labels": lbl_str,
                "confidences": conf_str,
                "boxes": box_str,
                "annotated_path": overload_out_path,
                "source_path": img_path,
            })

        # Track-level temporal consensus for overloading
        violation_frames = [r for r in track_overload_records if r["frame_violation"]]
        total_track_frames = len(track_overload_records)
        v_count = len(violation_frames)
        v_ratio = (v_count / float(total_track_frames)) if total_track_frames > 0 else 0.0
        v_mean_conf = (sum(r["mean_conf"] for r in violation_frames) / v_count) if v_count > 0 else 0.0

        if total_track_frames >= 4:
            track_confirmed = (v_count >= MIN_VIOLATION_FRAMES_LONG and v_ratio >= MIN_VIOLATION_RATIO_LONG)
        elif total_track_frames >= 2:
            track_confirmed = (v_count >= MIN_VIOLATION_FRAMES_SHORT)
        elif total_track_frames == 1:
            track_confirmed = (v_count == 1 and violation_frames[0]["mean_conf"] >= SINGLE_FRAME_MIN_CONF)
        else:
            track_confirmed = False

        if v_count > 0:
            track_diag.append((v_ratio, v_count, total_track_frames, v_mean_conf, id_folder, track_confirmed))

        for r in track_overload_records:
            r["track_confirmed_violation"] = track_confirmed
            r["track_violation_frames"] = v_count
            r["track_total_frames"] = total_track_frames
            all_overload_records.append(r)

    helmet_csv_file.close()

    with open(OVERLOAD_CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "vehicle_id", "filename", "rider_count", "frame_status",
            "track_confirmed_violation", "track_violation_frames", "track_total_frames",
            "filtered_bleed_count", "mean_conf", "labels", "confidences", "boxes",
            "annotated_path", "source_path"
        ])
        for r in all_overload_records:
            writer.writerow([
                r["vehicle_id"], r["filename"], r["rider_count"], r["frame_status"],
                r["track_confirmed_violation"], r["track_violation_frames"], r["track_total_frames"],
                r["filtered_bleed_count"], r["mean_conf"], r["labels"], r["confidences"], r["boxes"],
                r["annotated_path"], r["source_path"]
            ])

    confirmed_bikes = sorted({r["vehicle_id"] for r in all_overload_records if r["track_confirmed_violation"]})
    fluke_bikes = sorted({
        r["vehicle_id"] for r in all_overload_records
        if r["frame_violation"] and not r["track_confirmed_violation"]
    })

    print("\n" + "=" * 68)
    print("SINGLE-PASS HELMET & OVERLOADING DETECTION COMPLETE")
    print("=" * 68)
    print(f"Total bike tracks evaluated          : {len(id_folders)}")
    print(f"Total bike crops evaluated (1x pass) : {total_helmet_images}")
    print(f"Helmet frame violations (<0.35 excl) : {total_helmet_violations} -> {HELMET_CSV_PATH}")
    print(f"Filtered duplicate/shadow/bleed heads: {total_filtered_bleed}")
    print(f"Transient multi-frame flukes blocked : {len(fluke_bikes)} bikes")
    print(f"Confirmed overloading bike challans  : {len(confirmed_bikes)} bikes -> {confirmed_bikes}")
    print(f"Overloading CSV saved at             : {OVERLOAD_CSV_PATH}")

    print("\nCandidate Tracks with >=1 Overloading Frame (Diagnostic Breakdown):")
    track_diag.sort(key=lambda x: (x[5], x[0], x[1]), reverse=True)
    for vr, vc, tc, mc, vid, conf_flag in track_diag:
        print(
            f"  {vid:<34} | Frames:{vc}/{tc} ({vr*100:>5.1f}%) | "
            f"MeanConf:{mc:.2f} | CHALLAN:{conf_flag}"
        )


if __name__ == "__main__":
    main()