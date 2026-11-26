import sys
import os
import csv
import cv2
import re
import math
import shutil
import numpy as np
import pandas as pd
from ultralytics import YOLO

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# -------------------------
# PATHS
# -------------------------
SEATBELT_CANDIDATES = [
    os.path.normpath(os.path.join(SCRIPT_DIR, "../models/yolov8m_seatbelt_best.pt")),
    os.path.normpath(os.path.join(SCRIPT_DIR, "../Models/yolov8m_seatbelt_best.pt")),
]
WINDSHIELD_CANDIDATES = [
    os.path.normpath(os.path.join(SCRIPT_DIR, "../models/yolov8s_windshield_best.pt")),
    os.path.normpath(os.path.join(SCRIPT_DIR, "../Models/yolov8s_windshield_best.pt")),
]

MODEL_PATH = next((p for p in SEATBELT_CANDIDATES if os.path.exists(p)), SEATBELT_CANDIDATES[0])
WINDSHIELD_MODEL_PATH = next((p for p in WINDSHIELD_CANDIDATES if os.path.exists(p)), WINDSHIELD_CANDIDATES[0])

BASE_DIR = os.path.normpath(os.path.join(SCRIPT_DIR, "../output/cropped_photos"))
WS_CACHE_DIR = os.path.normpath(os.path.join(SCRIPT_DIR, "../output/windshield_crops"))
OUTPUT_DIR = os.path.normpath(os.path.join(SCRIPT_DIR, "../output/seatbelt_results"))
CSV_PATH = os.path.normpath(os.path.join(SCRIPT_DIR, "../output/seatbelt_results.csv"))
POSITIONS_CSV = os.path.normpath(os.path.join(SCRIPT_DIR, "../output/vehicle_positions.csv"))
METADATA_CSV = os.path.normpath(os.path.join(SCRIPT_DIR, "../output/crop_metadata.csv"))

# =========================================================
# SEATBELT TUNING KNOBS (Driver + Front Passenger + Anti-Bleed)
# =========================================================
CONF_THRES = 0.41                     # Cuts 0.39 buckled-driver false positives (BKX-513, ARE-227)
OCCUPANT_VISIBILITY_CONF = 0.22       # Kept identical for frozen tinted-windshield occupant veto
NMS_IOU_THRES = 0.45
WINDSHIELD_GATE_PADDING = 0.08        # 8% margin around windshield for pillar belt anchors
MIN_WINDSHIELD_CONTAINMENT = 0.45     # Min fraction of seatbelt box inside windshield gate

# Front-seat lateral zones inside windshield (Pakistan RHD: Driver = left half, Passenger = right half)
ENFORCE_BOTH_FRONT_SEATS = True       # Cites unbuckled Driver OR unbuckled Front Passenger
DRIVER_X_RANGE = (0.06, 0.50)         # Right-hand driver seat (left half of front-view glass)
PASSENGER_X_RANGE = (0.50, 0.94)      # Front-left passenger seat (right half of front-view glass)

# Vertical occupant torso corridor (blocks low dashboard clutter & top windshield sticker banners)
MIN_TORSO_CY_RATIO = 0.12
MAX_TORSO_CY_RATIO = 0.72
MIN_TORSO_HEIGHT_RATIO = 0.22

# Gentle pitch-black glass void guard (allows dark shalwar kameez while blocking empty dark glass)
MIN_VOID_BRIGHTNESS_V = 26.0
MIN_VOID_CONTRAST_STD = 8.0

# Diagonal seatbelt strap verification (vetoes false no-seatbelt when a clear diagonal strap is visible)
ENABLE_DIAGONAL_STRAP_VETO = True
STRAP_CONTRAST_RATIO_THRES = 1.42     # Catches lower-contrast beige straps on grey/dark shirts
STRAP_MIN_EDGE_STRENGTH = 24.0

# Upstream vehicle/glass sanity guards (blocks misclassified rickshaws & behind-ambulance Bolan bleed)
MAX_CAR_ASPECT_RATIO = 1.38           # Rejects tall/narrow auto-rickshaws misclassified into Cars/
MIN_WS_TO_VEHICLE_WIDTH_RATIO = 0.45  # Blocks smaller windshields of background Bolans behind ambulances

# Track-level per-seat temporal consensus
MIN_VIOLATION_FRAMES = 2              # Require >= 2 frames of violation on the SAME seat (driver or passenger)
MIN_VIOLATION_RATIO = 0.28            # At least 28% of valid frames in longer tracks
SINGLE_FRAME_MIN_CONF = 0.65          # Single-frame override allowed ONLY when track has <= 2 valid frames

USE_CACHED_WINDSHIELDS = True
CLEAN_OUTPUT_BEFORE_RUN = True
EXCLUDED_VIDEO_TAGS = ("back", "rear")
REQUIRE_FRONT_TAG = True
REQUIRED_FRONT_TAGS = ("front",)

WINDSHIELD_CONF_THRES = 0.40
MAX_BOX_CENTER_Y_RATIO = 0.75
MAX_BOX_AREA_RATIO = 0.55


def load_cached_windshields(cache_dir):
    candidates = [
        os.path.join(cache_dir, "windshield_metadata.csv"),
        os.path.join(cache_dir, "windshield_metadata_latest.csv"),
    ]
    existing = [p for p in candidates if os.path.exists(p)]
    if not existing:
        return None
    chosen = max(existing, key=os.path.getmtime)
    cache_map = {}
    try:
        df = pd.read_csv(chosen)
        df_cars = df[df["category"] == "Cars"] if "category" in df.columns else df
        for _, row in df_cars.iterrows():
            key = (str(row["vehicle_id"]).strip(), str(row["source_filename"]).strip())
            status = str(row["status"]).strip()
            if status == "detected":
                cache_map[key] = (
                    int(row["ws_x1"]),
                    int(row["ws_y1"]),
                    int(row["ws_x2"]),
                    int(row["ws_y2"]),
                    float(row["confidence"]),
                )
            else:
                cache_map[key] = None
        print(f" Loaded {len(cache_map)} cached windshield entries from {chosen} (skipping Stage-1 YOLO).")
        return cache_map
    except Exception as e:
        print(f" Warning: Could not read windshield cache ({e}); falling back to live inference.")
        return None


def parse_numeric_track_id(id_folder):
    match = re.search(r"(\d+)$", id_folder)
    return int(match.group(1)) if match else None


def parse_frame_idx(filename):
    match = re.search(r"frame(\d+)", filename)
    return int(match.group(1)) if match else None


def select_primary_windshield(boxes, img_w, img_h, target_box_rel=None):
    best_score = -1.0
    best_box = None
    best_conf = 0.0
    img_cx, img_cy = img_w / 2.0, img_h / 2.0
    max_dist = math.hypot(img_cx, img_cy) + 1e-6
    img_area = float(max(1, img_w * img_h))

    for box in boxes:
        conf = float(box.conf[0])
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        box_w, box_h = max(1.0, x2 - x1), max(1.0, y2 - y1)
        box_cx, box_cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)

        if (box_cy / float(img_h)) > MAX_BOX_CENTER_Y_RATIO:
            continue
        if ((box_w * box_h) / img_area) > MAX_BOX_AREA_RATIO:
            continue

        # Reject windshields clipped at left/right border or outside target car's unpadded box
        if x1 <= 3 or x2 >= (img_w - 3):
            continue
        if target_box_rel is not None:
            tx1, ty1, tx2, ty2 = target_box_rel
            if not (tx1 <= box_cx <= tx2 and ty1 <= box_cy <= ty2):
                continue

        norm_dist = math.hypot(box_cx - img_cx, box_cy - img_cy) / max_dist
        score = conf * max(0.25, 1.0 - 0.65 * norm_dist)
        if score > best_score:
            best_score = score
            best_box = (x1, y1, x2, y2)
            best_conf = conf

    return best_box, best_conf


def compute_containment_ratio(inner_box, gate_box):
    ix1, iy1, ix2, iy2 = inner_box
    gx1, gy1, gx2, gy2 = gate_box
    inter_x1, inter_y1 = max(ix1, gx1), max(iy1, gy1)
    inter_x2, inter_y2 = min(ix2, gx2), min(iy2, gy2)
    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return 0.0
    inter_area = float((inter_x2 - inter_x1) * (inter_y2 - inter_y1))
    inner_area = float(max(1, (ix2 - ix1) * (iy2 - iy1)))
    return inter_area / inner_area


def has_clear_diagonal_belt(img_bgr, box, seat_side):
    """
    Checks for an unmistakable diagonal seatbelt strap across the torso box:
      - DRIVER (left half of front-view crop): strap runs top-left -> bottom-right ('\\')
      - PASSENGER (right half of front-view crop): strap runs top-right -> bottom-left ('/')
    """
    x1, y1, x2, y2 = box
    patch = img_bgr[max(0, y1):max(1, y2), max(0, x1):max(1, x2)]
    if patch.shape[0] < 16 or patch.shape[1] < 16:
        return False

    ph, pw = patch.shape[:2]
    core = patch[int(ph * 0.12):int(ph * 0.78), int(pw * 0.15):int(pw * 0.85)]
    if core.shape[0] < 10 or core.shape[1] < 10:
        return False

    gray = cv2.cvtColor(core, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    eq = clahe.apply(gray).astype(np.float32)

    gx = cv2.Sobel(eq, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(eq, cv2.CV_32F, 0, 1, ksize=3)

    resp_backslash = float(np.percentile(np.abs(0.75 * gx - 0.66 * gy), 85))
    resp_slash = float(np.percentile(np.abs(0.75 * gx + 0.66 * gy), 85))

    if seat_side == "DRIVER":
        expected, orthogonal = resp_backslash, resp_slash
    else:
        expected, orthogonal = resp_slash, resp_backslash

    return (expected >= STRAP_MIN_EDGE_STRENGTH) and (expected / max(1.0, orthogonal) >= STRAP_CONTRAST_RATIO_THRES)


def main():
    if not os.path.exists(MODEL_PATH):
        print(f" Error: Seatbelt model not found at {MODEL_PATH}")
        sys.exit(1)

    if CLEAN_OUTPUT_BEFORE_RUN and os.path.exists(OUTPUT_DIR):
        try:
            shutil.rmtree(OUTPUT_DIR)
        except PermissionError as e:
            print(f" Warning: Could not clean {OUTPUT_DIR} ({e}); overwriting in place.")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    ws_cache = load_cached_windshields(WS_CACHE_DIR) if USE_CACHED_WINDSHIELDS else None
    windshield_model = None
    if ws_cache is None:
        if not os.path.exists(WINDSHIELD_MODEL_PATH):
            print(f" Error: Neither windshield cache nor {WINDSHIELD_MODEL_PATH} found.")
            sys.exit(1)
        windshield_model = YOLO(WINDSHIELD_MODEL_PATH)
        print(f" Running live Stage-1 windshield gate: {WINDSHIELD_MODEL_PATH}")

    # Load ALL vehicles per frame (cars, bikes, rickshaws, trucks) to prevent adjacent-vehicle bleed
    vehicles_by_frame = {}
    if os.path.exists(POSITIONS_CSV):
        try:
            df_pos = pd.read_csv(POSITIONS_CSV)
            for _, row in df_pos.iterrows():
                vehicles_by_frame.setdefault(int(row["frame"]), []).append({
                    "id": int(row["id"]),
                    "class": int(row["class"]),
                    "x1": int(row["x1"]),
                    "y1": int(row["y1"]),
                    "x2": int(row["x2"]),
                    "y2": int(row["y2"]),
                    "cx": 0.5 * (float(row["x1"]) + float(row["x2"])),
                    "cy": 0.5 * (float(row["y1"]) + float(row["y2"])),
                })
        except Exception as e:
            print(f" Warning: Could not load vehicle positions: {e}")

    # Load full crop metadata including original unpadded car box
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
                    "crop_x2": int(row["crop_x2"]),
                    "crop_y2": int(row["crop_y2"]),
                }
        except Exception as e:
            print(f" Warning: Could not load crop metadata: {e}")

    print(f"Loading Stage-2A seatbelt detector: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)

    category = "Cars"
    category_path = os.path.join(BASE_DIR, category)
    if not os.path.isdir(category_path):
        print(f" Error: Cars folder not found at {category_path}")
        sys.exit(1)

    id_folders = sorted([
        f for f in os.listdir(category_path)
        if os.path.isdir(os.path.join(category_path, f)) and f.startswith("id_")
    ])

    raw_infer_conf = min(CONF_THRES, OCCUPANT_VISIBILITY_CONF)
    all_records = []
    skipped_back = 0
    skipped_unlabeled = 0
    skipped_no_ws = 0
    rejected_bleed_ws = 0
    rejected_outside_ws = 0
    rejected_dash_or_void = 0
    rejected_strap_veto = 0
    track_diag = []

    for id_folder in id_folders:
        folder_lower = id_folder.lower()
        if any(tag in folder_lower for tag in EXCLUDED_VIDEO_TAGS):
            skipped_back += 1
            continue
        if REQUIRE_FRONT_TAG and not any(tag in folder_lower for tag in REQUIRED_FRONT_TAGS):
            skipped_unlabeled += 1
            continue

        target_tid = parse_numeric_track_id(id_folder)
        folder_path = os.path.join(category_path, id_folder)
        track_rows = []

        # Track violations independently per front seat
        drv_viol_frames, drv_worn_frames, drv_confs = set(), set(), []
        pas_viol_frames, pas_worn_frames, pas_confs = set(), set(), []
        drv_strong_single = False
        pas_strong_single = False
        valid_frame_count = 0

        for filename in sorted(os.listdir(folder_path)):
            if not filename.lower().endswith((".jpg", ".png", ".jpeg")):
                continue
            if "plate" in filename.lower() or "windshield" in filename.lower():
                continue

            img_path = os.path.join(folder_path, filename)
            img = cv2.imread(img_path)
            if img is None:
                continue

            h, w = img.shape[:2]
            frame_idx = parse_frame_idx(filename)
            meta = crop_meta.get((id_folder, filename))

            target_box_rel = None
            target_abs_center = None
            if meta is not None:
                tx1 = max(0, meta["orig_x1"] - meta["crop_x1"])
                ty1 = max(0, meta["orig_y1"] - meta["crop_y1"])
                tx2 = min(w, meta["orig_x2"] - meta["crop_x1"])
                ty2 = min(h, meta["orig_y2"] - meta["crop_y1"])
                target_box_rel = (tx1, ty1, tx2, ty2)
                target_abs_center = (
                    0.5 * (meta["orig_x1"] + meta["orig_x2"]),
                    0.5 * (meta["orig_y1"] + meta["orig_y2"]),
                )

            raw_ws_box = None
            ws_conf = 0.0

            if ws_cache is not None and (id_folder, filename) in ws_cache:
                cached_entry = ws_cache[(id_folder, filename)]
                if cached_entry is not None:
                    rx1, ry1, rx2, ry2, ws_conf = cached_entry
                    raw_ws_box = (rx1, ry1, rx2, ry2)
            elif windshield_model is not None:
                ws_res = windshield_model.predict(img, conf=WINDSHIELD_CONF_THRES, iou=NMS_IOU_THRES, verbose=False)
                ws_boxes = ws_res[0].boxes if ws_res else None
                if ws_boxes is not None and len(ws_boxes) > 0:
                    p_ws, ws_conf = select_primary_windshield(ws_boxes, w, h, target_box_rel)
                    if p_ws is not None:
                        rx1, ry1, rx2, ry2 = map(int, p_ws)
                        raw_ws_box = (
                            max(0, min(rx1, w - 1)),
                            max(0, min(ry1, h - 1)),
                            max(1, min(rx2, w)),
                            max(1, min(ry2, h)),
                        )

            # Verify cached windshield actually belongs to THIS car and is not clipped or from a rickshaw/behind-van
            if raw_ws_box is not None:
                rx1, ry1, rx2, ry2 = raw_ws_box
                ws_cx, ws_cy = 0.5 * (rx1 + rx2), 0.5 * (ry1 + ry2)
                is_bleed_ws = False

                if meta is not None:
                    orig_w = max(1, meta["orig_x2"] - meta["orig_x1"])
                    orig_h = max(1, meta["orig_y2"] - meta["orig_y1"])

                    # 1. Reject tall/narrow auto-rickshaws misclassified into Cars/
                    if (orig_h / float(orig_w)) > MAX_CAR_ASPECT_RATIO:
                        is_bleed_ws = True

                    # 2. Reject windshield belonging to a smaller vehicle behind a wide van/ambulance
                    if not is_bleed_ws and (rx2 - rx1) < (MIN_WS_TO_VEHICLE_WIDTH_RATIO * orig_w):
                        is_bleed_ws = True

                    # 3. Cross-check vehicle_positions.csv for overlapping rickshaw (class 5) detections
                    if not is_bleed_ws and frame_idx is not None and frame_idx in vehicles_by_frame:
                        car_area = float(orig_w * orig_h)
                        for nb in vehicles_by_frame[frame_idx]:
                            if nb["class"] == 5:
                                ix1 = max(meta["orig_x1"], nb["x1"])
                                iy1 = max(meta["orig_y1"], nb["y1"])
                                ix2 = min(meta["orig_x2"], nb["x2"])
                                iy2 = min(meta["orig_y2"], nb["y2"])
                                if ix2 > ix1 and iy2 > iy1:
                                    if ((ix2 - ix1) * (iy2 - iy1) / car_area) > 0.45:
                                        is_bleed_ws = True
                                        break

                if not is_bleed_ws and (rx1 <= 3 or rx2 >= (w - 3)):
                    is_bleed_ws = True
                elif not is_bleed_ws and target_box_rel is not None:
                    tx1, ty1, tx2, ty2 = target_box_rel
                    if not (tx1 <= ws_cx <= tx2 and ty1 <= ws_cy <= ty2):
                        is_bleed_ws = True

                if not is_bleed_ws and meta is not None and frame_idx is not None and frame_idx in vehicles_by_frame and target_abs_center is not None:
                    abs_ws_x = meta["crop_x1"] + ws_cx
                    abs_ws_y = meta["crop_y1"] + ws_cy
                    dist_target = math.hypot(abs_ws_x - target_abs_center[0], abs_ws_y - target_abs_center[1])
                    for nb in vehicles_by_frame[frame_idx]:
                        if target_tid is not None and nb["id"] == target_tid:
                            continue
                        if nb["x1"] <= abs_ws_x <= nb["x2"] and nb["y1"] <= abs_ws_y <= nb["y2"]:
                            dist_nb = math.hypot(abs_ws_x - nb["cx"], abs_ws_y - nb["cy"])
                            if dist_nb < dist_target:
                                is_bleed_ws = True
                                break

                if is_bleed_ws:
                    rejected_bleed_ws += 1
                    raw_ws_box = None

            if raw_ws_box is None:
                skipped_no_ws += 1
                track_rows.append({
                    "vehicle_id": id_folder,
                    "filename": filename,
                    "label": "skipped_no_windshield",
                    "confidence": 0.0,
                    "frame_status": "skipped_no_windshield",
                    "frame_violation": False,
                    "x1": None, "y1": None, "x2": None, "y2": None,
                    "ws_x1": None, "ws_y1": None, "ws_x2": None, "ws_y2": None,
                    "ws_conf": 0.0,
                    "ws_containment": 0.0,
                    "occupant_visible": False,
                    "max_occ_conf": 0.0,
                    "annotated_path": "",
                    "source_path": img_path,
                })
                continue

            valid_frame_count += 1
            rx1, ry1, rx2, ry2 = raw_ws_box
            ws_w = float(max(1, rx2 - rx1))
            ws_h = float(max(1, ry2 - ry1))
            pad_x = int(ws_w * WINDSHIELD_GATE_PADDING)
            pad_y = int(ws_h * WINDSHIELD_GATE_PADDING)
            gate_box = (
                max(0, rx1 - pad_x),
                max(0, ry1 - pad_y),
                min(w, rx2 + pad_x),
                min(h, ry2 + pad_y),
            )

            results = model.predict(
                img, conf=raw_infer_conf, iou=NMS_IOU_THRES, agnostic_nms=True, verbose=False
            )
            detections = results[0].boxes

            occupant_visible = False
            max_occ_conf = 0.0
            valid_boxes = []
            ignored_boxes = []

            if detections is not None and len(detections) > 0:
                for box in detections:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    conf = float(box.conf[0])
                    cls = int(box.cls[0])
                    label = model.names[cls]

                    containment = compute_containment_ratio((x1, y1, x2, y2), gate_box)
                    if containment < MIN_WINDSHIELD_CONTAINMENT:
                        if conf >= CONF_THRES:
                            rejected_outside_ws += 1
                        continue

                    # Neighbor-vehicle overlap guard (bikes, rickshaws, adjacent cars)
                    is_neighbor_bleed = False
                    if meta is not None and frame_idx is not None and frame_idx in vehicles_by_frame and target_abs_center is not None:
                        abs_x1, abs_y1 = meta["crop_x1"] + x1, meta["crop_y1"] + y1
                        abs_x2, abs_y2 = meta["crop_x1"] + x2, meta["crop_y1"] + y2
                        det_cx_abs = 0.5 * (abs_x1 + abs_x2)
                        det_cy_abs = 0.5 * (abs_y1 + abs_y2)
                        det_area = max(1, (abs_x2 - abs_x1) * (abs_y2 - abs_y1))
                        dist_target = math.hypot(det_cx_abs - target_abs_center[0], det_cy_abs - target_abs_center[1])

                        for nb in vehicles_by_frame[frame_idx]:
                            if target_tid is not None and nb["id"] == target_tid:
                                continue
                            ix1, iy1 = max(abs_x1, nb["x1"]), max(abs_y1, nb["y1"])
                            ix2, iy2 = min(abs_x2, nb["x2"]), min(abs_y2, nb["y2"])
                            if ix2 > ix1 and iy2 > iy1:
                                overlap_ratio = ((ix2 - ix1) * (iy2 - iy1)) / float(det_area)
                                if nb["class"] == 4 and overlap_ratio > 0.25:
                                    is_neighbor_bleed = True
                                    break
                                if overlap_ratio > 0.45 and math.hypot(det_cx_abs - nb["cx"], det_cy_abs - nb["cy"]) < dist_target:
                                    is_neighbor_bleed = True
                                    break
                    if is_neighbor_bleed:
                        continue

                    # Preserve full-windshield transparency veto for frozen tinted-windshield script
                    if conf >= OCCUPANT_VISIBILITY_CONF:
                        occupant_visible = True
                        max_occ_conf = max(max_occ_conf, conf)

                    if conf < CONF_THRES:
                        continue

                    # Classify front seat: DRIVER (left half) vs PASSENGER (right half)
                    det_cx_rel = (0.5 * (x1 + x2) - rx1) / ws_w
                    det_cy_rel = (0.5 * (y1 + y2) - ry1) / ws_h
                    box_h_rel = (y2 - y1) / ws_h

                    if DRIVER_X_RANGE[0] <= det_cx_rel <= DRIVER_X_RANGE[1]:
                        seat_side = "DRIVER"
                    elif ENFORCE_BOTH_FRONT_SEATS and PASSENGER_X_RANGE[0] < det_cx_rel <= PASSENGER_X_RANGE[1]:
                        seat_side = "PASSENGER"
                    else:
                        ignored_boxes.append((x1, y1, x2, y2, "PILLAR_EDGE"))
                        continue

                    # Reject low passenger-dashboard clutter & top windshield sticker banners
                    if det_cy_rel < MIN_TORSO_CY_RATIO or det_cy_rel > MAX_TORSO_CY_RATIO or box_h_rel < MIN_TORSO_HEIGHT_RATIO:
                        rejected_dash_or_void += 1
                        ignored_boxes.append((x1, y1, x2, y2, "DASH_ZONE"))
                        continue

                    # Gentle pitch-black empty-glass void check
                    patch = img[max(0, y1):max(1, y2), max(0, x1):max(1, x2)]
                    if patch.size > 0:
                        med_v = float(np.median(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)[:, :, 2]))
                        std_g = float(np.std(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)))
                        if med_v < MIN_VOID_BRIGHTNESS_V and std_g < MIN_VOID_CONTRAST_STD:
                            rejected_dash_or_void += 1
                            ignored_boxes.append((x1, y1, x2, y2, "DARK_VOID"))
                            continue

                    # Veto false no-seatbelt when a clear diagonal strap crosses the torso
                    is_viol = "no" in label.lower()
                    if is_viol and ENABLE_DIAGONAL_STRAP_VETO and has_clear_diagonal_belt(img, (x1, y1, x2, y2), seat_side):
                        rejected_strap_veto += 1
                        ignored_boxes.append((x1, y1, x2, y2, "BELT_STRAP"))
                        continue

                    valid_boxes.append((x1, y1, x2, y2, conf, label, containment, seat_side))

            annotated = img.copy()
            cv2.rectangle(annotated, (rx1, ry1), (rx2, ry2), (255, 200, 0), 2)
            ws_mid_x = rx1 + int(ws_w * 0.50)
            cv2.line(annotated, (ws_mid_x, ry1), (ws_mid_x, ry2), (255, 220, 120), 1)

            for ix1, iy1, ix2, iy2, reason in ignored_boxes:
                cv2.rectangle(annotated, (ix1, iy1), (ix2, iy2), (160, 160, 160), 1)
                cv2.putText(
                    annotated, f"IGN:{reason}", (ix1, max(iy1 - 5, 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1
                )

            if not valid_boxes:
                track_rows.append({
                    "vehicle_id": id_folder,
                    "filename": filename,
                    "label": "no_detection",
                    "confidence": 0.0,
                    "frame_status": "no_detection",
                    "frame_violation": False,
                    "x1": None, "y1": None, "x2": None, "y2": None,
                    "ws_x1": rx1, "ws_y1": ry1, "ws_x2": rx2, "ws_y2": ry2,
                    "ws_conf": round(ws_conf, 4),
                    "ws_containment": 0.0,
                    "occupant_visible": occupant_visible,
                    "max_occ_conf": round(max_occ_conf, 4),
                    "annotated_path": "",
                    "source_path": img_path,
                })
            else:
                id_out_dir = os.path.join(OUTPUT_DIR, category, id_folder)
                os.makedirs(id_out_dir, exist_ok=True)
                out_path = os.path.join(id_out_dir, f"detected_{filename}")

                for x1, y1, x2, y2, conf, label, containment, seat_side in valid_boxes:
                    is_viol = "no" in label.lower()
                    box_color = (0, 0, 255) if is_viol else (0, 255, 0)
                    tag = f"{seat_side[:3]}:{label} {conf:.2f}"
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), box_color, 2)
                    cv2.putText(
                        annotated,
                        tag,
                        (x1, max(y1 - 8, 18)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        box_color,
                        2,
                    )

                    if seat_side == "DRIVER":
                        if is_viol:
                            drv_viol_frames.add(filename)
                            drv_confs.append(conf)
                            if conf >= SINGLE_FRAME_MIN_CONF:
                                drv_strong_single = True
                        else:
                            drv_worn_frames.add(filename)
                    else:
                        if is_viol:
                            pas_viol_frames.add(filename)
                            pas_confs.append(conf)
                            if conf >= SINGLE_FRAME_MIN_CONF:
                                pas_strong_single = True
                        else:
                            pas_worn_frames.add(filename)

                    track_rows.append({
                        "vehicle_id": id_folder,
                        "filename": filename,
                        "label": f"{seat_side.lower()}_{label}",
                        "confidence": round(conf, 4),
                        "frame_status": "no_seatbelt_frame" if is_viol else "seatbelt_worn",
                        "frame_violation": is_viol,
                        "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                        "ws_x1": rx1, "ws_y1": ry1, "ws_x2": rx2, "ws_y2": ry2,
                        "ws_conf": round(ws_conf, 4),
                        "ws_containment": round(containment, 3),
                        "occupant_visible": True,
                        "max_occ_conf": round(max(max_occ_conf, conf), 4),
                        "annotated_path": out_path,
                        "source_path": img_path,
                    })

                cv2.imwrite(out_path, annotated)

        def eval_seat_track(v_set, w_set, strong_single):
            vc, wc = len(v_set), len(w_set)
            if valid_frame_count >= 4:
                return (
                    vc >= MIN_VIOLATION_FRAMES
                    and (vc / float(valid_frame_count)) >= MIN_VIOLATION_RATIO
                    and vc > wc
                )
            elif valid_frame_count >= 2:
                return (vc >= MIN_VIOLATION_FRAMES and vc >= wc) or (
                    valid_frame_count == 2 and strong_single and wc == 0
                )
            elif valid_frame_count == 1:
                return strong_single
            return False

        drv_confirmed = eval_seat_track(drv_viol_frames, drv_worn_frames, drv_strong_single)
        pas_confirmed = eval_seat_track(pas_viol_frames, pas_worn_frames, pas_strong_single)
        track_confirmed = drv_confirmed or pas_confirmed

        all_viol_frames = drv_viol_frames | pas_viol_frames
        all_viol_confs = drv_confs + pas_confs
        mean_viol_conf = round(sum(all_viol_confs) / len(all_viol_confs), 3) if all_viol_confs else 0.0

        if len(all_viol_frames) > 0:
            seat_tag = "BOTH" if (drv_confirmed and pas_confirmed) else ("DRV" if drv_confirmed else ("PAS" if pas_confirmed else "NONE"))
            track_diag.append((
                len(all_viol_frames) / float(max(1, valid_frame_count)),
                len(drv_viol_frames),
                len(pas_viol_frames),
                valid_frame_count,
                mean_viol_conf,
                id_folder,
                seat_tag,
                track_confirmed,
            ))

        for r in track_rows:
            r["track_confirmed_violation"] = track_confirmed
            r["track_violation_frames"] = len(all_viol_frames)
            r["track_total_frames"] = valid_frame_count
            r["mean_conf"] = mean_viol_conf
            all_records.append(r)

    try:
        csv_file = open(CSV_PATH, "w", newline="", encoding="utf-8")
    except PermissionError:
        print(f" Error: Close '{CSV_PATH}' before running.")
        sys.exit(1)

    writer = csv.writer(csv_file)
    writer.writerow([
        "vehicle_id", "filename", "image_name", "label", "confidence",
        "frame_status", "track_confirmed_violation", "track_violation_frames",
        "track_total_frames", "mean_conf",
        "x1", "y1", "x2", "y2",
        "ws_x1", "ws_y1", "ws_x2", "ws_y2", "ws_conf", "ws_containment",
        "occupant_visible", "max_occ_conf", "annotated_path", "source_path"
    ])
    for r in all_records:
        writer.writerow([
            r["vehicle_id"], r["filename"], r["filename"], r["label"], r["confidence"],
            r["frame_status"], r["track_confirmed_violation"], r["track_violation_frames"],
            r["track_total_frames"], r["mean_conf"],
            r["x1"], r["y1"], r["x2"], r["y2"],
            r["ws_x1"], r["ws_y1"], r["ws_x2"], r["ws_y2"], r["ws_conf"], r["ws_containment"],
            r["occupant_visible"], r["max_occ_conf"], r["annotated_path"], r["source_path"]
        ])
    csv_file.close()

    confirmed_cars = sorted({r["vehicle_id"] for r in all_records if r["track_confirmed_violation"]})
    fluke_cars = sorted({
        r["vehicle_id"] for r in all_records
        if r["frame_violation"] and not r["track_confirmed_violation"]
    })

    print("\n" + "=" * 72)
    print("STAGE-2A SEATBELT DETECTION COMPLETE (DRIVER + FRONT PASSENGER)")
    print("=" * 72)
    print(f"Skipped rear/back folders          : {skipped_back}")
    print(f"Skipped non-front folders          : {skipped_unlabeled}")
    print(f"Skipped no-windshield frames       : {skipped_no_ws}")
    print(f"Filtered neighbor/clipped/rickshaw : {rejected_bleed_ws}")
    print(f"Filtered outside-glass boxes       : {rejected_outside_ws}")
    print(f"Filtered dash-clutter/void boxes   : {rejected_dash_or_void}")
    print(f"Vetoed clear diagonal belt straps  : {rejected_strap_veto}")
    print(f"Transient/outvoted flukes blocked  : {len(fluke_cars)} cars")
    print(f"Confirmed no-seatbelt challans     : {len(confirmed_cars)} cars -> {confirmed_cars}")
    print(f"CSV + Tint Cache saved at          : {CSV_PATH}")

    print("\nCandidate Cars with >=1 Front-Seat No-Seatbelt Frame:")
    track_diag.sort(key=lambda x: (x[7], x[0], x[1] + x[2]), reverse=True)
    for vr, dc, pc, tc, mc, vid, stag, conf_flag in track_diag:
        print(
            f"  {vid:<26} | DrvViol:{dc}/{tc} | PasViol:{pc}/{tc} | "
            f"MeanConf:{mc:.2f} | Seat:{stag:<4} | CHALLAN:{conf_flag}"
        )


if __name__ == "__main__":
    main()