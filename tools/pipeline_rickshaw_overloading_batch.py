"""
Fast Batch Pipeline for Rickshaw Overloading & Passenger Occupancy Detection
----------------------------------------------------------------------------
Processes:
  1. input/test2.mp4 (Rickshaw crops from output/cropped_photos/Rickshaws)
  2. input/test.mp4 (Auto-crops Rickshaws using output/vehicle_positions_test.csv)
  3. input/evening traffic.mp4 (Evaluates if rickshaws exist)
  4. Evaluates all rickshaw crops using the upgraded Cabin-Aware Deduplication Engine
     (containment suppression, floor/wheel road texture suppression, and temporal track consensus).
  5. Generates an interactive multi-video HTML visualizer and consolidated CSV report.
"""

import os
import sys
import time
import json
import csv
import re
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

MODEL_DETECTION = os.path.join(PROJECT_ROOT, "Models", "object_detection.pt")
MODEL_PERSON = os.path.join(PROJECT_ROOT, "Models", "yolov8m.pt")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")

# Configured Videos
VIDEOS = {
    "test2": {
        "name": "Test 2 (Overhead Daylight)",
        "video_path": os.path.join(PROJECT_ROOT, "input", "test2.mp4"),
        "csv_path": os.path.join(OUTPUT_DIR, "vehicle_positions.csv"),
        "crops_dir": os.path.join(OUTPUT_DIR, "cropped_photos", "Rickshaws"),
    },
    "test": {
        "name": "Test (Daylight)",
        "video_path": os.path.join(PROJECT_ROOT, "input", "test.mp4"),
        "csv_path": os.path.join(OUTPUT_DIR, "vehicle_positions_test.csv"),
        "crops_dir": os.path.join(OUTPUT_DIR, "cropped_photos_test", "Rickshaws"),
    },
    "evening": {
        "name": "Evening Traffic",
        "video_path": os.path.join(PROJECT_ROOT, "input", "evening traffic.mp4"),
        "csv_path": os.path.join(OUTPUT_DIR, "vehicle_positions_evening_traffic.csv"),
        "crops_dir": os.path.join(OUTPUT_DIR, "cropped_photos_evening", "Rickshaws"),
    },
}

RESULTS_DIR = os.path.join(OUTPUT_DIR, "rickshaw_overloading_batch_results")
HTML_PATH = os.path.join(OUTPUT_DIR, "rickshaw_overloading_batch_visualizer.html")
CSV_PATH = os.path.join(OUTPUT_DIR, "rickshaw_overloading_batch_results.csv")

DEFAULT_OVERLOAD_THRESHOLD = 5
os.makedirs(RESULTS_DIR, exist_ok=True)


# -------------------------------------------------------------
# STEP 1: Fast Tracking for Videos without Positions CSV
# -------------------------------------------------------------
def run_fast_tracking_if_needed(video_key, conf_thresh=0.25):
    cfg = VIDEOS[video_key]
    csv_path = cfg["csv_path"]
    video_path = cfg["video_path"]

    if os.path.exists(csv_path) and os.path.getsize(csv_path) > 1000:
        print(f"✅ Positions CSV already exists for {video_key}: {csv_path}")
        return

    if not os.path.exists(video_path):
        print(f"⚠️ Video file not found: {video_path}")
        return

    print(f"\n🚀 Running Fast Tracking for {video_key} ({video_path})...")
    model = YOLO(MODEL_DETECTION)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ Could not open {video_path}")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    records = []
    frame_idx = 0
    t0 = time.time()

    # Track vehicles: 1=car, 2=bus, 3=truck, 4=motorcycle, 5=rickshaw
    vehicle_classes = [1, 2, 3, 4, 5]

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        if frame_idx % 2 != 0:
            continue

        small_frame = cv2.resize(frame, (0, 0), fx=0.45, fy=0.45)
        results = model.track(
            small_frame,
            tracker="botsort.yaml",
            persist=True,
            conf=conf_thresh,
            classes=vehicle_classes,
            verbose=False,
        )

        if results and results[0].boxes is not None and len(results[0].boxes) > 0:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            classes = results[0].boxes.cls.cpu().numpy().astype(int)
            confs = results[0].boxes.conf.cpu().numpy()
            track_ids = (
                results[0].boxes.id.cpu().numpy().astype(int)
                if results[0].boxes.id is not None
                else [-1] * len(boxes)
            )

            scale = 1.0 / 0.45
            for box, cls, conf, tid in zip(boxes, classes, confs, track_ids):
                x1 = int(box[0] * scale)
                y1 = int(box[1] * scale)
                x2 = int(box[2] * scale)
                y2 = int(box[3] * scale)
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2

                records.append({
                    "frame": frame_idx,
                    "id": tid,
                    "class": cls,
                    "confidence": round(float(conf), 3),
                    "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                    "center_x": cx, "center_y": cy,
                    "in_roi": 1,
                })

        if frame_idx % 400 == 0:
            elapsed = time.time() - t0
            print(f"  Frame {frame_idx}/{total_frames} ({frame_idx/max(0.1, elapsed):.1f} fps)")

    cap.release()
    df_out = pd.DataFrame(records)
    df_out.to_csv(csv_path, index=False)
    print(f"✅ Tracking complete for {video_key}: {len(df_out)} rows saved to {csv_path}")


# -------------------------------------------------------------
# STEP 2: Fast Rickshaw Cropping with Adaptive Padding
# -------------------------------------------------------------
def crop_rickshaws_fast(video_key, max_per_id=8):
    cfg = VIDEOS[video_key]
    csv_path = cfg["csv_path"]
    video_path = cfg["video_path"]
    crops_dir = cfg["crops_dir"]

    if os.path.exists(crops_dir) and len(os.listdir(crops_dir)) > 3:
        print(f"✅ Rickshaw crops already exist for {video_key}: {crops_dir} ({len(os.listdir(crops_dir))} IDs)")
        return

    if not os.path.exists(csv_path) or not os.path.exists(video_path):
        print(f"⚠️ Missing video or CSV for {video_key}")
        return

    os.makedirs(crops_dir, exist_ok=True)
    df = pd.read_csv(csv_path)

    # Class 5 = Rickshaw
    if "class" in df.columns:
        if df["class"].dtype == object:
            df_rickshaws = df[df["class"].astype(str).str.lower().isin(["rickshaw", "5"])].copy()
        else:
            df_rickshaws = df[df["class"] == 5].copy()
    else:
        print(f"❌ No 'class' column in {csv_path}")
        return

    if df_rickshaws.empty:
        print(f"ℹ️ No rickshaws detected in {video_key}")
        return

    df_rickshaws = df_rickshaws[df_rickshaws["id"] > 0]
    unique_ids = df_rickshaws["id"].unique()

    # Precalculate track-level max heights for completeness filter
    df_rickshaws["height"] = df_rickshaws["y2"] - df_rickshaws["y1"]
    track_max_heights = df_rickshaws.groupby("id")["height"].max().to_dict()

    print(f"\n✂️ Cropping {len(unique_ids)} rickshaws from {video_key}...")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ Could not open {video_path}")
        return

    frames_needed = set(df_rickshaws["frame"].unique())
    saved_counts = {}
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        if frame_idx not in frames_needed:
            continue

        h, w = frame.shape[:2]
        frame_rows = df_rickshaws[df_rickshaws["frame"] == frame_idx]

        for _, row in frame_rows.iterrows():
            tid = int(row["id"])
            if saved_counts.get(tid, 0) >= max_per_id:
                continue

            x1, y1, x2, y2 = int(row["x1"]), int(row["y1"]), int(row["x2"]), int(row["y2"])
            bw, bh = x2 - x1, y2 - y1
            if bw < 25 or bh < 30:
                continue

            max_h = track_max_heights.get(tid, bh)

            # Completeness criteria:
            if y2 >= (h - 25):
                continue
            if bh < 0.65 * max_h:
                continue
            if y1 <= 15:
                continue

            # Adaptive padding for rickshaw cabin
            pad_x = min(35, max(12, int(bw * 0.12)))
            pad_y_top = min(40, max(15, int(bh * 0.15)))
            pad_y_bottom = min(20, max(8, int(bh * 0.08)))

            x1p = max(0, x1 - pad_x)
            x2p = min(w, x2 + pad_x)
            y1p = max(0, y1 - pad_y_top)
            y2p = min(h, y2 + pad_y_bottom)

            crop = frame[y1p:y2p, x1p:x2p]
            if crop.size == 0:
                continue

            id_dir = os.path.join(crops_dir, f"id_{tid:03d}")
            os.makedirs(id_dir, exist_ok=True)

            filename = f"frame{frame_idx:06d}_rickshaw.jpeg"
            crop_path = os.path.join(id_dir, filename)
            cv2.imwrite(crop_path, crop)

            saved_counts[tid] = saved_counts.get(tid, 0) + 1

    cap.release()
    total_saved = sum(saved_counts.values())
    print(f"✅ Cropped {total_saved} photos across {len(saved_counts)} rickshaws for {video_key}")


# -------------------------------------------------------------
# STEP 3: CLAHE Enhancement & Cabin Spatial Zoning
# -------------------------------------------------------------
def apply_cabin_contrast_enhancement(img):
    """
    Apply CLAHE on Luminance channel to penetrate dark canopy shadows,
    tinted glass, and mesh doors, revealing torsos, arms, and clothing.
    """
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.8, tileGridSize=(8, 8))
    enhanced_l = clahe.apply(l_channel)
    enhanced_lab = cv2.merge((enhanced_l, a_channel, b_channel))
    return cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)


def deduplicate_and_filter_occupants(det_list, crop_w, crop_h):
    """
    Intra-cabin occupant box deduplication & sanity filtering:
    1. Rejects phantom boxes below the vehicle floor (y1 > 0.80 * crop_h)
    2. Rejects background slivers entering from the top boundary
    3. Rejects tiny noise boxes (w < 18 or h < 22)
    4. Merges multi-scale / sub-part detections of the same occupant (IoU > 0.45 or containment > 0.58)
    """
    valid = []
    for d in det_list:
        x1, y1, x2, y2, conf = d
        bw = x2 - x1
        bh = y2 - y1

        if y1 > 0.80 * crop_h:
            continue
        if y2 < 0.12 * crop_h and bh < 60:
            continue
        if bw < 18 or bh < 22:
            continue
        valid.append(d)

    valid.sort(key=lambda d: d[4], reverse=True)
    kept = []

    for d in valid:
        x1, y1, x2, y2, conf = d
        bw, bh = x2 - x1, y2 - y1
        area = bw * bh
        cx = (x1 + x2) / 2.0
        is_dup = False

        for k in kept:
            kx1, ky1, kx2, ky2, kconf = k
            kbw, kbh = kx2 - kx1, ky2 - ky1
            karea = kbw * kbh
            kcx = (kx1 + kx2) / 2.0

            ix1, iy1 = max(x1, kx1), max(y1, ky1)
            ix2, iy2 = min(x2, kx2), min(y2, ky2)
            if ix2 > ix1 and iy2 > iy1:
                inter = (ix2 - ix1) * (iy2 - iy1)
                union = area + karea - inter
                iou = inter / union if union > 0 else 0
                if iou > 0.45:
                    is_dup = True
                    break

                smaller_area = min(area, karea)
                if smaller_area > 0 and (inter / smaller_area) > 0.58:
                    is_dup = True
                    break

            if abs(cx - kcx) < 25:
                v_inter = max(0, min(y2, ky2) - max(y1, ky1))
                v_union = max(y2, ky2) - min(y1, ky1)
                v_overlap = v_inter / v_union if v_union > 0 else 0
                if v_overlap > 0.50:
                    is_dup = True
                    break

        if not is_dup:
            kept.append(d)

    kept.sort(key=lambda d: d[0])
    return kept


def analyze_cabin_spatial_violations(detections, crop_w, crop_h, filename):
    """
    Spatial Cabin Analysis:
    1. Distinguishes Front Cockpit (Driver) vs Rear Cabin (Passengers)
    2. Flags FRONT_COCKPIT_OVERCROWDING if >1 person is in front
    3. Flags FOOTBOARD_HANGING_HAZARD if person protrudes outside vehicle threshold
    """
    direction = "right"
    if "left" in filename.lower():
        direction = "left"

    front_persons = 0
    rear_persons = 0
    hanging_persons = 0
    classified_dets = []

    for d in detections:
        x1, y1, x2, y2, conf = d
        cx = (x1 + x2) / 2.0
        rel_cx = cx / max(1, crop_w)
        rel_y2 = y2 / max(1, crop_h)

        is_hanging = False
        if rel_y2 > 0.74 and (rel_cx < 0.15 or rel_cx > 0.85):
            is_hanging = True
            hanging_persons += 1

        if direction == "right":
            is_front = (rel_cx > 0.55)
        else:
            is_front = (rel_cx < 0.45)

        if is_front:
            front_persons += 1
            zone = "Front Cockpit"
        else:
            rear_persons += 1
            zone = "Rear Cabin"

        classified_dets.append({
            "box": [x1, y1, x2, y2],
            "conf": conf,
            "zone": zone,
            "is_hanging": is_hanging,
        })

    violations = []
    if front_persons > 1:
        violations.append("FRONT_COCKPIT_OVERCROWDING")
    if hanging_persons > 0:
        violations.append("FOOTBOARD_HANGING_HAZARD")
    if len(detections) >= 5:
        violations.append("GROSS_OVERLOADED")

    return classified_dets, front_persons, rear_persons, hanging_persons, violations


def draw_batch_annotations(img, classified_dets, violations, video_name, person_count, is_valid_frame=True, exclusion_reason="", overload_thresh=5):
    annotated = img.copy()
    h, w = annotated.shape[:2]

    colors = {
        "Front Cockpit": (0, 255, 0),      # Emerald Green for Driver
        "Rear Cabin": (255, 170, 0),       # Cyan / Sky Blue for Passengers
        "Violation": (0, 0, 255),          # Red for Illegal Cockpit / Hanging
    }

    for idx, d in enumerate(classified_dets):
        x1, y1, x2, y2 = d["box"]
        conf = d["conf"]
        zone = d["zone"]
        is_hanging = d["is_hanging"]

        is_front_violation = (zone == "Front Cockpit" and "FRONT_COCKPIT_OVERCROWDING" in violations)
        if is_front_violation or is_hanging:
            color = colors["Violation"]
            tag = "ILLEGAL PAX" if is_front_violation else "HANGING"
        else:
            color = colors.get(zone, (0, 215, 255))
            tag = "Driver" if (zone == "Front Cockpit" and idx == 0) else f"Pax #{idx}"

        label = f"{tag} ({conf*100:.0f}%)"
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(annotated, (x1, max(0, y1 - 24)), (x1 + tw + 10, y1), color, -1)
        cv2.putText(annotated, label, (x1 + 5, max(17, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2, cv2.LINE_AA)

    # Top Status Banner
    banner_h = 42
    if not is_valid_frame:
        bg = (55, 55, 70)
        text = f"EXCLUDED: {exclusion_reason}"
    elif "FRONT_COCKPIT_OVERCROWDING" in violations:
        bg = (0, 0, 220)
        text = f"🚨 FRONT OVERCROWDED: ILLEGAL PAX BESIDE DRIVER ({person_count} PAX)"
    elif "FOOTBOARD_HANGING_HAZARD" in violations:
        bg = (0, 0, 220)
        text = f"🚨 FOOTBOARD / HANGING PASSENGER HAZARD ({person_count} PAX)"
    elif person_count >= overload_thresh:
        bg = (0, 0, 215)
        text = f"OVERLOADED RICKSHAW ({person_count} PERSONS DETECTED)"
    elif person_count == 4:
        bg = (0, 140, 230)
        text = f"FULL CAPACITY (4 PERSONS: 1 DRIVER + 3 PAX)"
    elif person_count in (2, 3):
        bg = (20, 140, 40)
        text = f"NORMAL OCCUPANCY ({person_count} PERSONS)"
    elif person_count == 1:
        bg = (180, 100, 20)
        text = f"DRIVER ONLY (1 PERSON)"
    else:
        bg = (60, 60, 65)
        text = "UNOCCUPIED / NO PERSON DETECTED"

    cv2.rectangle(annotated, (0, 0), (w, banner_h), bg, -1)
    cv2.putText(annotated, text, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

    return annotated


# -------------------------------------------------------------
# STEP 4: Process All Videos & Multi-Video Dashboard
# -------------------------------------------------------------
def process_all_rickshaws(target_videos=None, overload_threshold=5):
    print("\n" + "=" * 65)
    print("🛺 RUNNING MULTI-VIDEO RICKSHAW OVERLOADING DETECTION BATCH")
    print("=" * 65)

    if target_videos is None:
        target_videos = list(VIDEOS.keys())
    elif isinstance(target_videos, str):
        target_videos = [target_videos]

    model = YOLO(MODEL_PERSON)
    all_results = []
    csv_rows = []

    for video_key in target_videos:
        if video_key not in VIDEOS:
            continue
        cfg = VIDEOS[video_key]
        vname = cfg["name"]
        crops_dir = cfg["crops_dir"]
        csv_path = cfg["csv_path"]

        if not os.path.exists(crops_dir):
            print(f"Skipping {video_key}: {crops_dir} does not exist.")
            continue

        # Load positions CSV for completeness lookup
        track_meta = {}
        if os.path.exists(csv_path):
            df_track = pd.read_csv(csv_path)
            if "class" in df_track.columns:
                if df_track["class"].dtype == object:
                    df_tricks = df_track[df_track["class"].astype(str).str.lower().isin(["rickshaw", "5"])].copy()
                else:
                    df_tricks = df_track[df_track["class"] == 5].copy()
            else:
                df_tricks = pd.DataFrame()

            if not df_tricks.empty:
                df_tricks["height"] = df_tricks["y2"] - df_tricks["y1"]
                track_max_h = df_tricks.groupby("id")["height"].max().to_dict()

                for _, tr in df_tricks.iterrows():
                    tid_t = int(tr["id"])
                    f_t = int(tr["frame"])
                    y1_t, y2_t = int(tr["y1"]), int(tr["y2"])
                    bh_t = y2_t - y1_t
                    mh_t = track_max_h.get(tid_t, bh_t)
                    ratio_t = bh_t / max(1, mh_t)

                    if y2_t >= 2130:
                        is_val = False
                        reason = "Touching Bottom Edge"
                    elif ratio_t < 0.65:
                        is_val = False
                        reason = f"Truncated Height ({ratio_t*100:.0f}% < 65%)"
                    elif y1_t <= 15:
                        is_val = False
                        reason = "Touching Top Edge"
                    else:
                        is_val = True
                        reason = "Complete"

                    track_meta[(tid_t, f_t)] = (is_val, reason, ratio_t, y2_t)

        id_dirs = sorted([d for d in os.listdir(crops_dir) if os.path.isdir(os.path.join(crops_dir, d)) and d.startswith("id_")])
        print(f"\n📂 Evaluating {video_key} ({vname}) - {len(id_dirs)} Rickshaw IDs...")

        for id_dir in id_dirs:
            folder_path = os.path.join(crops_dir, id_dir)
            try:
                vehicle_id = int(id_dir.replace("id_", ""))
            except Exception:
                vehicle_id = id_dir

            out_sub = os.path.join(RESULTS_DIR, video_key, id_dir)
            os.makedirs(out_sub, exist_ok=True)

            img_files = sorted([f for f in os.listdir(folder_path) if f.lower().endswith((".jpg", ".jpeg", ".png")) and "plate" not in f.lower()])

            frame_counts = []
            frame_records = []

            for filename in img_files:
                img_path = os.path.join(folder_path, filename)
                img = cv2.imread(img_path)
                if img is None:
                    continue

                crop_h, crop_w = img.shape[:2]

                m = re.search(r'frame(\d+)', filename)
                if m:
                    f_num = int(m.group(1))
                    meta = track_meta.get((vehicle_id, f_num))
                    if meta:
                        is_valid_frame, exclusion_reason, height_ratio, y2_coord = meta
                    else:
                        is_valid_frame, exclusion_reason, height_ratio, y2_coord = True, "Complete", 1.0, 0
                else:
                    is_valid_frame, exclusion_reason, height_ratio, y2_coord = True, "Complete", 1.0, 0

                # 1. Apply CLAHE image enhancement on cabin to cut tinted glass/deep shadows
                enhanced_img = apply_cabin_contrast_enhancement(img)

                # 2. Run detection on enhanced crop for torsos, arms, and seated bodies
                res = model(enhanced_img, conf=0.25, classes=[0], verbose=False)
                boxes = res[0].boxes

                raw_detections = []
                if boxes is not None and len(boxes) > 0:
                    for b in boxes:
                        x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
                        conf = float(b.conf[0])
                        raw_detections.append((x1, y1, x2, y2, conf))

                filtered_detections = deduplicate_and_filter_occupants(raw_detections, crop_w=crop_w, crop_h=crop_h)
                count = len(filtered_detections)
                raw_count = len(raw_detections)

                # 3. Analyze Spatial Cabin Placement (Front Cockpit Overcrowding, Hanging, Gross Overload)
                classified_dets, front_cnt, rear_cnt, hanging_cnt, violations = analyze_cabin_spatial_violations(
                    filtered_detections, crop_w=crop_w, crop_h=crop_h, filename=filename
                )

                if is_valid_frame:
                    frame_counts.append(count)

                annotated = draw_batch_annotations(
                    img,
                    classified_dets,
                    violations,
                    vname,
                    count,
                    is_valid_frame=is_valid_frame,
                    exclusion_reason=exclusion_reason,
                    overload_thresh=overload_threshold,
                )
                out_filename = f"annotated_{filename}"
                out_path = os.path.join(out_sub, out_filename)
                cv2.imwrite(out_path, annotated)

                rel_url = f"rickshaw_overloading_batch_results/{video_key}/{id_dir}/{out_filename}".replace("\\", "/")
                key = f"{video_key}_{vehicle_id}_{filename.replace('.', '_')}"

                frame_records.append({
                    "key": key,
                    "video_source": video_key,
                    "video_name": vname,
                    "vehicle_id": vehicle_id,
                    "filename": filename,
                    "raw_count": raw_count,
                    "person_count": count,
                    "violations": violations,
                    "is_valid_frame": is_valid_frame,
                    "exclusion_reason": exclusion_reason,
                    "annotated_url": rel_url,
                    "detections": classified_dets,
                })

            if frame_counts:
                consensus_count = max(set(frame_counts), key=frame_counts.count)
            else:
                consensus_count = 0

            for r in frame_records:
                r["track_consensus"] = consensus_count
                all_results.append(r)

                csv_rows.append([
                    r["video_source"], r["vehicle_id"], r["filename"],
                    r["raw_count"], r["person_count"], r["track_consensus"],
                    r["is_valid_frame"], r["exclusion_reason"],
                    ";".join([f"{d['conf']}" for d in r["detections"]]),
                ])

    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["video_source", "vehicle_id", "filename", "raw_count", "deduplicated_count", "track_consensus", "is_valid_frame", "exclusion_reason", "confidences"])
        writer.writerows(csv_rows)

    print(f"\n💾 Results CSV saved: {CSV_PATH} ({len(all_results)} crops evaluated)")
    generate_batch_html_visualizer(all_results, overload_threshold=overload_threshold)


def generate_batch_html_visualizer(results_data, overload_threshold=5):
    total_crops = len(results_data)
    unique_rickshaws = len(set(f"{r['video_source']}_{r['vehicle_id']}" for r in results_data))

    overloaded_count = sum(1 for r in results_data if r["person_count"] >= overload_threshold and r.get("is_valid_frame", True))
    full_count = sum(1 for r in results_data if r["person_count"] == 4 and r.get("is_valid_frame", True))
    normal_count = sum(1 for r in results_data if r["person_count"] in (2, 3) and r.get("is_valid_frame", True))
    driver_count = sum(1 for r in results_data if r["person_count"] == 1 and r.get("is_valid_frame", True))
    zero_count = sum(1 for r in results_data if r["person_count"] == 0 and r.get("is_valid_frame", True))

    json_data = json.dumps(results_data)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Batch Rickshaw Overloading & Occupancy Audit</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap" rel="stylesheet">
  <style>
    :root {{
      --bg-primary: #0a0e17;
      --bg-card: rgba(18, 24, 38, 0.8);
      --border-color: rgba(255, 255, 255, 0.08);
      --border-highlight: rgba(245, 158, 11, 0.4);
      --text-main: #f1f5f9;
      --text-muted: #94a3b8;
      --danger: #ef4444;
      --warning: #f59e0b;
      --success: #10b981;
      --info: #3b82f6;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: 'Inter', sans-serif;
      background: radial-gradient(circle at 50% 0%, #1c1c38 0%, var(--bg-primary) 70%);
      color: var(--text-main);
      min-height: 100vh;
      padding: 24px 32px;
    }}
    .header {{
      display: flex; justify-content: space-between; align-items: center; gap: 20px;
      padding: 24px; background: var(--bg-card); border: 1px solid var(--border-color);
      border-radius: 20px; margin-bottom: 24px;
    }}
    .header-title {{ display: flex; align-items: center; gap: 16px; }}
    .header-badge {{
      background: linear-gradient(135deg, #f59e0b, #ef4444); width: 56px; height: 56px;
      border-radius: 16px; display: flex; align-items: center; justify-content: center; font-size: 30px;
    }}
    .kpi-grid {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
      gap: 16px; margin-bottom: 24px;
    }}
    .kpi-card {{
      background: var(--bg-card); border: 1px solid var(--border-color);
      border-radius: 16px; padding: 18px 20px; display: flex; flex-direction: column;
    }}
    .kpi-label {{ font-size: 12px; font-weight: 600; text-transform: uppercase; color: var(--text-muted); margin-bottom: 8px; }}
    .kpi-val {{ font-size: 28px; font-weight: 800; font-family: 'JetBrains Mono', monospace; }}
    .kpi-val.danger {{ color: #ef4444; }}
    .kpi-val.warning {{ color: #f59e0b; }}
    .kpi-val.success {{ color: #10b981; }}
    .kpi-val.info {{ color: #3b82f6; }}
    .controls-bar {{
      background: var(--bg-card); border: 1px solid var(--border-color);
      border-radius: 16px; padding: 16px 20px; margin-bottom: 24px;
      display: flex; flex-wrap: wrap; justify-content: space-between; gap: 16px;
    }}
    .tab-btn {{
      padding: 8px 16px; border-radius: 8px; background: rgba(255, 255, 255, 0.04);
      color: var(--text-muted); border: 1px solid var(--border-color); cursor: pointer;
      font-size: 13px; font-weight: 600;
    }}
    .tab-btn.active {{ background: #f59e0b; color: #000; border-color: #fbbf24; }}
    .tab-btn.active.danger {{ background: #ef4444; color: white; border-color: #f87171; }}
    .search-box {{
      background: rgba(0,0,0,0.3); border: 1px solid var(--border-color);
      border-radius: 8px; padding: 8px 14px; color: white; font-size: 13px; outline: none;
    }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(360px, 1fr)); gap: 20px; }}
    .card {{
      background: var(--bg-card); border: 1px solid var(--border-color);
      border-radius: 16px; overflow: hidden; display: flex; flex-direction: column;
    }}
    .card.is-overload {{ border-color: rgba(239, 68, 68, 0.5); }}
    .card-img-wrap {{ width: 100%; height: 260px; background: #000; overflow: hidden; }}
    .card-img {{ width: 100%; height: 100%; object-fit: contain; }}
    .card-body {{ padding: 16px; display: flex; flex-direction: column; gap: 10px; }}
    .card-meta {{ display: flex; justify-content: space-between; font-size: 13px; font-weight: 600; }}
  </style>
</head>
<body>
  <header class="header">
    <div class="header-title">
      <div class="header-badge">🛺</div>
      <div>
        <h1>Multi-Video Rickshaw Overloading Batch Audit</h1>
        <p>Across {total_crops} rickshaw crops ({unique_rickshaws} unique Rickshaws)</p>
      </div>
    </div>
  </header>

  <section class="kpi-grid">
    <div class="kpi-card">
      <span class="kpi-label">Total Crops</span>
      <span class="kpi-val">{total_crops}</span>
    </div>
    <div class="kpi-card">
      <span class="kpi-label">Unique Rickshaws</span>
      <span class="kpi-val">{unique_rickshaws}</span>
    </div>
    <div class="kpi-card">
      <span class="kpi-label">🚨 Overloaded (5+)</span>
      <span class="kpi-val danger">{overloaded_count}</span>
    </div>
    <div class="kpi-card">
      <span class="kpi-label">⚡ Full Capacity (4)</span>
      <span class="kpi-val warning">{full_count}</span>
    </div>
    <div class="kpi-card">
      <span class="kpi-label">✅ Normal Load (2-3)</span>
      <span class="kpi-val success">{normal_count}</span>
    </div>
    <div class="kpi-card">
      <span class="kpi-label">👤 Driver Only</span>
      <span class="kpi-val info">{driver_count}</span>
    </div>
  </section>

  <div class="controls-bar">
    <div style="display: flex; gap: 8px;">
      <button class="tab-btn active" onclick="filterCount('all', this)">All ({total_crops})</button>
      <button class="tab-btn danger" onclick="filterCount('overload', this)">🚨 Overloaded ({overloaded_count})</button>
      <button class="tab-btn" onclick="filterCount('full', this)">⚡ Full ({full_count})</button>
      <button class="tab-btn" onclick="filterCount('normal', this)">✅ Normal ({normal_count})</button>
      <button class="tab-btn" onclick="filterCount('driver', this)">👤 Driver Only ({driver_count})</button>
    </div>
    <input type="text" class="search-box" id="searchBox" placeholder="Search ID..." oninput="render()">
  </div>

  <main class="grid" id="grid"></main>

  <script>
    const DATA = {json_data};
    let currentFilter = 'all';

    function filterCount(type, el) {{
      currentFilter = type;
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      el.classList.add('active');
      render();
    }}

    function render() {{
      const q = document.getElementById('searchBox').value.toLowerCase();
      const grid = document.getElementById('grid');
      const items = DATA.filter(item => {{
        if (currentFilter === 'overload' && item.person_count < {overload_threshold}) return false;
        if (currentFilter === 'full' && item.person_count !== 4) return false;
        if (currentFilter === 'normal' && (item.person_count < 2 || item.person_count > 3)) return false;
        if (currentFilter === 'driver' && item.person_count !== 1) return false;
        if (q && !item.vehicle_id.toString().includes(q) && !item.video_source.toLowerCase().includes(q)) return false;
        return true;
      }});

      grid.innerHTML = items.map(item => `
        <div class="card ${{item.person_count >= {overload_threshold} ? 'is-overload' : ''}}">
          <div class="card-img-wrap">
            <img class="card-img" src="${{item.annotated_url}}" loading="lazy">
          </div>
          <div class="card-body">
            <div class="card-meta">
              <span>[${{item.video_name}}] Rickshaw #${{item.vehicle_id}}</span>
              <span>${{item.person_count}} Occupants (Consensus: ${{item.track_consensus}})</span>
            </div>
          </div>
        </div>
      `).join('');
    }}
    render();
  </script>
</body>
</html>
"""

    with open(HTML_PATH, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"🎉 Multi-Video Batch HTML Visualizer generated: {HTML_PATH}")


if __name__ == "__main__":
    # 1. Crop rickshaws for test if needed
    crop_rickshaws_fast("test")
    # 2. Run multi-video batch evaluation
    process_all_rickshaws(overload_threshold=DEFAULT_OVERLOAD_THRESHOLD)
