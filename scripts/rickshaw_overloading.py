import os
import sys
import csv
import re
import shutil
import cv2
import pandas as pd
from ultralytics import YOLO

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.normpath(os.path.join(SCRIPT_DIR, ".."))

# -------------------------
# MODEL & DATA PATHS
# -------------------------
MODEL_CANDIDATES = [
    os.path.join(PROJECT_ROOT, "models", "rickshaw_overload_best.pt"),
    os.path.join(PROJECT_ROOT, "Models", "rickshaw_overload_best.pt"),
]
MODEL_PATH = next((p for p in MODEL_CANDIDATES if os.path.exists(p)), MODEL_CANDIDATES[0])

RICKSHAW_DIR = os.path.join(PROJECT_ROOT, "output", "cropped_photos", "Rickshaws")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output", "rickshaw_overloading_results")
CSV_PATH = os.path.join(PROJECT_ROOT, "output", "rickshaw_overloading_results.csv")
POSITIONS_CSV = os.path.join(PROJECT_ROOT, "output", "vehicle_positions.csv")
METADATA_CSV = os.path.join(PROJECT_ROOT, "output", "crop_metadata.csv")

# -------------------------
# INFERENCE & ENFORCEMENT THRESHOLDS
# -------------------------
INFER_IMGSZ = 416
INFER_CONF = 0.28
INFER_IOU = 0.60                      # Keeps shoulder-to-shoulder front riders separate in NMS
WINDSHIELD_MIN_CONF = 0.40
RIDER_MIN_CONF = 0.32
DEDUP_IOU_THRES = 0.55

# Front-cabin association envelope relative to detected windshield box
SIDE_MARGIN_RATIO = 0.38              # Captures exterior riders standing on side steps/roof rails
TOP_MARGIN_RATIO = 0.25
BOTTOM_MARGIN_RATIO = 0.35
EXTERIOR_EDGE_TOL = 0.04              # Margin beyond glass edge to classify as EXTERIOR_SIDE

# Track-level consensus thresholds
FRONT_OCCUPANT_LIMIT = 2
MIN_VIOLATION_FRAMES = 2
SINGLE_FRAME_WS_CONF = 0.65
SINGLE_FRAME_R1_CONF = 0.55
SINGLE_FRAME_R2_CONF = 0.45
CLEAN_OUTPUT_BEFORE_RUN = True


def load_neighbor_vehicles(positions_csv_path):
    neighbors_by_frame = {}
    if not os.path.exists(positions_csv_path):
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
    except Exception as e:
        print(f"Warning: Could not parse {positions_csv_path}: {e}")
    return neighbors_by_frame


def load_crop_metadata(metadata_csv_path):
    meta_map = {}
    if not os.path.exists(metadata_csv_path):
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
    except Exception as e:
        print(f"Warning: Could not parse {metadata_csv_path}: {e}")
    return meta_map


def parse_numeric_track_id(id_folder):
    match = re.search(r"(\d+)$", id_folder)
    return int(match.group(1)) if match else None


def parse_frame_idx(filename):
    match = re.search(r"frame(\d+)", filename)
    return int(match.group(1)) if match else None


def is_front_view(id_folder):
    low = id_folder.lower()
    return ("front" in low) and ("back" not in low) and ("rear" not in low)


def resolve_class_ids(names_dict):
    ws_id = None
    rider_id = None
    for cid, name in names_dict.items():
        low = str(name).strip().lower()
        if "windshield" in low:
            ws_id = int(cid)
        elif "rider" in low or "person" in low:
            rider_id = int(cid)
    if ws_id is None or rider_id is None:
        raise ValueError(f"Expected windshield and front_rider classes in model.names, got: {names_dict}")
    return ws_id, rider_id


def deduplicate_boxes(dets, iou_thres=DEDUP_IOU_THRES):
    if not dets:
        return []
    ordered = sorted(dets, key=lambda d: d[4], reverse=True)
    kept = []
    for d in ordered:
        ax1, ay1, ax2, ay2 = d[:4]
        dup = False
        for k in kept:
            bx1, by1, bx2, by2 = k[:4]
            ix1, iy1 = max(ax1, bx1), max(ay1, by1)
            ix2, iy2 = min(ax2, bx2), min(ay2, by2)
            if ix2 > ix1 and iy2 > iy1:
                inter = float((ix2 - ix1) * (iy2 - iy1))
                area_a = float(max(1, (ax2 - ax1) * (ay2 - ay1)))
                area_b = float(max(1, (bx2 - bx1) * (by2 - by1)))
                if (inter / (area_a + area_b - inter + 1e-6)) >= iou_thres:
                    dup = True
                    break
        if not dup:
            kept.append(d)
    kept.sort(key=lambda item: 0.5 * (item[0] + item[2]))
    return kept


def belongs_to_neighbor(cx, cy, meta, frame_idx, target_tid, target_abs_cx, neighbors_by_frame):
    if meta is None or frame_idx is None or target_abs_cx is None:
        return False, ""
    if frame_idx not in neighbors_by_frame:
        return False, ""
    abs_cx = meta["crop_x1"] + cx
    abs_cy = meta["crop_y1"] + cy
    dist_target = abs(abs_cx - target_abs_cx)
    for nb in neighbors_by_frame[frame_idx]:
        if target_tid is not None and nb["id"] == target_tid:
            continue
        if nb["x1"] <= abs_cx <= nb["x2"] and nb["y1"] <= abs_cy <= nb["y2"]:
            if abs(abs_cx - nb["cx"]) < dist_target:
                tag = f"nb_bike_{nb['id']}" if nb["class"] == 4 else f"nb_rick_{nb['id']}"
                return True, tag
    return False, ""


def draw_overlay(img, ws_box, riders, filtered_boxes, status_label, is_viol):
    annotated = img.copy()
    h, w = annotated.shape[:2]

    for fx1, fy1, fx2, fy2, reason in filtered_boxes:
        cv2.rectangle(annotated, (fx1, fy1), (fx2, fy2), (150, 150, 150), 1)
        cv2.putText(
            annotated,
            f"IGN:{reason}",
            (fx1, max(14, fy1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (175, 175, 175),
            1,
        )

    if ws_box is not None:
        wx1, wy1, wx2, wy2, wconf = ws_box
        cv2.rectangle(annotated, (wx1, wy1), (wx2, wy2), (255, 215, 0), 2)
        wtag = f"WS {wconf * 100:.0f}%"
        (tw, _), _ = cv2.getTextSize(wtag, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        cv2.rectangle(annotated, (wx1, max(0, wy1 - 16)), (wx1 + tw + 5, wy1), (255, 215, 0), -1)
        cv2.putText(annotated, wtag, (wx1 + 2, max(12, wy1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1)

    for idx, (rx1, ry1, rx2, ry2, rconf, zone) in enumerate(riders):
        is_exterior = (zone == "EXTERIOR_SIDE")
        color = (0, 0, 255) if (is_exterior or len(riders) >= FRONT_OCCUPANT_LIMIT) else (0, 225, 0)
        cv2.rectangle(annotated, (rx1, ry1), (rx2, ry2), color, 2)
        tag = f"R{idx + 1}:{zone} {rconf * 100:.0f}%"
        (tw, _), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
        cv2.rectangle(annotated, (rx1, max(0, ry1 - 16)), (rx1 + tw + 5, ry1), color, -1)
        cv2.putText(
            annotated,
            tag,
            (rx1 + 2, max(12, ry1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (255, 255, 255) if color == (0, 0, 255) else (0, 0, 0),
            1,
        )

    if is_viol:
        banner_bg = (0, 0, 205)
        banner_txt = f"RICKSHAW OVERLOADING ({len(riders)} riders | {status_label})"
    elif status_label == "rear_view_skipped":
        banner_bg = (90, 90, 90)
        banner_txt = "SKIPPED (Rear view out of front-cabin scope)"
    else:
        banner_bg = (30, 135, 45)
        banner_txt = f"LEGAL LOAD ({len(riders)} rider | {status_label})"

    cv2.rectangle(annotated, (0, 0), (w, 34), banner_bg, -1)
    cv2.putText(annotated, banner_txt, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2)
    return annotated


def main():
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Custom rickshaw model not found at {MODEL_PATH}")
        print("Place rickshaw_overload_best.pt inside your models/ folder first.")
        sys.exit(1)

    if not os.path.isdir(RICKSHAW_DIR):
        print(f"Error: Rickshaws crops directory not found at {RICKSHAW_DIR}")
        sys.exit(1)

    if CLEAN_OUTPUT_BEFORE_RUN and os.path.exists(OUTPUT_DIR):
        try:
            shutil.rmtree(OUTPUT_DIR)
        except PermissionError as e:
            print(f"Warning: Could not clean {OUTPUT_DIR} ({e}); overwriting in place.")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"Loading custom rickshaw detector: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)
    ws_class_id, rider_class_id = resolve_class_ids(model.names)
    print(f"Resolved class IDs -> windshield: {ws_class_id} ({model.names[ws_class_id]}), "
          f"front_rider: {rider_class_id} ({model.names[rider_class_id]})")

    neighbors_by_frame = load_neighbor_vehicles(POSITIONS_CSV)
    crop_meta = load_crop_metadata(METADATA_CSV)

    id_folders = sorted([
        f for f in os.listdir(RICKSHAW_DIR)
        if os.path.isdir(os.path.join(RICKSHAW_DIR, f)) and f.startswith("id_")
    ])

    all_records = []
    skipped_rear_tracks = 0
    total_filtered_bleed = 0

    for id_folder in id_folders:
        folder_path = os.path.join(RICKSHAW_DIR, id_folder)
        id_out_dir = os.path.join(OUTPUT_DIR, id_folder)
        os.makedirs(id_out_dir, exist_ok=True)

        target_tid = parse_numeric_track_id(id_folder)
        front_mode = is_front_view(id_folder)

        img_files = sorted([
            f for f in os.listdir(folder_path)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
            and "plate" not in f.lower()
            and "windshield" not in f.lower()
        ])

        if not front_mode:
            skipped_rear_tracks += 1
            for filename in img_files:
                img_path = os.path.join(folder_path, filename)
                img = cv2.imread(img_path)
                if img is None:
                    continue
                out_path = os.path.join(id_out_dir, f"rickshaw_{filename}")
                annotated = draw_overlay(img, None, [], [], "rear_view_skipped", False)
                cv2.imwrite(out_path, annotated)
                all_records.append({
                    "vehicle_id": id_folder,
                    "filename": filename,
                    "view_mode": "rear_view_skipped",
                    "viol_limit": FRONT_OCCUPANT_LIMIT,
                    "occupant_count": 0,
                    "frame_status": "out_of_scope_rear",
                    "frame_violation": False,
                    "track_confirmed_violation": False,
                    "track_violation_frames": 0,
                    "track_total_frames": len(img_files),
                    "filtered_bleed_count": 0,
                    "mean_conf": 0.0,
                    "cues": "",
                    "confidences": "",
                    "annotated_path": out_path,
                    "source_path": img_path,
                })
            continue

        track_records = []
        for filename in img_files:
            img_path = os.path.join(folder_path, filename)
            img = cv2.imread(img_path)
            if img is None:
                continue

            h, w = img.shape[:2]
            frame_idx = parse_frame_idx(filename)
            meta = crop_meta.get((id_folder, filename))

            if meta is not None:
                ux1 = max(0, meta["orig_x1"] - meta["crop_x1"])
                uy1 = max(0, meta["orig_y1"] - meta["crop_y1"])
                ux2 = min(w, meta["orig_x2"] - meta["crop_x1"])
                uy2 = min(h, meta["orig_y2"] - meta["crop_y1"])
                target_abs_cx = 0.5 * (meta["orig_x1"] + meta["orig_x2"])
            else:
                ux1, uy1, ux2, uy2 = 0, 0, w, h
                target_abs_cx = None

            target_cx = 0.5 * (ux1 + ux2)
            target_cy = 0.5 * (uy1 + uy2)

            results = model.predict(img, imgsz=INFER_IMGSZ, conf=INFER_CONF, iou=INFER_IOU, verbose=False)
            boxes = results[0].boxes if results else None

            ws_candidates = []
            rider_candidates = []
            filtered_boxes = []

            if boxes is not None and len(boxes) > 0:
                for b in boxes:
                    x1, y1, x2, y2 = [int(round(v)) for v in b.xyxy[0].tolist()]
                    conf = float(b.conf[0])
                    cls_id = int(b.cls[0])
                    cx = 0.5 * (x1 + x2)
                    cy = 0.5 * (y1 + y2)

                    is_nb, nb_tag = belongs_to_neighbor(
                        cx, cy, meta, frame_idx, target_tid, target_abs_cx, neighbors_by_frame
                    )
                    if is_nb:
                        filtered_boxes.append((x1, y1, x2, y2, nb_tag))
                        total_filtered_bleed += 1
                        continue

                    if cls_id == ws_class_id and conf >= WINDSHIELD_MIN_CONF:
                        dist_norm = ((cx - target_cx) / max(1.0, float(w))) ** 2 + (
                            (cy - target_cy) / max(1.0, float(h))
                        ) ** 2
                        score = conf - 0.35 * dist_norm
                        ws_candidates.append((x1, y1, x2, y2, conf, score))
                    elif cls_id == rider_class_id and conf >= RIDER_MIN_CONF:
                        rider_candidates.append((x1, y1, x2, y2, conf))

            primary_ws = None
            if ws_candidates:
                ws_candidates.sort(key=lambda item: item[5], reverse=True)
                best_ws = ws_candidates[0]
                primary_ws = best_ws[:5]
                for extra_ws in ws_candidates[1:]:
                    filtered_boxes.append((extra_ws[0], extra_ws[1], extra_ws[2], extra_ws[3], "extra_ws"))
                    total_filtered_bleed += 1

            deduped_riders = deduplicate_boxes(rider_candidates)
            associated_riders = []

            if primary_ws is not None:
                wx1, wy1, wx2, wy2, _ = primary_ws
                ww = float(max(1, wx2 - wx1))
                wh = float(max(1, wy2 - wy1))

                env_x1 = wx1 - ww * SIDE_MARGIN_RATIO
                env_x2 = wx2 + ww * SIDE_MARGIN_RATIO
                env_y1 = wy1 - wh * TOP_MARGIN_RATIO
                env_y2 = wy2 + wh * BOTTOM_MARGIN_RATIO
                edge_pad = ww * EXTERIOR_EDGE_TOL

                for rx1, ry1, rx2, ry2, rconf in deduped_riders:
                    rcx = 0.5 * (rx1 + rx2)
                    rcy = 0.5 * (ry1 + ry2)
                    if env_x1 <= rcx <= env_x2 and env_y1 <= rcy <= env_y2:
                        if rcx < (wx1 - edge_pad) or rcx > (wx2 + edge_pad):
                            zone = "EXTERIOR_SIDE"
                        else:
                            zone = "INSIDE_GLASS"
                        associated_riders.append((rx1, ry1, rx2, ry2, rconf, zone))
                    else:
                        filtered_boxes.append((rx1, ry1, rx2, ry2, "outside_cab"))
                        total_filtered_bleed += 1
            else:
                # Fallback if windshield is missed on an extreme close-up crop
                for rx1, ry1, rx2, ry2, rconf in deduped_riders:
                    rcx = 0.5 * (rx1 + rx2)
                    rcy = 0.5 * (ry1 + ry2)
                    if ux1 <= rcx <= ux2 and uy1 <= rcy <= uy2:
                        associated_riders.append((rx1, ry1, rx2, ry2, rconf, "NO_WS_FALLBACK"))
                    else:
                        filtered_boxes.append((rx1, ry1, rx2, ry2, "outside_crop"))
                        total_filtered_bleed += 1

            occ_count = len(associated_riders)
            has_exterior = any(r[5] == "EXTERIOR_SIDE" for r in associated_riders)

            # Overloading triggers if 2+ riders are in the front cab OR 1+ rider hangs outside the windshield edge
            frame_violation = (occ_count >= FRONT_OCCUPANT_LIMIT) or (occ_count >= 1 and has_exterior)

            sorted_r_confs = sorted([r[4] for r in associated_riders], reverse=True)
            ws_conf_val = primary_ws[4] if primary_ws is not None else 0.0
            strong_single_pair = (
                len(sorted_r_confs) >= 2
                and ws_conf_val >= SINGLE_FRAME_WS_CONF
                and sorted_r_confs[0] >= SINGLE_FRAME_R1_CONF
                and sorted_r_confs[1] >= SINGLE_FRAME_R2_CONF
            )

            status_label = "front_custom_yolo" if primary_ws is not None else "no_ws_detected"
            frame_status = "overloading_frame" if frame_violation else "legal_load"

            annotated = draw_overlay(img, primary_ws, associated_riders, filtered_boxes, status_label, frame_violation)
            out_path = os.path.join(id_out_dir, f"rickshaw_{filename}")
            cv2.imwrite(out_path, annotated)

            mean_conf = (sum(r[4] for r in associated_riders) / occ_count) if occ_count > 0 else 0.0
            cue_str = ";".join([r[5] for r in associated_riders])
            conf_str = ";".join([f"{r[4]:.2f}" for r in associated_riders])

            track_records.append({
                "vehicle_id": id_folder,
                "filename": filename,
                "view_mode": status_label,
                "viol_limit": FRONT_OCCUPANT_LIMIT,
                "occupant_count": occ_count,
                "frame_status": frame_status,
                "frame_violation": frame_violation,
                "strong_single_pair": strong_single_pair,
                "filtered_bleed_count": len(filtered_boxes),
                "mean_conf": round(mean_conf, 3),
                "cues": cue_str,
                "confidences": conf_str,
                "annotated_path": out_path,
                "source_path": img_path,
            })

        viol_frames = [r for r in track_records if r["frame_violation"]]
        total_track_frames = len(track_records)
        track_confirmed = (len(viol_frames) >= MIN_VIOLATION_FRAMES) or any(
            r["strong_single_pair"] for r in viol_frames
        )

        for r in track_records:
            r["track_confirmed_violation"] = track_confirmed
            r["track_violation_frames"] = len(viol_frames)
            r["track_total_frames"] = total_track_frames
            all_records.append(r)

    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "vehicle_id", "filename", "view_mode", "viol_limit", "occupant_count",
            "frame_status", "track_confirmed_violation", "track_violation_frames",
            "track_total_frames", "filtered_bleed_count", "mean_conf",
            "cues", "confidences", "annotated_path", "source_path"
        ])
        for r in all_records:
            writer.writerow([
                r["vehicle_id"], r["filename"], r["view_mode"], r["viol_limit"], r["occupant_count"],
                r["frame_status"], r["track_confirmed_violation"], r["track_violation_frames"],
                r["track_total_frames"], r["filtered_bleed_count"], r["mean_conf"],
                r["cues"], r["confidences"], r["annotated_path"], r["source_path"]
            ])

    confirmed_ricks = sorted({r["vehicle_id"] for r in all_records if r["track_confirmed_violation"]})
    fluke_ricks = sorted({
        r["vehicle_id"] for r in all_records
        if r.get("frame_violation", False) and not r.get("track_confirmed_violation", False)
    })

    print("\n" + "=" * 64)
    print("CUSTOM YOLOv8s RICKSHAW OVERLOADING DETECTION COMPLETE")
    print("=" * 64)
    print(f"Total rickshaw tracks evaluated      : {len(id_folders)}")
    print(f"Rear-view tracks skipped (scope)     : {skipped_rear_tracks}")
    print(f"Front-view tracks evaluated          : {len(id_folders) - skipped_rear_tracks}")
    print(f"Filtered neighbor/outside detections : {total_filtered_bleed}")
    print(f"Single-frame flukes suppressed       : {len(fluke_ricks)} rickshaws")
    print(f"Confirmed overloading rickshaws      : {len(confirmed_ricks)} -> {confirmed_ricks}")
    print(f"Results CSV saved at                 : {CSV_PATH}")


if __name__ == "__main__":
    main()