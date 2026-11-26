import os
import sys
import csv
import math
import shutil
import cv2
from ultralytics import YOLO

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# -------------------------
# PATHS
# -------------------------
MODEL_CANDIDATES = [
    os.path.normpath(os.path.join(SCRIPT_DIR, "../models/yolov8s_windshield_best.pt")),
    os.path.normpath(os.path.join(SCRIPT_DIR, "../Models/yolov8s_windshield_best.pt")),
]
WINDSHIELD_MODEL_PATH = next((p for p in MODEL_CANDIDATES if os.path.exists(p)), MODEL_CANDIDATES[0])

BASE_DIR = os.path.normpath(os.path.join(SCRIPT_DIR, "../output/cropped_photos"))
WINDSHIELD_OUT_DIR = os.path.normpath(os.path.join(SCRIPT_DIR, "../output/windshield_crops"))
METADATA_CSV_PATH = os.path.join(WINDSHIELD_OUT_DIR, "windshield_metadata.csv")

# -------------------------
# CONFIGURATION
# -------------------------
TARGET_CATEGORIES = ("Cars",)      # Rickshaws now use custom rickshaw_overload_best.pt directly
EXCLUDED_VIDEO_TAGS = ("back", "rear")
REQUIRE_FRONT_TAG = True
REQUIRED_FRONT_TAGS = ("front",)

CONF_THRES = 0.40
NMS_IOU_THRES = 0.50
CROP_PADDING_RATIO = 0.05
SAVE_WINDSHIELD_CROPS = True
CLEAN_OUTPUT_BEFORE_RUN = True

# Spatial guards against early-frame road hallucinations in zone0 crops
MAX_BOX_CENTER_Y_RATIO = 0.75
MAX_BOX_AREA_RATIO = 0.55


def safe_clean_output(out_dir, categories):
    if not os.path.exists(out_dir):
        return
    for cat in categories:
        cat_out = os.path.join(out_dir, cat)
        if os.path.exists(cat_out):
            try:
                shutil.rmtree(cat_out)
            except PermissionError as e:
                print(f"Warning: Could not remove {cat_out} ({e}). Overwriting in place.")


def select_primary_windshield(boxes, img_w, img_h):
    best_score = -1.0
    best_box = None
    best_conf = 0.0

    img_cx = img_w / 2.0
    img_cy = img_h / 2.0
    max_dist = math.hypot(img_cx, img_cy) + 1e-6
    img_area = float(max(1, img_w * img_h))

    for box in boxes:
        conf = float(box.conf[0])
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        box_w = max(1.0, x2 - x1)
        box_h = max(1.0, y2 - y1)
        box_cx = 0.5 * (x1 + x2)
        box_cy = 0.5 * (y1 + y2)

        if (box_cy / float(img_h)) > MAX_BOX_CENTER_Y_RATIO:
            continue
        if ((box_w * box_h) / img_area) > MAX_BOX_AREA_RATIO:
            continue

        norm_dist = math.hypot(box_cx - img_cx, box_cy - img_cy) / max_dist
        centrality_weight = max(0.25, 1.0 - 0.65 * norm_dist)
        score = conf * centrality_weight

        if score > best_score:
            best_score = score
            best_box = (x1, y1, x2, y2)
            best_conf = conf

    return best_box, best_conf


def main():
    if not os.path.exists(WINDSHIELD_MODEL_PATH):
        print(f"Error: Windshield model not found at {WINDSHIELD_MODEL_PATH}")
        sys.exit(1)

    if CLEAN_OUTPUT_BEFORE_RUN:
        safe_clean_output(WINDSHIELD_OUT_DIR, TARGET_CATEGORIES)
    os.makedirs(WINDSHIELD_OUT_DIR, exist_ok=True)

    active_csv_path = METADATA_CSV_PATH
    try:
        csv_file = open(active_csv_path, "w", newline="", encoding="utf-8")
    except PermissionError:
        print(f"\n[LOCKED FILE] '{METADATA_CSV_PATH}' is open in another viewer; writing fallback CSV.")
        active_csv_path = os.path.join(WINDSHIELD_OUT_DIR, "windshield_metadata_latest.csv")
        csv_file = open(active_csv_path, "w", newline="", encoding="utf-8")

    print(f"Loading windshield detector: {WINDSHIELD_MODEL_PATH}")
    model = YOLO(WINDSHIELD_MODEL_PATH)

    writer = csv.writer(csv_file)
    writer.writerow([
        "status", "category", "vehicle_id", "source_filename", "source_path",
        "windshield_path", "confidence",
        "img_width", "img_height",
        "ws_x1", "ws_y1", "ws_x2", "ws_y2",
        "pad_x1", "pad_y1", "pad_x2", "pad_y2",
        "ws_width", "ws_height", "total_boxes_in_crop"
    ])

    total_images = 0
    total_extracted = 0
    skipped_back = 0
    skipped_unlabeled = 0

    for category in TARGET_CATEGORIES:
        cat_dir = os.path.join(BASE_DIR, category)
        if not os.path.isdir(cat_dir):
            print(f"Warning: Category directory not found: {cat_dir}")
            continue

        id_folders = sorted([
            f for f in os.listdir(cat_dir)
            if os.path.isdir(os.path.join(cat_dir, f)) and f.startswith("id_")
        ])

        for id_folder in id_folders:
            folder_lower = id_folder.lower()
            if any(tag in folder_lower for tag in EXCLUDED_VIDEO_TAGS):
                skipped_back += 1
                continue
            if REQUIRE_FRONT_TAG and not any(tag in folder_lower for tag in REQUIRED_FRONT_TAGS):
                skipped_unlabeled += 1
                continue

            in_id_dir = os.path.join(cat_dir, id_folder)
            out_id_dir = os.path.join(WINDSHIELD_OUT_DIR, category, id_folder)

            for filename in sorted(os.listdir(in_id_dir)):
                if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                if "plate" in filename.lower() or "windshield" in filename.lower():
                    continue

                img_path = os.path.join(in_id_dir, filename)
                img = cv2.imread(img_path)
                if img is None:
                    continue

                h, w = img.shape[:2]
                total_images += 1

                results = model.predict(img, conf=CONF_THRES, iou=NMS_IOU_THRES, verbose=False)
                boxes = results[0].boxes if results else None

                primary_box, conf = (None, 0.0)
                if boxes is not None and len(boxes) > 0:
                    primary_box, conf = select_primary_windshield(boxes, w, h)

                if primary_box is None:
                    writer.writerow([
                        "missed", category, id_folder, filename, img_path,
                        "", "0.0000", w, h, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                        len(boxes) if boxes is not None else 0
                    ])
                    continue

                raw_x1, raw_y1, raw_x2, raw_y2 = map(int, primary_box)
                raw_x1 = max(0, min(raw_x1, w - 1))
                raw_y1 = max(0, min(raw_y1, h - 1))
                raw_x2 = max(raw_x1 + 1, min(raw_x2, w))
                raw_y2 = max(raw_y1 + 1, min(raw_y2, h))

                box_w = raw_x2 - raw_x1
                box_h = raw_y2 - raw_y1
                pad_x = int(box_w * CROP_PADDING_RATIO)
                pad_y = int(box_h * CROP_PADDING_RATIO)

                px1 = max(0, raw_x1 - pad_x)
                py1 = max(0, raw_y1 - pad_y)
                px2 = min(w, raw_x2 + pad_x)
                py2 = min(h, raw_y2 + pad_y)

                ws_out_path = ""
                if SAVE_WINDSHIELD_CROPS:
                    ws_crop = img[py1:py2, px1:px2]
                    if ws_crop.size > 0:
                        os.makedirs(out_id_dir, exist_ok=True)
                        stem, _ = os.path.splitext(filename)
                        ws_out_path = os.path.join(out_id_dir, f"{stem}_windshield.jpg")
                        cv2.imwrite(ws_out_path, ws_crop)

                writer.writerow([
                    "detected", category, id_folder, filename, img_path,
                    ws_out_path, f"{conf:.4f}", w, h,
                    raw_x1, raw_y1, raw_x2, raw_y2,
                    px1, py1, px2, py2,
                    px2 - px1, py2 - py1, len(boxes)
                ])
                total_extracted += 1

    csv_file.close()
    print("\n" + "=" * 55)
    print("WINDSHIELD CACHE EXTRACTION COMPLETE")
    print("=" * 55)
    print(f"Skipped rear/back folders      : {skipped_back}")
    print(f"Skipped non-front folders      : {skipped_unlabeled}")
    print(f"Total front car images         : {total_images}")
    print(f"Windshields cached             : {total_extracted}")
    print(f"Metadata CSV saved at          : {active_csv_path}")


if __name__ == "__main__":
    main()