import os
import sys
import csv
import math
import shutil
import cv2
from ultralytics import YOLO

# Fix Windows console encoding for Unicode/emojis
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# -------------------------
# PATHS
# -------------------------
# Support both ../models and ../Models directory casing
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
TARGET_CATEGORIES = ("Cars", "Rickshaws")
EXCLUDED_VIDEO_TAGS = ("back", "rear")
REQUIRE_FRONT_TAG = True          # Set False if some front videos lack 'front' in filename
REQUIRED_FRONT_TAGS = ("front",)

CONF_THRES = 0.40                 # Windshield detection confidence threshold
NMS_IOU_THRES = 0.50              # Overlap threshold for duplicate suppression
CROP_PADDING_RATIO = 0.05         # 5% padding around windshield box so A-pillar belt anchor stays visible
CLEAN_OUTPUT_BEFORE_RUN = True    # Wipe old windshield_crops folder before running


def select_primary_windshield(boxes, img_w, img_h):
    """
    Picks the target vehicle's primary windshield when background cars appear
    in the padded margins, balancing YOLO confidence with central proximity.
    """
    best_score = -1.0
    best_box = None
    best_conf = 0.0

    img_cx = img_w / 2.0
    img_cy = img_h / 2.0
    max_dist = math.hypot(img_cx, img_cy) + 1e-6

    for box in boxes:
        conf = float(box.conf[0])
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        box_cx = 0.5 * (x1 + x2)
        box_cy = 0.5 * (y1 + y2)

        # Normalized distance from crop center (0.0 = dead center, 1.0 = corner)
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

    if CLEAN_OUTPUT_BEFORE_RUN and os.path.exists(WINDSHIELD_OUT_DIR):
        shutil.rmtree(WINDSHIELD_OUT_DIR)
    os.makedirs(WINDSHIELD_OUT_DIR, exist_ok=True)

    print(f"Loading windshield detector: {WINDSHIELD_MODEL_PATH}")
    model = YOLO(WINDSHIELD_MODEL_PATH)

    csv_file = open(METADATA_CSV_PATH, "w", newline="", encoding="utf-8")
    writer = csv.writer(csv_file)
    writer.writerow([
        "category", "vehicle_id", "source_filename", "source_path",
        "windshield_path", "confidence",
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
            print(f"Warning: Category directory not found, skipping: {cat_dir}")
            continue

        print(f"\nProcessing category: {category}")
        id_folders = sorted([
            f for f in os.listdir(cat_dir)
            if os.path.isdir(os.path.join(cat_dir, f)) and f.startswith("id_")
        ])

        cat_images = 0
        cat_extracted = 0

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
                cat_images += 1
                total_images += 1

                results = model.predict(
                    img,
                    conf=CONF_THRES,
                    iou=NMS_IOU_THRES,
                    verbose=False
                )
                boxes = results[0].boxes if results else None

                if boxes is None or len(boxes) == 0:
                    continue

                primary_box, conf = select_primary_windshield(boxes, w, h)
                if primary_box is None:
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

                ws_crop = img[py1:py2, px1:px2]
                if ws_crop.size == 0:
                    continue

                os.makedirs(out_id_dir, exist_ok=True)
                stem, _ = os.path.splitext(filename)
                ws_filename = f"{stem}_windshield.jpg"
                ws_out_path = os.path.join(out_id_dir, ws_filename)
                cv2.imwrite(ws_out_path, ws_crop)

                writer.writerow([
                    category, id_folder, filename, img_path,
                    ws_out_path, f"{conf:.4f}",
                    raw_x1, raw_y1, raw_x2, raw_y2,
                    px1, py1, px2, py2,
                    px2 - px1, py2 - py1, len(boxes)
                ])

                cat_extracted += 1
                total_extracted += 1

        rate = (cat_extracted / cat_images * 100.0) if cat_images > 0 else 0.0
        print(f"  {category}: extracted {cat_extracted}/{cat_images} windshields ({rate:.1f}%)")

    csv_file.close()

    print("\n" + "=" * 55)
    print("WINDSHIELD EXTRACTION COMPLETE")
    print("=" * 55)
    print(f"Skipped rear/back folders      : {skipped_back}")
    print(f"Skipped non-front folders      : {skipped_unlabeled}")
    print(f"Total front vehicle images     : {total_images}")
    print(f"Total windshields extracted    : {total_extracted}")
    print(f"Crops saved under              : {WINDSHIELD_OUT_DIR}")
    print(f"Metadata CSV saved at          : {METADATA_CSV_PATH}")


if __name__ == "__main__":
    main()