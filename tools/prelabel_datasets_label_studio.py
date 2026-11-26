"""
Pre-label Seatbelt & Helmet Datasets for Label Studio & YOLO Training
----------------------------------------------------------------------
Runs the existing YOLO models:
  - Models/seatbelt.pt on output/dataset_seatbelt/images/
  - Models/helmet.pt on output/dataset_helmet/images/

Generates:
  1. Standard YOLO format .txt annotations in output/<dataset>/labels/
  2. classes.txt in each dataset folder
  3. Ready-to-import Label Studio JSON files:
     - output/dataset_seatbelt/label_studio_seatbelt_import.json
     - output/dataset_helmet/label_studio_helmet_import.json
  4. Visual preview images with bounding boxes drawn in output/<dataset>/previews/
  5. Zero-detection manifests for manual review

Usage:
  # Pre-label both datasets:
  python scripts/prelabel_datasets_label_studio.py

  # Pre-label only seatbelt:
  python scripts/prelabel_datasets_label_studio.py --target seatbelt

  # Pre-label only helmet with custom confidence:
  python scripts/prelabel_datasets_label_studio.py --target helmet --conf 0.30
"""

import os
import sys
import json
import argparse
import cv2
import numpy as np
from ultralytics import YOLO

# Fix Windows console encoding for Unicode/emojis
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.normpath(os.path.join(SCRIPT_DIR, ".."))

VALID_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def draw_prediction_box(img, x1, y1, x2, y2, label_text, conf, color=(0, 255, 0)):
    """Draws a clean bounding box with background label banner."""
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    caption = f"{label_text} {conf:.2f}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(caption, font, font_scale, thickness)

    bg_y1 = max(0, y1 - th - baseline - 4)
    bg_y2 = y1
    bg_x2 = min(img.shape[1], x1 + tw + 6)
    cv2.rectangle(img, (x1, bg_y1), (bg_x2, bg_y2), color, -1)
    cv2.putText(img, caption, (x1 + 3, y1 - baseline - 2), font, font_scale, (0, 0, 0), thickness, cv2.LINE_AA)


def prelabel_dataset(
    dataset_name: str,
    images_dir: str,
    labels_dir: str,
    json_path: str,
    preview_dir: str,
    zero_det_path: str,
    model_path: str,
    conf_thresh: float = 0.25,
    url_prefix: str = None,
    max_previews: int = 20
):
    print("\n" + "=" * 75)
    print(f"🏷️  PRE-LABELING: {dataset_name.upper()} DATASET")
    print("=" * 75)
    print(f"📁 Images Source    : {images_dir}")
    print(f"📁 YOLO Labels      : {labels_dir}")
    print(f"📄 Label Studio JSON: {json_path}")
    print(f"🖼️ Previews Dir     : {preview_dir}")
    print(f"🧠 Model Weights    : {model_path}")
    print(f"🎯 Conf Threshold   : {conf_thresh}")

    if not os.path.isdir(images_dir):
        print(f"⚠️ Warning: Images directory does not exist: {images_dir}")
        return

    image_files = sorted([f for f in os.listdir(images_dir) if f.lower().endswith(VALID_EXTENSIONS)])
    total_images = len(image_files)
    if total_images == 0:
        print(f"ℹ️ No images found in: {images_dir}")
        return

    if not os.path.isfile(model_path):
        print(f"❌ Error: Model weights not found at: {model_path}")
        return

    os.makedirs(labels_dir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(json_path)), exist_ok=True)
    os.makedirs(preview_dir, exist_ok=True)

    print(f"🔍 Found {total_images} images to process. Loading model...")
    model = YOLO(model_path)
    class_names = model.names
    print(f"✅ Model loaded successfully. Classes: {class_names}")

    # Write classes.txt
    classes_file = os.path.join(os.path.dirname(labels_dir), "classes.txt")
    with open(classes_file, "w", encoding="utf-8") as f:
        for idx in sorted(class_names.keys()):
            f.write(f"{class_names[idx]}\n")
    print(f"📋 Exported class index to {classes_file}")

    if not url_prefix:
        # Default URL prefix for Label Studio local storage
        url_prefix = f"/data/local-files/?d={os.path.basename(os.path.dirname(images_dir))}%2Fimages%2F"

    images_with_dets = 0
    total_boxes = 0
    zero_detections = []
    tasks = []
    class_counts = {name: 0 for name in class_names.values()}
    preview_saved_count = 0

    for idx, fname in enumerate(image_files, 1):
        img_path = os.path.join(images_dir, fname)

        # Read image to get exact width and height
        cv_img = cv2.imread(img_path)
        if cv_img is None:
            print(f"⚠️ Could not load image: {fname}")
            zero_detections.append(fname)
            continue

        img_h, img_w = cv_img.shape[:2]

        try:
            results = model.predict(cv_img, conf=conf_thresh, verbose=False)
        except Exception as e:
            print(f"⚠️ Error running prediction on {fname}: {e}")
            zero_detections.append(fname)
            continue

        yolo_lines = []
        ls_results = []
        preview_img = cv_img.copy() if preview_saved_count < max_previews else None

        if results and len(results) > 0 and results[0].boxes is not None and len(results[0].boxes) > 0:
            boxes = results[0].boxes
            confs = boxes.conf.cpu().numpy()
            clss = boxes.cls.cpu().numpy().astype(int)
            xyxy_boxes = boxes.xyxy.cpu().numpy()
            xywhn_boxes = boxes.xywhn.cpu().numpy()

            for i in range(len(boxes)):
                conf = float(confs[i])
                if conf < conf_thresh:
                    continue

                cls_id = int(clss[i])
                label_str = class_names.get(cls_id, f"class_{cls_id}")
                class_counts[label_str] = class_counts.get(label_str, 0) + 1

                # YOLO normalized coords (xc, yc, w, h)
                xc, yc, w, h = map(float, xywhn_boxes[i])
                xc = max(0.0, min(1.0, xc))
                yc = max(0.0, min(1.0, yc))
                w = max(0.0, min(1.0, w))
                h = max(0.0, min(1.0, h))
                yolo_lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")

                # Label Studio coordinates (percentages 0-100)
                ls_x = max(0.0, min(100.0, (xc - w / 2.0) * 100.0))
                ls_y = max(0.0, min(100.0, (yc - h / 2.0) * 100.0))
                ls_w = max(0.0, min(100.0, w * 100.0))
                ls_h = max(0.0, min(100.0, h * 100.0))

                ls_results.append({
                    "from_name": "label",
                    "to_name": "image",
                    "type": "rectanglelabels",
                    "score": round(conf, 4),
                    "value": {
                        "rectanglelabels": [label_str],
                        "x": round(ls_x, 3),
                        "y": round(ls_y, 3),
                        "width": round(ls_w, 3),
                        "height": round(ls_h, 3)
                    }
                })

                # Visual preview box
                if preview_img is not None:
                    x1, y1, x2, y2 = map(int, xyxy_boxes[i])
                    box_color = (0, 200, 255) if "no" in label_str.lower() or "without" in label_str.lower() else (0, 255, 100)
                    draw_prediction_box(preview_img, x1, y1, x2, y2, label_str, conf, color=box_color)

        # Save YOLO annotation txt file
        stem = os.path.splitext(fname)[0]
        txt_path = os.path.join(labels_dir, f"{stem}.txt")
        if len(yolo_lines) > 0:
            images_with_dets += 1
            total_boxes += len(yolo_lines)
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write("\n".join(yolo_lines) + "\n")
        else:
            zero_detections.append(fname)
            # Write empty label file if no detections, so YOLO knows it's a negative background example
            with open(txt_path, "w", encoding="utf-8") as f:
                pass

        # Save preview image if applicable
        if preview_img is not None and len(yolo_lines) > 0:
            preview_out = os.path.join(preview_dir, f"preview_{fname}")
            cv2.imwrite(preview_out, preview_img)
            preview_saved_count += 1

        # Add to Label Studio task list
        task_entry = {
            "data": {
                "image": url_prefix + fname
            },
            "predictions": [{
                "model_version": f"{dataset_name}_v1",
                "result": ls_results
            }]
        }
        tasks.append(task_entry)

        if idx % 50 == 0 or idx == total_images:
            pct = (idx / total_images) * 100.0
            print(f"  ⏳ [{idx}/{total_images}] ({pct:.1f}%) | "
                  f"Labeled Images: {images_with_dets} | Boxes: {total_boxes}")

    # Write Label Studio JSON import
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(tasks, f, indent=2)

    # Write zero detections file
    with open(zero_det_path, "w", encoding="utf-8") as f:
        for zf in zero_detections:
            f.write(f"{zf}\n")

    det_rate = (images_with_dets / total_images * 100.0) if total_images > 0 else 0.0
    print("\n" + "-" * 75)
    print(f"📊 {dataset_name.upper()} PRE-LABELING COMPLETED")
    print(f"   • Total Images Processed : {total_images}")
    print(f"   • Images with Detections : {images_with_dets} ({det_rate:.1f}%)")
    print(f"   • Total Bounding Boxes   : {total_boxes}")
    print(f"   • Zero Detection Images  : {len(zero_detections)}")
    print(f"   • Class Breakdown        : {class_counts}")
    print(f"   • YOLO Labels Dir        : {labels_dir}")
    print(f"   • Label Studio JSON      : {json_path}")
    print(f"   • Previews Dir           : {preview_dir} ({preview_saved_count} saved)")
    print("-" * 75)


def main():
    parser = argparse.ArgumentParser(description="Pre-label Seatbelt & Helmet Datasets for Label Studio")
    parser.add_argument("--target", type=str, choices=["all", "seatbelt", "helmet"], default="all",
                        help="Target dataset: 'all', 'seatbelt', or 'helmet' (default: all)")
    parser.add_argument("--conf", type=float, default=0.25,
                        help="Confidence cutoff threshold for predictions (default: 0.25)")
    parser.add_argument("--max-previews", type=int, default=20,
                        help="Maximum visual annotated preview images to save (default: 20)")
    parser.add_argument("--seatbelt-model", type=str,
                        default=os.path.join(PROJECT_ROOT, "Models", "seatbelt.pt"),
                        help="Path to seatbelt model weights")
    parser.add_argument("--helmet-model", type=str,
                        default=os.path.join(PROJECT_ROOT, "Models", "helmet.pt"),
                        help="Path to helmet model weights")
    args = parser.parse_args()

    print("\n" + "#" * 75)
    print("🏷️  MASTER PRE-LABELING PIPELINE (SEATBELT & HELMET)")
    print("#" * 75)

    # 1. Seatbelt Dataset
    if args.target in ["all", "seatbelt"]:
        sb_img_dir = os.path.join(PROJECT_ROOT, "output", "dataset_seatbelt", "images")
        sb_lbl_dir = os.path.join(PROJECT_ROOT, "output", "dataset_seatbelt", "labels")
        sb_json_path = os.path.join(PROJECT_ROOT, "output", "dataset_seatbelt", "label_studio_seatbelt_import.json")
        sb_prev_dir = os.path.join(PROJECT_ROOT, "output", "dataset_seatbelt", "previews")
        sb_zero_path = os.path.join(PROJECT_ROOT, "output", "dataset_seatbelt", "zero_detections.txt")

        prelabel_dataset(
            dataset_name="seatbelt",
            images_dir=sb_img_dir,
            labels_dir=sb_lbl_dir,
            json_path=sb_json_path,
            preview_dir=sb_prev_dir,
            zero_det_path=sb_zero_path,
            model_path=args.seatbelt_model,
            conf_thresh=args.conf,
            url_prefix="/data/local-files/?d=Intelligent-Traffic-Violation-Detection-System%2Foutput%2Fdataset_seatbelt%2Fimages%2F",
            max_previews=args.max_previews
        )

    # 2. Helmet Dataset
    if args.target in ["all", "helmet"]:
        hm_img_dir = os.path.join(PROJECT_ROOT, "output", "dataset_helmet", "images")
        hm_lbl_dir = os.path.join(PROJECT_ROOT, "output", "dataset_helmet", "labels")
        hm_json_path = os.path.join(PROJECT_ROOT, "output", "dataset_helmet", "label_studio_helmet_import.json")
        hm_prev_dir = os.path.join(PROJECT_ROOT, "output", "dataset_helmet", "previews")
        hm_zero_path = os.path.join(PROJECT_ROOT, "output", "dataset_helmet", "zero_detections.txt")

        prelabel_dataset(
            dataset_name="helmet",
            images_dir=hm_img_dir,
            labels_dir=hm_lbl_dir,
            json_path=hm_json_path,
            preview_dir=hm_prev_dir,
            zero_det_path=hm_zero_path,
            model_path=args.helmet_model,
            conf_thresh=args.conf,
            url_prefix="/data/local-files/?d=Intelligent-Traffic-Violation-Detection-System%2Foutput%2Fdataset_helmet%2Fimages%2F",
            max_previews=args.max_previews
        )

    print("\n" + "#" * 75)
    print("✅ PRE-LABELING PIPELINE COMPLETED SUCCESSFULLY!")
    print("#" * 75 + "\n")


if __name__ == "__main__":
    main()

