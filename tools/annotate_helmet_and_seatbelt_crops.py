"""
Batch Bounding Box Annotator for Helmet and Seatbelt Crops
----------------------------------------------------------
Reads normalized YOLO label files from:
  - output/dataset_helmet/labels/*.txt
  - output/dataset_seatbelt/labels/*.txt
Draws high-visibility colored bounding boxes, labels, and top status banners,
and saves the annotated images into:
  - output/dataset_helmet/annotated/annotated_*.jpg
  - output/dataset_seatbelt/annotated/annotated_*.jpg

Fixes:
- Clean ASCII status banners without unicode emoji corruption (no '????').
- Proper multi-detection counting (displays both compliant and violation counts).
- Smart label positioning inside crop boundaries to avoid top-edge clipping.
"""

import os
import sys
import glob
import cv2
import numpy as np

# Fix Windows console encoding
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.normpath(os.path.join(SCRIPT_DIR, ".."))
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")


def annotate_crops(images_dir, labels_dir, output_dir, class_map, banner_prefix):
    os.makedirs(output_dir, exist_ok=True)
    img_files = glob.glob(os.path.join(images_dir, "*.jpg"))
    print(f"\nProcessing {len(img_files)} images from {images_dir}...")

    success_count = 0
    for idx, img_path in enumerate(img_files, 1):
        fname = os.path.basename(img_path)
        base_stem = os.path.splitext(fname)[0]
        lbl_path = os.path.join(labels_dir, f"{base_stem}.txt")

        img = cv2.imread(img_path)
        if img is None:
            continue

        h, w = img.shape[:2]
        annotated = img.copy()

        count_viol = 0
        count_comp = 0
        detections = []

        if os.path.exists(lbl_path):
            with open(lbl_path, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        cls_id = int(parts[0])
                        xc = float(parts[1]) * w
                        yc = float(parts[2]) * h
                        bw = float(parts[3]) * w
                        bh = float(parts[4]) * h

                        x1 = max(0, int(xc - bw / 2))
                        y1 = max(0, int(yc - bh / 2))
                        x2 = min(w, int(xc + bw / 2))
                        y2 = min(h, int(yc + bh / 2))

                        info = class_map.get(cls_id, {"label": f"Class {cls_id}", "color": (200, 200, 200), "is_viol": False})
                        if info["is_viol"]:
                            count_viol += 1
                        else:
                            count_comp += 1

                        detections.append((x1, y1, x2, y2, info["color"], info["label"]))

        # Draw detections
        for x1, y1, x2, y2, color, lbl_text in detections:
            # Draw thick bounding box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)

            # Determine label position (outside if fits, otherwise inside)
            (tw, th), _ = cv2.getTextSize(lbl_text, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 2)
            if y1 - 22 >= 0:
                bg_y1, bg_y2 = y1 - 22, y1
                text_y = y1 - 6
            else:
                bg_y1, bg_y2 = y1, y1 + 22
                text_y = y1 + 17

            # Draw label background with subtle border
            cv2.rectangle(annotated, (x1, bg_y1), (x1 + tw + 8, bg_y2), color, -1)
            cv2.rectangle(annotated, (x1, bg_y1), (x1 + tw + 8, bg_y2), (0, 0, 0), 1)
            cv2.putText(annotated, lbl_text, (x1 + 4, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 0, 0), 2)

        # Top Status Banner (Dynamic height & clean ASCII text)
        banner_h = 36
        banner = np.zeros((banner_h, w, 3), dtype=np.uint8)

        if count_viol > 0:
            banner[:] = (0, 0, 220)  # Red
            if count_comp > 0:
                banner_text = f"[VIOLATION] {banner_prefix} (No {banner_prefix.capitalize()}: {count_viol}, With: {count_comp})"
            else:
                banner_text = f"[VIOLATION] {banner_prefix} DETECTED ({count_viol})"
        elif count_comp > 0:
            banner[:] = (30, 140, 30)  # Green
            banner_text = f"[OK] {banner_prefix} COMPLIANT ({count_comp} Detected)"
        else:
            banner[:] = (55, 55, 70)  # Dark Gray
            banner_text = f"[UNLABELED] NO {banner_prefix.upper()} DETECTIONS"

        # Calculate font scale to fit banner width cleanly
        font_scale = 0.55 if w > 250 else 0.45
        cv2.putText(banner, banner_text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 2)

        final_img = np.vstack([banner, annotated])
        out_fname = f"annotated_{fname}"
        cv2.imwrite(os.path.join(output_dir, out_fname), final_img)
        success_count += 1

        if idx % 300 == 0 or idx == len(img_files):
            print(f"[{idx}/{len(img_files)}] Annotated {idx} images...", flush=True)

    print(f"✅ Successfully annotated {success_count} images into {output_dir}")


def main():
    print("=" * 70)
    print("🎨 BATCH BOUNDING BOX RENDERER (HELMET & SEATBELT)")
    print("=" * 70)

    # 1. Helmet Annotations
    helmet_class_map = {
        0: {"label": "With Helmet", "color": (0, 220, 0), "is_viol": False},
        1: {"label": "Without Helmet", "color": (0, 0, 255), "is_viol": True}
    }
    annotate_crops(
        images_dir=os.path.join(OUTPUT_DIR, "dataset_helmet", "images"),
        labels_dir=os.path.join(OUTPUT_DIR, "dataset_helmet", "labels"),
        output_dir=os.path.join(OUTPUT_DIR, "dataset_helmet", "annotated"),
        class_map=helmet_class_map,
        banner_prefix="HELMET"
    )

    # 2. Seatbelt Annotations
    seatbelt_class_map = {
        0: {"label": "No Seatbelt", "color": (0, 0, 255), "is_viol": True},
        1: {"label": "Seatbelt", "color": (0, 220, 0), "is_viol": False}
    }
    annotate_crops(
        images_dir=os.path.join(OUTPUT_DIR, "dataset_seatbelt", "images"),
        labels_dir=os.path.join(OUTPUT_DIR, "dataset_seatbelt", "labels"),
        output_dir=os.path.join(OUTPUT_DIR, "dataset_seatbelt", "annotated"),
        class_map=seatbelt_class_map,
        banner_prefix="SEATBELT"
    )


if __name__ == "__main__":
    main()
