import os
import re
import sys
import shutil
import random
from collections import defaultdict

# -------------------------
# DEFAULT PATHS (Override export dir via CLI argument)
# -------------------------
RAW_IMAGES_DIR = r"C:\Users\PMLS\Downloads\dataset\rickshaw_dataset\images"
DEFAULT_EXPORT_DIR = r"C:\Users\PMLS\Downloads\dataset\rickshaw_dataset\ls_export"
OUTPUT_DATASET_DIR = r"C:\Users\PMLS\Downloads\dataset\rickshaw_yolo_ready"

VAL_SPLIT_RATIO = 0.20
RANDOM_SEED = 42
CREATE_ZIP_ARCHIVE = True


def strip_ls_hash_prefix(stem):
    """Removes Label Studio's optional 8-char hex prefix (e.g., '1a2b3c4d-filename')."""
    return re.sub(r"^[0-9a-fA-F]{8}-", "", stem)


def extract_track_group(clean_stem):
    """Groups sequential frames of the same tracked rickshaw to prevent train/val leakage."""
    return re.sub(r"_frame\d+$", "", clean_stem, flags=re.IGNORECASE)


def build_image_lookup(directories):
    """Maps lowercase filename stems -> full image path across candidate folders."""
    lookup = {}
    valid_exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    for d in directories:
        if not os.path.isdir(d):
            continue
        for fname in os.listdir(d):
            if fname.lower().endswith(valid_exts):
                stem = os.path.splitext(fname)[0].lower()
                if stem not in lookup:
                    lookup[stem] = os.path.join(d, fname)
    return lookup


def main():
    export_dir = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_EXPORT_DIR
    if not os.path.isdir(export_dir):
        print(f"Error: Label Studio export folder not found at:\n  {export_dir}")
        print("Extract your Label Studio export .zip first, then run:")
        print('  python prepare_rickshaw_yolo_dataset.py "C:\\path\\to\\extracted_export"')
        sys.exit(1)

    classes_file = os.path.join(export_dir, "classes.txt")
    if not os.path.exists(classes_file):
        print(f"Error: classes.txt not found inside {export_dir}")
        sys.exit(1)

    with open(classes_file, "r", encoding="utf-8") as f:
        class_names = [line.strip() for line in f if line.strip()]

    if not class_names:
        print("Error: classes.txt is empty.")
        sys.exit(1)

    labels_dir = os.path.join(export_dir, "labels")
    if not os.path.isdir(labels_dir):
        labels_dir = export_dir

    label_files = sorted([
        f for f in os.listdir(labels_dir)
        if f.lower().endswith(".txt") and f.lower() != "classes.txt"
    ])

    if not label_files:
        print(f"Error: No .txt label files found in {labels_dir}")
        sys.exit(1)

    # Search both the export's images/ folder (if exported with images) and the 1,100-image raw folder
    export_images_dir = os.path.join(export_dir, "images")
    img_lookup = build_image_lookup([export_images_dir, RAW_IMAGES_DIR])

    matched_pairs = []
    missing_images = []

    for lf in label_files:
        raw_stem = os.path.splitext(lf)[0]
        clean_stem = strip_ls_hash_prefix(raw_stem)
        img_path = img_lookup.get(raw_stem.lower()) or img_lookup.get(clean_stem.lower())
        if img_path is None:
            missing_images.append(lf)
            continue

        lbl_path = os.path.join(labels_dir, lf)
        track_id = extract_track_group(clean_stem)
        matched_pairs.append({
            "clean_stem": clean_stem,
            "track_id": track_id,
            "img_path": img_path,
            "img_ext": os.path.splitext(img_path)[1].lower(),
            "lbl_path": lbl_path,
        })

    if not matched_pairs:
        print("Error: Could not match any label .txt files to images.")
        sys.exit(1)

    # Group by vehicle track so consecutive frames never split across train and val
    tracks = defaultdict(list)
    for item in matched_pairs:
        tracks[item["track_id"]].append(item)

    track_keys = sorted(tracks.keys())
    rng = random.Random(RANDOM_SEED)
    rng.shuffle(track_keys)

    val_track_count = max(1, int(round(len(track_keys) * VAL_SPLIT_RATIO)))
    val_tracks = set(track_keys[:val_track_count])

    train_items = []
    val_items = []
    for tk in track_keys:
        if tk in val_tracks:
            val_items.extend(tracks[tk])
        else:
            train_items.extend(tracks[tk])

    if os.path.exists(OUTPUT_DATASET_DIR):
        shutil.rmtree(OUTPUT_DATASET_DIR)

    for split in ("train", "val"):
        os.makedirs(os.path.join(OUTPUT_DATASET_DIR, split, "images"), exist_ok=True)
        os.makedirs(os.path.join(OUTPUT_DATASET_DIR, split, "labels"), exist_ok=True)

    front_rider_id = class_names.index("front_rider") if "front_rider" in class_names else None

    def copy_split(items, split_name):
        class_counts = defaultdict(int)
        empty_negatives = 0
        multi_rider_imgs = 0

        for item in items:
            dst_img = os.path.join(OUTPUT_DATASET_DIR, split_name, "images", item["clean_stem"] + item["img_ext"])
            dst_lbl = os.path.join(OUTPUT_DATASET_DIR, split_name, "labels", item["clean_stem"] + ".txt")
            shutil.copy2(item["img_path"], dst_img)
            shutil.copy2(item["lbl_path"], dst_lbl)

            with open(item["lbl_path"], "r", encoding="utf-8") as lf_in:
                lines = [ln.strip() for ln in lf_in if ln.strip()]

            if not lines:
                empty_negatives += 1

            rider_boxes_in_img = 0
            for ln in lines:
                cid = int(ln.split()[0])
                class_counts[cid] += 1
                if front_rider_id is not None and cid == front_rider_id:
                    rider_boxes_in_img += 1

            if rider_boxes_in_img >= 2:
                multi_rider_imgs += 1

        return class_counts, empty_negatives, multi_rider_imgs

    tr_counts, tr_neg, tr_multi = copy_split(train_items, "train")
    va_counts, va_neg, va_multi = copy_split(val_items, "val")

    # Write Kaggle-ready data.yaml with relative root path
    yaml_path = os.path.join(OUTPUT_DATASET_DIR, "data.yaml")
    with open(yaml_path, "w", encoding="utf-8") as yf:
        yf.write("path: .\n")
        yf.write("train: train/images\n")
        yf.write("val: val/images\n\n")
        yf.write(f"nc: {len(class_names)}\n")
        names_formatted = ", ".join(f"'{name}'" for name in class_names)
        yf.write(f"names: [{names_formatted}]\n")

    zip_output = None
    if CREATE_ZIP_ARCHIVE:
        zip_base = OUTPUT_DATASET_DIR
        zip_output = shutil.make_archive(zip_base, "zip", OUTPUT_DATASET_DIR)

    print("\n" + "=" * 62)
    print("YOLOv8 RICKSHAW DATASET BUILD COMPLETE")
    print("=" * 62)
    print(f"Class mapping (from classes.txt) : {dict(enumerate(class_names))}")
    print(f"Total label files found          : {len(label_files)}")
    print(f"Matched labeled pairs            : {len(matched_pairs)} (unlabeled raw images ignored)")
    if missing_images:
        print(f"Warning - unmatched labels       : {len(missing_images)} -> {missing_images[:5]}")
    print(f"Unique vehicle tracks            : {len(track_keys)} ({len(track_keys) - len(val_tracks)} train / {len(val_tracks)} val)")
    print("-" * 62)
    print(f"TRAIN split ({len(train_items)} images) | empty negatives: {tr_neg} | 2+ front_rider imgs: {tr_multi}")
    for cid, cname in enumerate(class_names):
        print(f"   - {cname} (id {cid}): {tr_counts[cid]} boxes")
    print(f"VAL split   ({len(val_items)} images) | empty negatives: {va_neg} | 2+ front_rider imgs: {va_multi}")
    for cid, cname in enumerate(class_names):
        print(f"   - {cname} (id {cid}): {va_counts[cid]} boxes")
    print("-" * 62)
    print(f"Dataset folder                   : {OUTPUT_DATASET_DIR}")
    print(f"data.yaml path                   : {yaml_path}")
    if zip_output:
        print(f"Kaggle upload zip                : {zip_output}")


if __name__ == "__main__":
    main()