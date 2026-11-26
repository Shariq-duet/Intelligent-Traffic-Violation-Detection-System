import os
import sys
import json
import shutil
from urllib.parse import quote

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.normpath(os.path.join(TOOLS_DIR, ".."))
DATASET_BASE = os.path.normpath(os.path.join(PROJECT_ROOT, ".."))

RICKSHAW_CROPS_DIR = os.path.join(PROJECT_ROOT, "output", "cropped_photos", "Rickshaws")
EXPORT_ROOT = os.path.join(DATASET_BASE, "rickshaw_dataset")
EXPORT_IMAGES_DIR = os.path.join(EXPORT_ROOT, "images")
TASKS_JSON_PATH = os.path.join(EXPORT_ROOT, "label_studio_tasks.json")
CLASSES_TXT_PATH = os.path.join(EXPORT_ROOT, "classes.txt")

# Sample up to 4 evenly spaced frames per rickshaw track so you label diverse vehicles/angles
# rather than 15 nearly identical consecutive frames of the same rickshaw
MAX_SAMPLES_PER_TRACK = 4

CLASSES = [
    "rickshaw_windshield",
    "front_rider",
    "rear_rider",
]


def sample_evenly(items, max_count):
    if len(items) <= max_count:
        return items
    if max_count == 1:
        return [items[len(items) // 2]]
    step = (len(items) - 1) / float(max_count - 1)
    indices = sorted({int(round(i * step)) for i in range(max_count)})
    return [items[idx] for idx in indices]


def main():
    if not os.path.isdir(RICKSHAW_CROPS_DIR):
        print(f"Error: Rickshaw crops directory not found at {RICKSHAW_CROPS_DIR}")
        sys.exit(1)

    os.makedirs(EXPORT_IMAGES_DIR, exist_ok=True)

    with open(CLASSES_TXT_PATH, "w", encoding="utf-8") as f:
        for cls_name in CLASSES:
            f.write(cls_name + "\n")

    id_folders = sorted([
        d for d in os.listdir(RICKSHAW_CROPS_DIR)
        if os.path.isdir(os.path.join(RICKSHAW_CROPS_DIR, d)) and d.startswith("id_")
    ])

    tasks = []
    copied_count = 0

    for id_folder in id_folders:
        folder_path = os.path.join(RICKSHAW_CROPS_DIR, id_folder)
        img_files = sorted([
            f for f in os.listdir(folder_path)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
            and "plate" not in f.lower()
            and "windshield" not in f.lower()
        ])

        chosen = sample_evenly(img_files, MAX_SAMPLES_PER_TRACK)
        for fname in chosen:
            src_path = os.path.join(folder_path, fname)
            flat_name = f"{id_folder}__{fname}"
            dst_path = os.path.join(EXPORT_IMAGES_DIR, flat_name)
            shutil.copy2(src_path, dst_path)
            copied_count += 1

            # Matches LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT = C:\Users\PMLS\Downloads\dataset
            rel_win_path = f"rickshaw_dataset\\images\\{flat_name}"
            encoded_rel = quote(rel_win_path, safe="")
            tasks.append({
                "data": {
                    "image": f"/data/local-files/?d={encoded_rel}",
                    "vehicle_id": id_folder,
                    "source_filename": fname,
                }
            })

    with open(TASKS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(tasks, f, indent=2)

    print("=" * 60)
    print("RICKSHAW LABEL STUDIO DATASET STAGED")
    print("=" * 60)
    print(f"Unique rickshaw tracks scanned : {len(id_folders)}")
    print(f"Diverse crops staged           : {copied_count}")
    print(f"Images directory               : {EXPORT_IMAGES_DIR}")
    print(f"Classes file                   : {CLASSES_TXT_PATH}")
    print(f"Label Studio import JSON       : {TASKS_JSON_PATH}")
    print("\nLabel Studio settings reminder:")
    print(f"  LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true")
    print(f"  LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT={DATASET_BASE}")


if __name__ == "__main__":
    main()