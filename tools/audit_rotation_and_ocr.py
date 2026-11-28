import os
import re
import csv
import struct
import shutil
import random
import cv2
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.normpath(os.path.join(SCRIPT_DIR, ".."))
INPUT_DIR = os.path.join(PROJECT_ROOT, "input")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")
CROPPED_DIR = os.path.join(OUTPUT_DIR, "cropped_photos")
MASTER_CSV = os.path.join(OUTPUT_DIR, "master_violation_log.csv")
GT_CSV = os.path.join(OUTPUT_DIR, "plate_ground_truth.csv")
EXPORT_DIR = os.path.join(OUTPUT_DIR, "paddleocr_dataset")


def inspect_mp4_tkhd_rotation(video_path: str) -> int:
    """Reads MP4 tkhd 3x3 transformation matrix directly to detect 90/180/270 rotation tags."""
    try:
        with open(video_path, "rb") as f:
            data = f.read(4 * 1024 * 1024)  # Header/moov is near start; fallback to tail if needed
        idx = data.find(b"tkhd")
        if idx == -1:
            with open(video_path, "rb") as f:
                f.seek(max(0, os.path.getsize(video_path) - 4 * 1024 * 1024))
                data = f.read()
            idx = data.find(b"tkhd")
        if idx == -1 or idx + 84 > len(data):
            return 0

        version = data[idx + 4]
        matrix_offset = idx + (52 if version == 1 else 40)
        if matrix_offset + 36 > len(data):
            return 0

        # 9 int32 values in 16.16 fixed point: [a, b, u, c, d, v, x, y, w]
        a, b, _, c, d, _, _, _, _ = struct.unpack(">9i", data[matrix_offset:matrix_offset + 36])
        if a == -65536 and d == -65536:
            return 180
        if b == 65536 and c == -65536:
            return 90
        if b == -65536 and c == 65536:
            return 270
    except Exception:
        pass
    return 0


def audit_input_videos() -> dict:
    """Checks all MP4 videos in input/ and returns map of sanitized video_prefix -> rotation_deg."""
    prefix_rotations = {}
    if not os.path.isdir(INPUT_DIR):
        print(f"[WARN] Input directory not found: {INPUT_DIR}")
        return prefix_rotations

    videos = sorted([
        f for f in os.listdir(INPUT_DIR)
        if f.lower().endswith(".mp4")
    ])

    print("=" * 74)
    print("1. SOURCE VIDEO ROTATION METADATA AUDIT (input/*.mp4)")
    print("=" * 74)
    if not videos:
        print("No .mp4 files found in input/.")
        return prefix_rotations

    for vid_name in videos:
        vpath = os.path.join(INPUT_DIR, vid_name)
        stem = os.path.splitext(vid_name)[0]
        prefix = re.sub(r"[^a-zA-Z0-9]+", "_", stem).strip("_")

        cap = cv2.VideoCapture(vpath)
        cv_meta = int(round(cap.get(cv2.CAP_PROP_ORIENTATION_META))) if cap.isOpened() else 0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) if cap.isOpened() else 0
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) if cap.isOpened() else 0
        cap.release()

        atom_meta = inspect_mp4_tkhd_rotation(vpath)
        effective_rot = cv_meta if cv_meta in (90, 180, 270) else atom_meta
        prefix_rotations[prefix.lower()] = effective_rot

        flag_str = f"ROTATE={effective_rot}°  <-- UPSIDE DOWN STREAM" if effective_rot == 180 else f"rotate={effective_rot}°"
        print(f"  {vid_name:<34} | {w}x{h} | prefix={prefix:<28} | {flag_str}")

    return prefix_rotations


def get_track_rotation(vehicle_id: str, prefix_rotations: dict) -> int:
    vid_low = vehicle_id.lower()
    if vid_low.startswith("id_"):
        vid_low = vid_low[3:]
    for prefix_low, rot in sorted(prefix_rotations.items(), key=lambda x: len(x[0]), reverse=True):
        if vid_low.startswith(prefix_low + "_") or vid_low == prefix_low:
            return rot
    return 0


def is_commercial_two_line(category: str, plate_clean: str, crop_path: str) -> bool:
    """Infers whether a labeled plate is a 2-line stacked commercial plate."""
    cat_low = category.lower()
    if "rickshaw" in cat_low:
        return True
    if re.match(r"^[A-Z]\d{7}$", plate_clean):
        return True
    if crop_path and os.path.isfile(crop_path):
        im = cv2.imread(crop_path)
        if im is not None and im.shape[1] > 0:
            aspect = im.shape[0] / float(im.shape[1])
            if aspect >= 0.56:
                return True
    return False


def levenshtein(s1: str, s2: str) -> int:
    if len(s1) < len(s2):
        return levenshtein(s2, s1)
    if len(s2) == 0:
        return len(s1)
    prev = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1):
        curr = [i + 1]
        for j, c2 in enumerate(s2):
            curr.append(min(prev[j + 1] + 1, curr[j] + 1, prev[j] + (c1 != c2)))
        prev = curr
    return prev[-1]


def repair_and_audit_ocr(prefix_rotations: dict) -> None:
    if not os.path.exists(GT_CSV):
        print(f"\n[ERROR] Ground-truth CSV not found at {GT_CSV}")
        return

    # Load master OCR predictions
    preds = {}
    if os.path.exists(MASTER_CSV):
        with open(MASTER_CSV, "r", newline="", encoding="utf-8", errors="replace") as f:
            for row in csv.DictReader(f):
                vid = str(row.get("Vehicle_ID", "")).strip()
                pl = re.sub(r"[^A-Z0-9]", "", str(row.get("Plate_Number", "")).upper())
                if pl in ("UNKNOWN", "NONE", "NAN"):
                    pl = ""
                try:
                    cf = float(row.get("Plate_Confidence", 0.0))
                except ValueError:
                    cf = 0.0
                if vid not in preds or cf > preds[vid]["conf"]:
                    preds[vid] = {"plate": pl, "conf": cf}

    # Read and repair two_line tags in plate_ground_truth.csv
    with open(GT_CSV, "r", newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        if "two_line" not in fieldnames:
            fieldnames.append("two_line")
        rows = list(reader)

    auto_tagged_2line = 0
    readable_items = []
    unreadable_count = 0

    for row in rows:
        vid = str(row.get("vehicle_id", "")).strip()
        cat = str(row.get("category", "")).strip()
        status = str(row.get("status", "")).strip().lower()
        plate_clean = re.sub(r"[^A-Z0-9]", "", str(row.get("plate_text", "")).upper())
        sel_imgs = [s.strip() for s in str(row.get("selected_images", "")).split(";") if s.strip()]

        if status != "readable" or len(plate_clean) < 3:
            unreadable_count += 1
            continue

        folder_path = os.path.join(CROPPED_DIR, cat, vid)
        if not sel_imgs and os.path.isdir(folder_path):
            sel_imgs = sorted([
                fn for fn in os.listdir(folder_path)
                if fn.lower().endswith((".jpg", ".jpeg", ".png")) and "plate" in fn.lower()
            ])
            if not sel_imgs and os.path.isfile(os.path.join(folder_path, "BEST.jpg")):
                sel_imgs = ["BEST.jpg"]

        first_crop = os.path.join(folder_path, sel_imgs[0]) if sel_imgs else ""
        was_2line = str(row.get("two_line", "")).strip().lower() in ("yes", "true", "1")
        now_2line = was_2line or is_commercial_two_line(cat, plate_clean, first_crop)
        if now_2line and not was_2line:
            auto_tagged_2line += 1
        row["two_line"] = "yes" if now_2line else "no"

        rot_deg = get_track_rotation(vid, prefix_rotations)
        readable_items.append({
            "vehicle_id": vid,
            "category": cat,
            "plate": plate_clean,
            "two_line": now_2line,
            "rot_deg": rot_deg,
            "selected_images": sel_imgs,
        })

    # Write back updated two_line column safely
    tmp_gt = GT_CSV + ".tmp"
    with open(tmp_gt, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            for k in fieldnames:
                r.setdefault(k, "")
            writer.writerow({k: r[k] for k in fieldnames})
    os.replace(tmp_gt, GT_CSV)

    # Re-export PaddleOCR dataset with 180-deg rotation fix + 2-line horizontal stitching
    if os.path.exists(EXPORT_DIR):
        shutil.rmtree(EXPORT_DIR)
    train_dir = os.path.join(EXPORT_DIR, "train_images")
    val_dir = os.path.join(EXPORT_DIR, "val_images")
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(val_dir, exist_ok=True)

    rng = random.Random(42)
    shuffled = list(readable_items)
    rng.shuffle(shuffled)
    split_idx = max(1, int(len(shuffled) * 0.85)) if len(shuffled) > 1 else len(shuffled)
    splits = [
        ("train", shuffled[:split_idx], train_dir, "train_images", os.path.join(EXPORT_DIR, "rec_gt_train.txt")),
        ("val", shuffled[split_idx:], val_dir, "val_images", os.path.join(EXPORT_DIR, "rec_gt_val.txt")),
    ]

    rotated_crops = 0
    stitched_crops = 0
    export_counts = {"train": 0, "val": 0}

    for split_name, items, out_dir, rel_pref, txt_path in splits:
        lines = []
        for item in items:
            src_folder = os.path.join(CROPPED_DIR, item["category"], item["vehicle_id"])
            for fn in item["selected_images"]:
                src_p = os.path.join(src_folder, fn)
                if not os.path.isfile(src_p):
                    continue
                im = cv2.imread(src_p)
                if im is None:
                    continue

                if item["rot_deg"] == 180:
                    im = cv2.rotate(im, cv2.ROTATE_180)
                    rotated_crops += 1

                if item["two_line"] and "plate" in fn.lower() and im.shape[0] >= 16 and im.shape[1] >= 16:
                    hh, ww = im.shape[:2]
                    top_h = im[:int(hh * 0.55), :]
                    bot_h = im[int(hh * 0.45):, :]
                    th = max(top_h.shape[0], bot_h.shape[0])
                    top_r = cv2.resize(top_h, (max(1, int(ww * th / top_h.shape[0])), th))
                    bot_r = cv2.resize(bot_h, (max(1, int(ww * th / bot_h.shape[0])), th))
                    im = np.hstack([top_r, bot_r])
                    stitched_crops += 1

                out_name = f"{item['vehicle_id']}__{fn}"
                cv2.imwrite(os.path.join(out_dir, out_name), im)
                lines.append(f"{rel_pref}/{out_name}\t{item['plate']}")
                export_counts[split_name] += 1

        with open(txt_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

    # Print Baseline OCR Accuracy Audit against master_violation_log.csv
    print("\n" + "=" * 74)
    print("2. GROUND-TRUTH & BASELINE OCR ACCURACY REPORT")
    print("=" * 74)
    print(f"Total labeled tracks           : {len(rows)} ({len(readable_items)} readable, {unreadable_count} unreadable)")
    print(f"Auto-tagged 2-line plates      : {auto_tagged_2line} newly tagged (total 2-line: {sum(1 for x in readable_items if x['two_line'])})")
    print(f"Exported PaddleOCR dataset     : {export_counts['train']} train / {export_counts['val']} val crops")
    print(f"  - Rotated 180° upright       : {rotated_crops} crops")
    print(f"  - Sliced & stitched 2-line   : {stitched_crops} crops")

    by_cat = {}
    mismatches = []
    for item in readable_items:
        cat = item["category"]
        gt = item["plate"]
        pr = preds.get(item["vehicle_id"], {"plate": "", "conf": 0.0})["plate"]
        exact = (gt == pr)
        dist = levenshtein(gt, pr)
        char_acc = max(0.0, 1.0 - (dist / float(max(1, len(gt)))))

        st = by_cat.setdefault(cat, {"n": 0, "exact": 0, "missed": 0, "char_sum": 0.0})
        st["n"] += 1
        st["exact"] += int(exact)
        st["missed"] += int(pr == "")
        st["char_sum"] += char_acc
        if not exact:
            mismatches.append((cat, item["vehicle_id"], gt, pr if pr else "<EMPTY/REJECTED>", item["rot_deg"]))

    print("\nAccuracy by Vehicle Category (Current plate_reader.py vs Ground Truth):")
    for cat, st in sorted(by_cat.items()):
        n = st["n"]
        ex_pct = 100.0 * st["exact"] / max(1, n)
        ch_pct = 100.0 * st["char_sum"] / max(1, n)
        print(f"  {cat:<20} | Readable GT: {n:>3} | Exact Match: {st['exact']:>3}/{n:<3} ({ex_pct:>5.1f}%) | Char Acc: {ch_pct:>5.1f}% | Empty/Rejected: {st['missed']}")

    print("\nSample Mismatches (first 25):")
    for cat, vid, gt, pr, rot in mismatches[:25]:
        rot_tag = " [180°]" if rot == 180 else ""
        print(f"  [{cat:<17}] GT={gt:<10} | PRED={pr:<16} | {vid}{rot_tag}")


if __name__ == "__main__":
    rot_map = audit_input_videos()
    repair_and_audit_ocr(rot_map)