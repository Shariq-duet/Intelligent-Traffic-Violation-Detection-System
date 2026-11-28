import os
import re
import csv
import cv2
import pandas as pd
from collections import Counter

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.normpath(os.path.join(SCRIPT_DIR, "../output"))
CARS_DIR = os.path.join(OUTPUT_DIR, "cropped_photos", "Cars")
MASTER_CSV = os.path.join(OUTPUT_DIR, "master_violation_log.csv")
REPORT_TXT = os.path.join(OUTPUT_DIR, "car_diag_report.txt")

SEATBELT_CANDIDATES = [
    os.path.join(OUTPUT_DIR, "seatbelt_results.csv"),
    os.path.join(OUTPUT_DIR, "seatbelt_violations.csv"),
]
SEATBELT_CSV = next((p for p in SEATBELT_CANDIDATES if os.path.exists(p)), SEATBELT_CANDIDATES[0])


def norm_id(val):
    m = re.search(r"(\d+)(?:_[a-z]+)?$", str(val).strip().lower())
    return str(int(m.group(1))) if m else str(val).strip()


def detect_columns(df):
    cols = list(df.columns)
    lower_map = {c.lower().strip(): c for c in cols}

    id_col = next((lower_map[k] for k in ("track_id", "vehicle_id", "folder", "car_id", "id") if k in lower_map), None)
    if id_col is None:
        for c in cols:
            if any(str(s).startswith("id_") for s in df[c].dropna().head(10)):
                id_col = c
                break

    cls_col = next((
        lower_map[k] for k in (
            "predicted_class", "seatbelt_status", "class_name", "class",
            "status", "prediction", "label", "violation", "result"
        ) if k in lower_map
    ), None)
    if cls_col is None:
        for c in cols:
            if c == id_col:
                continue
            sample = " ".join(df[c].dropna().astype(str).head(25).tolist()).lower()
            if any(k in sample for k in ("seatbelt", "buckled", "without", "with_")):
                cls_col = c
                break

    return id_col, cls_col


def safe_float(val, default=0.0):
    try:
        return float(val)
    except (ValueError, TypeError):
        return default


def main():
    if not os.path.exists(SEATBELT_CSV):
        print(f"Could not find seatbelt CSV at {SEATBELT_CSV}")
        return

    df_sb = pd.read_csv(SEATBELT_CSV)
    id_col, cls_col = detect_columns(df_sb)
    if not id_col or not cls_col:
        print(f"ERROR: Could not detect columns from {list(df_sb.columns)}")
        return

    exact_ocr = {}
    norm_ocr_collisions = {}
    if os.path.exists(MASTER_CSV):
        with open(MASTER_CSV, mode="r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if str(row.get("Category", "")).strip() != "Cars":
                    continue
                vid_raw = str(row.get("Vehicle_ID", "")).strip()
                nid = norm_id(vid_raw)
                info = {
                    "vid_raw": vid_raw,
                    "plate": str(row.get("Plate_Number", "")).strip(),
                    "conf": str(row.get("Plate_Confidence", "")).strip(),
                }
                exact_ocr[vid_raw] = info
                norm_ocr_collisions.setdefault(nid, []).append(info)

    collisions = {k: v for k, v in norm_ocr_collisions.items() if len(v) > 1}
    reason_counts = Counter()
    detail_lines = []

    for tid, group in df_sb.groupby(id_col):
        tid_str = str(tid).strip()
        preds = [str(x).lower().strip() for x in group[cls_col].tolist()]
        no_sb_count = sum(1 for p in preds if "no" in p or "unbuckled" in p or "without" in p)
        yes_sb_count = sum(1 for p in preds if p in ("seatbelt", "withseatbelt", "with_seatbelt", "buckled", "yes"))
        if no_sb_count == 0:
            continue

        crop_path = os.path.join(CARS_DIR, tid_str, "BEST_PLATE_CROP.jpg")
        has_crop = os.path.exists(crop_path)
        dim_str = "No Crop"
        if has_crop:
            im = cv2.imread(crop_path)
            if im is not None:
                h, w = im.shape[:2]
                dim_str = f"{w}x{h} (ar={w/float(max(1,h)):.2f})"

        nid = norm_id(tid_str)
        exact_info = exact_ocr.get(tid_str)
        collided_list = norm_ocr_collisions.get(nid, [])
        last_collided = collided_list[-1] if collided_list else None

        plate = exact_info["plate"] if exact_info else "NOT_IN_CSV"
        conf = exact_info["conf"] if exact_info else "0.00"
        overwritten_by = None
        if exact_info and last_collided and last_collided["vid_raw"] != tid_str:
            if last_collided["plate"] != exact_info["plate"]:
                overwritten_by = f"{last_collided['vid_raw']} ({last_collided['plate']})"

        if not has_crop:
            bucket = "DROPPED IN LPD (No plate crop)"
        elif plate in ("Unknown", "", "NOT_IN_CSV"):
            bucket = "DROPPED IN OCR (Unknown/Regex)"
        elif safe_float(conf) < 0.42:
            bucket = "DROPPED IN VISUALIZER (Conf < 0.42)"
        elif overwritten_by:
            bucket = "COLLISION OVERWRITE IN VISUALIZER"
        elif yes_sb_count > 0:
            bucket = "DROPPED IN VISUALIZER (Mixed Yes/No seatbelt)"
        else:
            bucket = "ACTIVE CHALLAN"

        reason_counts[bucket] += 1
        extra = f" -> overwritten by {overwritten_by}" if overwritten_by else ""
        detail_lines.append(
            f"  {tid_str:<34} | No={no_sb_count} Yes={yes_sb_count} | {dim_str:<18} | {plate:<9} ({conf}) | {bucket}{extra}"
        )

    summary_lines = [
        f"Cross-video normalized Car ID collisions detected: {len(collisions)} IDs",
        f"Total Car tracks with >=1 unbuckled frame: {sum(reason_counts.values())}",
        "Breakdown by outcome:",
    ]
    for k, v in reason_counts.most_common():
        summary_lines.append(f"  - {k}: {v}")

    with open(REPORT_TXT, mode="w", encoding="utf-8") as out:
        out.write("\n".join(summary_lines) + "\n\nDETAILED UNBUCKLED CAR TRACKS:\n" + "\n".join(detail_lines) + "\n")

    print("\n".join(summary_lines))
    print("\nUNBUCKLED CAR TRACKS:")
    print("\n".join(detail_lines))
    print(f"\nFull report also saved to: {REPORT_TXT}")


if __name__ == "__main__":
    main()