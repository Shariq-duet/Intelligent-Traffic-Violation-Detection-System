import os
import sys
import gc
import cv2
import csv
import re
import logging
import numpy as np
from collections import Counter
from paddleocr import PaddleOCR

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# ==========================================
# CONFIGURATION
# ==========================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.normpath(os.path.join(SCRIPT_DIR, "../output/cropped_photos"))
OUTPUT_CSV = os.path.normpath(os.path.join(SCRIPT_DIR, "../output/master_violation_log.csv"))
os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)

SAVE_DEBUG_IMAGES = False
DEBUG_OUTPUT_DIR = os.path.normpath(os.path.join(SCRIPT_DIR, "../output/debug_plates_check"))
MIN_OCR_CONF = 0.42
MAX_CROPS_PER_VEHICLE = 5
EARLY_EXIT_CONF = 0.65

logging.getLogger("ppocr").setLevel(logging.ERROR)

HEADER_NOISE_WORDS = {
    "SINDH", "PUNJAB", "ISLAMABAD", "ICT", "KPK", "BALOCHISTAN",
    "PAKISTAN", "GOVT", "GOVERNMENT", "APPLIED", "FOR", "AFR", "ETD"
}

CSV_HEADERS = [
    "Vehicle_ID", "Category", "Plate_Number", "Plate_Confidence",
    "Helmet_Status", "Seatbelt_Status", "Phone_Status", "Plate_Image_Path"
]


def is_valid_pakistani_plate(plate_text):
    if not plate_text:
        return False
    return bool(re.match(r"^[A-Z]{2,4}\d{1,4}$", plate_text))


def apply_pakistan_correction(raw_text):
    if not isinstance(raw_text, str) or not raw_text:
        return ""

    raw_tokens = re.findall(r"[A-Z0-9-]+", raw_text.upper())
    cleaned_tokens = []
    for tok in raw_tokens:
        stripped = tok.strip("-")
        if not stripped or stripped in HEADER_NOISE_WORDS:
            continue
        cleaned_tokens.append(stripped)

    text = "".join(cleaned_tokens)
    text = re.sub(r"[^A-Z0-9-]", "", text)
    if not text:
        return ""

    for prefix in ("SINDH", "PUNJAB", "GOVT"):
        if text.startswith(prefix) and len(text) > len(prefix) + 3:
            text = text[len(prefix):]

    if "-" in text:
        parts = [p for p in text.split("-") if p]
        if len(parts) >= 2:
            alpha_part = parts[0]
            num_part = "".join(parts[1:])
        else:
            alpha_part, num_part = parts[0], ""
    else:
        if len(text) >= 4 and text[0] in ("8", "3", "0", "1", "5") and text[1].isalpha():
            lead_map = {"8": "B", "3": "B", "0": "O", "1": "I", "5": "S"}
            text = lead_map[text[0]] + text[1:]

        match = re.search(r"\d", text)
        if match:
            idx = match.start()
            alpha_part = text[:idx]
            num_part = text[idx:]
        else:
            alpha_part, num_part = text, ""

    dict_to_letters = {
        "0": "O", "1": "I", "2": "Z", "3": "B",
        "4": "A", "5": "S", "6": "G", "7": "T", "8": "B"
    }
    dict_to_numbers = {
        "O": "0", "Q": "0", "D": "0",
        "I": "1", "L": "1",
        "Z": "2",
        "S": "5",
        "G": "6",
        "T": "7",
        "B": "8"
    }

    new_alpha = "".join(dict_to_letters.get(c, c) for c in alpha_part if c.isalnum())
    new_num = "".join(dict_to_numbers.get(c, c) for c in num_part if c.isalnum())

    if len(new_alpha) == 5 and new_alpha[0] in ("O", "I", "B", "D", "Q", "G", "S", "Z"):
        new_alpha = new_alpha[1:]

    final_text = (new_alpha + new_num).replace("-", "")
    return final_text if is_valid_pakistani_plate(final_text) else ""


def build_ocr_variants(img):
    """Upscales within bounded RAM limits and quantizes dimensions to 32-px buckets."""
    if img is None or img.size == 0:
        return []
    orig_h, orig_w = img.shape[:2]
    scale = 3.0
    if orig_w * scale > 384:
        scale = 384.0 / float(orig_w)
    if orig_h * scale > 256:
        scale = min(scale, 256.0 / float(orig_h))
    scale = max(1.0, scale)

    w = max(96, int(round(orig_w * scale)))
    h = max(48, int(round(orig_h * scale)))
    up = cv2.resize(img, (w, h), interpolation=cv2.INTER_LANCZOS4)

    pad_w = (32 - (w % 32)) % 32
    pad_h = (32 - (h % 32)) % 32
    if pad_w > 0 or pad_h > 0:
        med = [int(x) for x in np.median(up, axis=(0, 1))]
        up = cv2.copyMakeBorder(up, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=med)

    lab = cv2.cvtColor(up, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(4, 4))
    l_eq = clahe.apply(l_ch)
    eq_bgr = cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
    return [up, eq_bgr]


def pad_for_dbnet(img_bgr, pad=32):
    med_color = [int(x) for x in np.median(img_bgr, axis=(0, 1))]
    return cv2.copyMakeBorder(img_bgr, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=med_color)


def init_paddle_ocr():
    for kwargs in (
        {"lang": "en", "det": True, "use_angle_cls": False, "det_db_box_thresh": 0.45, "show_log": False},
        {"lang": "en", "det": True, "use_angle_cls": False, "show_log": False},
        {"lang": "en", "use_doc_orientation_classify": False, "use_doc_unwarping": False, "use_textline_orientation": False},
        {"lang": "en"},
    ):
        try:
            return PaddleOCR(**kwargs)
        except Exception:
            continue
    return PaddleOCR()


def run_rec_only(ocr, strip_bgr):
    try:
        res = ocr.ocr(strip_bgr, det=False, cls=False)
    except TypeError:
        try:
            res = ocr.ocr(strip_bgr, det=False)
        except Exception:
            return "", 0.0
    except Exception:
        return "", 0.0

    if not res:
        return "", 0.0
    stack = [res]
    texts, scores = [], []
    while stack:
        cur = stack.pop(0)
        if isinstance(cur, list):
            stack.extend(cur)
        elif isinstance(cur, tuple) and len(cur) == 2 and isinstance(cur[0], str):
            texts.append(cur[0])
            scores.append(float(cur[1]))
    if not texts:
        return "", 0.0
    return "".join(texts), float(np.mean(scores))


def extract_sorted_lines(ocr, img, is_car=False):
    padded = pad_for_dbnet(img, pad=32)
    try:
        result = ocr.ocr(padded, cls=False)
    except TypeError:
        try:
            result = ocr.ocr(padded)
        except Exception:
            result = ocr.predict(padded)

    items = []
    if result:
        first = result[0] if isinstance(result, list) and len(result) > 0 else result
        if isinstance(first, dict) or hasattr(first, "keys"):
            texts = first.get("rec_texts", []) if isinstance(first, dict) else getattr(first, "rec_texts", [])
            scores = first.get("rec_scores", []) if isinstance(first, dict) else getattr(first, "rec_scores", [])
            polys = first.get("rec_polys", first.get("dt_polys", [])) if isinstance(first, dict) else getattr(first, "rec_polys", [])
            for idx, txt in enumerate(texts):
                sc = float(scores[idx]) if idx < len(scores) else 0.0
                if idx < len(polys) and len(polys[idx]) >= 4:
                    pts = np.array(polys[idx], dtype=np.float32)
                    cx = float(np.mean(pts[:, 0]))
                    cy = float(np.mean(pts[:, 1]))
                    bh = float(np.max(pts[:, 1]) - np.min(pts[:, 1]))
                else:
                    cx, cy, bh = float(idx * 50), 0.0, 20.0
                items.append((cx, cy, max(1.0, bh), str(txt), sc))
        else:
            lines = first if (isinstance(first, list) and len(first) > 0 and isinstance(first[0], list)) else result
            for entry in lines:
                if not isinstance(entry, (list, tuple)) or len(entry) < 2:
                    continue
                box_pts, rec = entry[0], entry[1]
                if not isinstance(rec, (list, tuple)) or len(rec) < 2:
                    continue
                txt, sc = str(rec[0]), float(rec[1])
                pts = np.array(box_pts, dtype=np.float32)
                cx = float(np.mean(pts[:, 0]))
                cy = float(np.mean(pts[:, 1]))
                bh = float(np.max(pts[:, 1]) - np.min(pts[:, 1]))
                items.append((cx, cy, max(1.0, bh), txt, sc))

    if items:
        median_h = float(np.median([it[2] for it in items]))
        row_tol = max(12.0, median_h * 0.55)
        items.sort(key=lambda x: x[1])

        rows = []
        for it in items:
            placed = False
            for row in rows:
                row_cy = float(np.mean([r[1] for r in row]))
                if abs(it[1] - row_cy) <= row_tol:
                    row.append(it)
                    placed = True
                    break
            if not placed:
                rows.append([it])

        rows.sort(key=lambda r: float(np.mean([x[1] for x in r])))
        ordered_texts, valid_scores = [], []
        for row in rows:
            row.sort(key=lambda x: x[0])
            for _, _, _, txt, sc in row:
                tok_clean = re.sub(r"[^A-Z0-9]", "", txt.upper())
                if tok_clean in HEADER_NOISE_WORDS:
                    continue
                ordered_texts.append(txt)
                valid_scores.append(sc)

        if ordered_texts:
            combined = " ".join(ordered_texts)
            mean_sc = float(np.mean(valid_scores))
            if apply_pakistan_correction(combined):
                return combined, mean_sc

    h, w = img.shape[:2]
    aspect = w / float(max(1, h))
    two_line_cutoff = 1.65 if is_car else 2.3
    if aspect < two_line_cutoff:
        top_strip = img[0:int(h * 0.55), :]
        bot_strip = img[int(h * 0.44):h, :]
        t_txt, t_sc = run_rec_only(ocr, top_strip)
        b_txt, b_sc = run_rec_only(ocr, bot_strip)
        if t_txt and b_txt:
            return f"{t_txt} {b_txt}", 0.5 * (t_sc + b_sc)
    else:
        main_band = img[int(h * 0.18):h, :]
        m_txt, m_sc = run_rec_only(ocr, main_band)
        if m_txt:
            return m_txt, m_sc

    return "", 0.0


def load_completed_tracks(csv_path):
    completed = set()
    prior_valid = 0
    if not os.path.exists(csv_path):
        return completed, prior_valid
    try:
        with open(csv_path, mode="r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames or "Vehicle_ID" not in reader.fieldnames or "Category" not in reader.fieldnames:
                return set(), 0
            for row in reader:
                cat = str(row.get("Category", "")).strip()
                vid = str(row.get("Vehicle_ID", "")).strip()
                if cat and vid:
                    completed.add((cat, vid))
                    if str(row.get("Plate_Number", "")).strip().lower() not in ("", "unknown"):
                        prior_valid += 1
    except Exception:
        return set(), 0
    return completed, prior_valid


def save_verification_image(img, text, v_id):
    if not SAVE_DEBUG_IMAGES or img is None:
        return
    os.makedirs(DEBUG_OUTPUT_DIR, exist_ok=True)
    safe_text = re.sub(r"[^\w\-]", "", text) or "Unknown"
    cv2.imwrite(os.path.join(DEBUG_OUTPUT_DIR, f"{safe_text}_{v_id}.jpg"), img)


def main():
    fresh_run = "--fresh" in sys.argv
    cars_only = "--cars-only" in sys.argv
    preserved_rows = []

    if cars_only and os.path.exists(OUTPUT_CSV):
        with open(OUTPUT_CSV, mode="r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                cat = str(row.get("Category", "")).strip()
                pl = str(row.get("Plate_Number", "")).strip()
                try:
                    cf = float(row.get("Plate_Confidence", 0.0) or 0.0)
                except ValueError:
                    cf = 0.0
                if cat != "Cars" or (pl.lower() not in ("", "unknown", "none", "nan") and cf >= MIN_OCR_CONF):
                    preserved_rows.append([row.get(h, "") for h in CSV_HEADERS])
        completed_tracks = {(r[1], r[0]) for r in preserved_rows}
        prior_valid = sum(1 for r in preserved_rows if r[2].lower() not in ("", "unknown", "none", "nan"))
        file_mode = "w"
    else:
        completed_tracks, prior_valid = (set(), 0) if fresh_run else load_completed_tracks(OUTPUT_CSV)
        file_mode = "a" if completed_tracks else "w"

    print("Starting Memory-Safe Hybrid Plate Reading (PaddleOCR)...")
    print(f"Reading from: {BASE_DIR}")
    print(f"Saving to   : {OUTPUT_CSV}")
    if cars_only:
        print(f"Cars-Only   : Preserving {len(preserved_rows)} existing rows ({prior_valid} valid plates), re-reading unread Cars only.")
    elif completed_tracks:
        print(f"Resuming    : Skipping {len(completed_tracks)} already-processed tracks ({prior_valid} valid plates preserved).")

    ocr = init_paddle_ocr()

    with open(OUTPUT_CSV, mode=file_mode, newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if file_mode == "w":
            writer.writerow(CSV_HEADERS)
            if preserved_rows:
                writer.writerows(preserved_rows)
            f.flush()

        newly_read = 0
        processed_since_gc = 0

        for category in sorted(os.listdir(BASE_DIR)):
            if cars_only and category != "Cars":
                continue
            cat_path = os.path.join(BASE_DIR, category)
            if not os.path.isdir(cat_path):
                continue

            print(f"\n--- Category: {category} ---")

            for vehicle_id in sorted(os.listdir(cat_path)):
                vehicle_path = os.path.join(cat_path, vehicle_id)
                if not os.path.isdir(vehicle_path):
                    continue

                if (category, vehicle_id) in completed_tracks:
                    continue

                cand_files = []
                primary_crop = os.path.join(vehicle_path, "BEST_PLATE_CROP.jpg")
                if os.path.exists(primary_crop):
                    cand_files.append(primary_crop)
                for fn in sorted(os.listdir(vehicle_path)):
                    if fn.startswith("PLATE_CAND_") and fn.lower().endswith((".jpg", ".png", ".jpeg")):
                        cand_files.append(os.path.join(vehicle_path, fn))
                cand_files = cand_files[:MAX_CROPS_PER_VEHICLE]

                plate_text = "Unknown"
                plate_conf = "0.00"
                chosen_crop_path = primary_crop if os.path.exists(primary_crop) else ""

                if cand_files:
                    vote_weights = Counter()
                    vote_counts = Counter()
                    best_conf_by_plate = {}
                    best_path_by_plate = {}
                    best_vis_by_plate = {}

                    for cpath in cand_files:
                        img = cv2.imread(cpath)
                        if img is None:
                            continue
                        variants = build_ocr_variants(img)
                        for v_idx, variant in enumerate(variants):
                            try:
                                raw_text, sc = extract_sorted_lines(ocr, variant, is_car=(category == "Cars"))
                                final_text = apply_pakistan_correction(raw_text)
                                if final_text and sc >= MIN_OCR_CONF:
                                    vote_weights[final_text] += sc
                                    vote_counts[final_text] += 1
                                    if sc > best_conf_by_plate.get(final_text, -1.0):
                                        best_conf_by_plate[final_text] = sc
                                        best_path_by_plate[final_text] = cpath
                                        best_vis_by_plate[final_text] = variant
                                    if v_idx == 0 and sc >= EARLY_EXIT_CONF:
                                        break
                            except Exception:
                                continue

                        if vote_counts:
                            top_plate, top_cnt = vote_counts.most_common(1)[0]
                            if top_cnt >= 2 and best_conf_by_plate.get(top_plate, 0.0) >= EARLY_EXIT_CONF:
                                break

                    if vote_weights:
                        winner_plate = vote_weights.most_common(1)[0][0]
                        winner_conf = best_conf_by_plate[winner_plate]
                        chosen_crop_path = best_path_by_plate[winner_plate]
                        plate_text = winner_plate
                        plate_conf = f"{winner_conf:.2f}"
                        newly_read += 1
                        print(f"  [OK] {vehicle_id}: {plate_text} (Conf: {plate_conf})")
                        save_verification_image(best_vis_by_plate[winner_plate], plate_text, vehicle_id)
                    else:
                        print(f"  [--] {vehicle_id}: Unreadable or below {MIN_OCR_CONF:.2f} confidence threshold")
                else:
                    print(f"  [..] {vehicle_id}: No plate crop.")

                writer.writerow([
                    vehicle_id, category, plate_text, plate_conf,
                    "Pending", "Pending", "Pending", chosen_crop_path
                ])
                f.flush()

                processed_since_gc += 1
                if processed_since_gc >= 25:
                    gc.collect()
                    processed_since_gc = 0

    total_valid = prior_valid + newly_read
    print("\n" + "=" * 54)
    print(f"MASTER CSV UPDATED: {OUTPUT_CSV}")
    print(f"Total Valid Plates Read: {total_valid} ({prior_valid} preserved + {newly_read} new)")
    print("=" * 54)


if __name__ == "__main__":
    main()