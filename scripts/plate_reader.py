import os
import sys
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
MIN_OCR_CONF = 0.55                  # Reject low-confidence OCR hallucinations

logging.getLogger("ppocr").setLevel(logging.ERROR)

HEADER_NOISE_WORDS = {
    "SINDH", "PUNJAB", "ISLAMABAD", "ICT", "KPK", "BALOCHISTAN",
    "PAKISTAN", "GOVT", "GOVERNMENT", "APPLIED", "FOR", "AFR", "ETD"
}


# ==========================================
# PAKISTANI / SINDH REGISTRATION LOGIC
# ==========================================
def is_valid_pakistani_plate(plate_text):
    """
    Validates Pakistani & Sindh series formats:
      - Legacy / standard 4-wheelers: AAA-123, AA-1234 (e.g. APS121, JZ7855, BQP291)
      - Sindh 2026 CNIC series 4-wheelers: AAAA-123 (e.g. AAKT921)
      - Motorcycles & 3-wheelers: AAA-1234, AA-1234, AAA-123
    """
    if not plate_text:
        return False
    return bool(re.match(r"^[A-Z]{2,4}\d{1,4}$", plate_text))


def apply_pakistan_correction(raw_text):
    if not isinstance(raw_text, str) or not raw_text:
        return ""

    # Tokenize and drop provincial / non-registration header words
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

    # Remove accidental leading SINDH/ICT concatenation if glued to plate letters
    for prefix in ("SINDH", "PUNJAB", "GOVT"):
        if text.startswith(prefix) and len(text) > len(prefix) + 3:
            text = text[len(prefix):]

    # Split Alpha / Numeric blocks
    if "-" in text:
        parts = [p for p in text.split("-") if p]
        if len(parts) >= 2:
            alpha_part = parts[0]
            num_part = "".join(parts[1:])
        else:
            alpha_part, num_part = parts[0], ""
    else:
        # Handle leading digit-to-letter confusion (e.g. 8QP291 -> BQP291, 3VF591 -> BVF591)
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

    final_text = (new_alpha + new_num).replace("-", "")
    return final_text if is_valid_pakistani_plate(final_text) else ""


# ==========================================
# IMAGE PREPROCESSING
# ==========================================
def build_ocr_variants(img):
    """
    Produces two clean high-resolution views for PaddleOCR:
      1. 2.5x Lanczos upscaled BGR (preserves natural contrast)
      2. 2.5x CLAHE luminance-equalized BGR (recovers shaded/dirty plates)
    """
    if img is None or img.size == 0:
        return []
    scale = 2.5
    w = max(64, int(img.shape[1] * scale))
    h = max(32, int(img.shape[0] * scale))
    up = cv2.resize(img, (w, h), interpolation=cv2.INTER_LANCZOS4)

    lab = cv2.cvtColor(up, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(4, 4))
    l_eq = clahe.apply(l_ch)
    eq_bgr = cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
    return [up, eq_bgr]


# ==========================================
# VERSION-SAFE PADDLEOCR INITIALIZATION & TWO-LINE PARSER
# ==========================================
def init_paddle_ocr():
    """
    Initializes PaddleOCR with text detection enabled (det=True) across both
    PaddleOCR 2.x and 3.x APIs so 2-line Pakistani plates are not squashed.
    """
    for kwargs in (
        {"lang": "en", "det": True, "use_angle_cls": False, "show_log": False},
        {"lang": "en", "use_doc_orientation_classify": False, "use_doc_unwarping": False, "use_textline_orientation": False},
        {"lang": "en"},
    ):
        try:
            return PaddleOCR(**kwargs)
        except Exception:
            continue
    return PaddleOCR()


def extract_sorted_lines(ocr, img):
    """
    Runs text detection + recognition and sorts boxes top-to-bottom (row clustering),
    then left-to-right so two-line plates read [TOP LETTERS] + [BOTTOM DIGITS].
    """
    try:
        result = ocr.ocr(img, cls=False)
    except TypeError:
        try:
            result = ocr.ocr(img)
        except Exception:
            result = ocr.predict(img)

    items = []  # (cx, cy, box_h, text, score)
    if not result:
        return "", 0.0

    # Handle PaddleOCR 3.x dict / OCRResult format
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
        # Handle PaddleOCR 2.x nested [[[box_pts, (text, score)], ...]]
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

    if not items:
        return "", 0.0

    # Cluster into top/bottom rows based on vertical center proximity
    median_h = float(np.median([it[2] for it in items]))
    row_tol = max(10.0, median_h * 0.55)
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
    ordered_texts = []
    valid_scores = []
    for row in rows:
        row.sort(key=lambda x: x[0])
        for _, _, _, txt, sc in row:
            tok_clean = re.sub(r"[^A-Z0-9]", "", txt.upper())
            if tok_clean in HEADER_NOISE_WORDS:
                continue
            ordered_texts.append(txt)
            valid_scores.append(sc)

    if not ordered_texts:
        return "", 0.0

    mean_score = float(np.mean(valid_scores)) if valid_scores else 0.0
    return " ".join(ordered_texts), mean_score


def save_verification_image(img, text, v_id):
    if not SAVE_DEBUG_IMAGES or img is None:
        return
    os.makedirs(DEBUG_OUTPUT_DIR, exist_ok=True)
    safe_text = re.sub(r"[^\w\-]", "", text) or "Unknown"
    cv2.imwrite(os.path.join(DEBUG_OUTPUT_DIR, f"{safe_text}_{v_id}.jpg"), img)


def main():
    print("Starting Multi-Crop Two-Line Plate Reading (PaddleOCR det=True)...")
    print(f"Reading from: {BASE_DIR}")
    print(f"Saving to   : {OUTPUT_CSV}")

    ocr = init_paddle_ocr()

    headers = [
        "Vehicle_ID", "Category", "Plate_Number", "Plate_Confidence",
        "Helmet_Status", "Seatbelt_Status", "Phone_Status", "Plate_Image_Path"
    ]

    with open(OUTPUT_CSV, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        total_read = 0

        for category in sorted(os.listdir(BASE_DIR)):
            cat_path = os.path.join(BASE_DIR, category)
            if not os.path.isdir(cat_path):
                continue

            print(f"\n--- Category: {category} ---")

            for vehicle_id in sorted(os.listdir(cat_path)):
                vehicle_path = os.path.join(cat_path, vehicle_id)
                if not os.path.isdir(vehicle_path):
                    continue

                # Gather BEST_PLATE_CROP.jpg + PLATE_CAND_2/3.jpg
                cand_files = []
                primary_crop = os.path.join(vehicle_path, "BEST_PLATE_CROP.jpg")
                if os.path.exists(primary_crop):
                    cand_files.append(primary_crop)
                for fn in sorted(os.listdir(vehicle_path)):
                    if fn.startswith("PLATE_CAND_") and fn.lower().endswith((".jpg", ".png", ".jpeg")):
                        cand_files.append(os.path.join(vehicle_path, fn))

                plate_text = "Unknown"
                plate_conf = "0.00"
                chosen_crop_path = primary_crop if os.path.exists(primary_crop) else ""

                if cand_files:
                    vote_weights = Counter()
                    best_conf_by_plate = {}
                    best_path_by_plate = {}
                    best_vis_by_plate = {}

                    for cpath in cand_files:
                        img = cv2.imread(cpath)
                        if img is None:
                            continue
                        for variant in build_ocr_variants(img):
                            try:
                                raw_text, sc = extract_sorted_lines(ocr, variant)
                                final_text = apply_pakistan_correction(raw_text)
                                if final_text and sc >= MIN_OCR_CONF:
                                    vote_weights[final_text] += sc
                                    if sc > best_conf_by_plate.get(final_text, -1.0):
                                        best_conf_by_plate[final_text] = sc
                                        best_path_by_plate[final_text] = cpath
                                        best_vis_by_plate[final_text] = variant
                            except Exception:
                                continue

                    if vote_weights:
                        winner_plate = vote_weights.most_common(1)[0][0]
                        winner_conf = best_conf_by_plate[winner_plate]
                        chosen_crop_path = best_path_by_plate[winner_plate]
                        plate_text = winner_plate
                        plate_conf = f"{winner_conf:.2f}"
                        total_read += 1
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

    print("\n" + "=" * 54)
    print(f"MASTER CSV CREATED: {OUTPUT_CSV}")
    print(f"Total Valid Plates Read: {total_read}")
    print("=" * 54)


if __name__ == "__main__":
    main()