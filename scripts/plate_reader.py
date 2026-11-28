import os
import re
import sys
import csv
import json
import math
import time
import argparse
import cv2
import numpy as np
import paddleocr
from paddleocr import PaddleOCR

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.normpath(os.path.join(SCRIPT_DIR, ".."))
CROPPED_DIR = os.path.join(PROJECT_ROOT, "output", "cropped_photos")
MASTER_CSV = os.path.join(PROJECT_ROOT, "output", "master_violation_log.csv")
CACHE_JSON = os.path.join(PROJECT_ROOT, "output", "ocr_crop_cache.json")

MODEL_CANDIDATES = [
    os.path.join(PROJECT_ROOT, "Models", "pak_plate_rec_infer"),
    os.path.join(PROJECT_ROOT, "models", "pak_plate_rec_infer"),
]
GATE_CANDIDATES = [
    os.path.join(PROJECT_ROOT, "Models", "legibility_gate.json"),
    os.path.join(PROJECT_ROOT, "models", "legibility_gate.json"),
]

MAX_CROPS_PER_TRACK = 5
MIN_PHYSICAL_WIDTH = 28
MIN_PHYSICAL_HEIGHT = 12
MIN_GENERALIZATION_CUTOFF = 0.45


def find_custom_rec_model_dir() -> str:
    for base in MODEL_CANDIDATES:
        if not os.path.isdir(base):
            continue
        if os.path.isfile(os.path.join(base, "inference.pdmodel")):
            return base
        for root, _, files in os.walk(base):
            if "inference.pdmodel" in files:
                return root
    return ""


def load_frozen_gate() -> dict:
    for p in GATE_CANDIDATES:
        if os.path.isfile(p):
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
    return {}


def find_en_dict_path() -> str:
    pkg_dir = os.path.dirname(os.path.abspath(paddleocr.__file__))
    for rel in [("ppocr", "utils", "en_dict.txt"), ("utils", "en_dict.txt")]:
        cand = os.path.join(pkg_dir, *rel)
        if os.path.isfile(cand):
            return cand
    for root, _, files in os.walk(pkg_dir):
        if "en_dict.txt" in files:
            return os.path.join(root, "en_dict.txt")
    return ""


def init_ocr_engine(rec_dir: str) -> PaddleOCR:
    dict_path = find_en_dict_path()
    kwargs = {
        "use_angle_cls": False,
        "lang": "en",
        "det": False,
        "enable_mkldnn": True,
        "cpu_threads": 4,
    }
    if rec_dir:
        kwargs["rec_model_dir"] = rec_dir
        if dict_path:
            kwargs["rec_char_dict_path"] = dict_path
    try:
        return PaddleOCR(show_log=False, **kwargs)
    except TypeError:
        fb = {"use_angle_cls": False, "lang": "en", "det": False}
        if rec_dir:
            fb["rec_model_dir"] = rec_dir
            if dict_path:
                fb["rec_char_dict_path"] = dict_path
        try:
            return PaddleOCR(show_log=False, **fb)
        except TypeError:
            return PaddleOCR(**fb)


def extract_text_and_conf(raw_result) -> tuple:
    if not raw_result:
        return "", 0.0
    stack = [raw_result]
    best_txt, best_cf = "", 0.0
    while stack:
        item = stack.pop()
        if isinstance(item, (list, tuple)):
            if len(item) == 2 and isinstance(item[0], str) and isinstance(item[1], (int, float)):
                txt = re.sub(r"[^A-Z0-9]", "", item[0].upper())
                cf = float(item[1])
                if txt and cf >= best_cf:
                    best_txt, best_cf = txt, cf
            else:
                stack.extend(item)
        elif isinstance(item, dict):
            for t, s in zip(item.get("rec_texts") or [], item.get("rec_scores") or []):
                txt = re.sub(r"[^A-Z0-9]", "", str(t).upper())
                cf = float(s)
                if txt and cf >= best_cf:
                    best_txt, best_cf = txt, cf
    return best_txt, best_cf


def is_valid_pakistani_plate(text: str) -> bool:
    if not text or len(text) < 4 or len(text) > 8:
        return False
    if re.match(r"^[A-Z]{1,4}\d{1,4}$", text):
        return True
    if re.match(r"^[A-Z]\d{7}$", text):
        return True
    if re.match(r"^[A-Z]{2}\d{5,6}$", text):
        return True
    return False


def compute_crop_quality(img: np.ndarray) -> dict:
    if img is None or img.size == 0:
        return {"w": 0, "h": 0, "tenengrad": 0.0, "norm_lap": 0.0, "contrast": 0.0}
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mean_val = float(np.mean(gray)) + 15.0

    smooth = cv2.GaussianBlur(gray, (3, 3), 0.8)
    lap_var = float(cv2.Laplacian(smooth, cv2.CV_32F, ksize=3).var())
    norm_lap = (lap_var / (mean_val ** 2)) * 1000.0

    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
    tenengrad = float(np.mean(gx * gx + gy * gy)) / mean_val

    p10, p90 = np.percentile(smooth, [10, 90])
    contrast = float(p90 - p10) / mean_val

    return {
        "w": int(w),
        "h": int(h),
        "tenengrad": float(tenengrad),
        "norm_lap": float(norm_lap),
        "contrast": float(contrast),
    }


def stitch_two_line_plate(img: np.ndarray) -> np.ndarray:
    hh, ww = img.shape[:2]
    top_h = img[:int(hh * 0.55), :]
    bot_h = img[int(hh * 0.45):, :]
    th = max(top_h.shape[0], bot_h.shape[0])
    top_r = cv2.resize(top_h, (max(1, int(ww * th / top_h.shape[0])), th))
    bot_r = cv2.resize(bot_h, (max(1, int(ww * th / bot_h.shape[0])), th))
    return np.hstack([top_r, bot_r])


def recognize_crop(ocr: PaddleOCR, img: np.ndarray, category: str) -> tuple:
    if img is None or img.size == 0:
        return "", 0.0
    hh, ww = img.shape[:2]
    if hh < 10 or ww < 16:
        return "", 0.0

    aspect = hh / float(ww)
    is_rickshaw = "rickshaw" in category.lower()
    check_two_line = (aspect >= 0.56) or (is_rickshaw and aspect >= 0.48)

    views = [stitch_two_line_plate(img), img] if (check_two_line and hh >= 16 and ww >= 16) else [img]
    best_valid = ("", 0.0)
    best_raw = ("", 0.0)

    for v in views:
        res = ocr.ocr(v, det=False, cls=False)
        txt, cf = extract_text_and_conf(res)
        if txt and cf > best_raw[1]:
            best_raw = (txt, cf)
        if is_valid_pakistani_plate(txt) and cf > best_valid[1]:
            best_valid = (txt, cf)
            if cf >= 0.92:
                return best_valid

    if not best_valid[0] and ww >= 30 and hh >= 15:
        rot_img = cv2.rotate(img, cv2.ROTATE_180)
        rot_views = [stitch_two_line_plate(rot_img)] if check_two_line else [rot_img]
        for v in rot_views:
            res = ocr.ocr(v, det=False, cls=False)
            txt, cf = extract_text_and_conf(res)
            if is_valid_pakistani_plate(txt) and cf > best_valid[1]:
                best_valid = (txt, cf)

    return best_valid if best_valid[0] else best_raw


def collect_track_plate_crops(folder_path: str) -> list:
    files = sorted(os.listdir(folder_path))
    manual = [f for f in files if f == "MANUAL_PLATE_CROP.jpg"]
    best = [f for f in files if f == "BEST_PLATE_CROP.jpg"]
    cands = [
        f for f in files
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
        and "plate" in f.lower()
        and f not in manual
        and f not in best
    ]
    ordered = (manual + best + cands)[:MAX_CROPS_PER_TRACK]
    return [os.path.join(folder_path, f) for f in ordered]


def load_existing_master_rows() -> tuple:
    default_cols = [
        "Vehicle_ID", "Category", "Plate_Number", "Plate_Confidence",
        "Helmet_Status", "Seatbelt_Status", "Phone_Status", "Plate_Image_Path",
        "Overloading_Status", "Tinted_Status"
    ]
    existing_map = {}
    if not os.path.exists(MASTER_CSV):
        return default_cols, existing_map
    with open(MASTER_CSV, "r", newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        cols = list(reader.fieldnames or default_cols)
        for c in default_cols:
            if c not in cols:
                cols.append(c)
        for row in reader:
            key = (str(row.get("Category", "")).strip(), str(row.get("Vehicle_ID", "")).strip())
            existing_map[key] = dict(row)
    return cols, existing_map


def consensus_select_plate_and_crop(cands: list, gate_cfg: dict) -> tuple:
    """Combines learned pairwise crop ranking with multi-frame consensus voting across sibling crops."""
    if not cands:
        return "", 0.0, {}

    ranker = gate_cfg.get("crop_ranker")
    if ranker:
        mu = np.array(ranker["mu"], dtype=np.float64)
        sigma = np.array(ranker["sigma"], dtype=np.float64)
        weights = np.array(ranker["weights"], dtype=np.float64)
        for c in cands:
            q = c["qual"]
            vec = np.array([
                math.log(max(1.0, q["w"])),
                math.log(max(1.0, q["h"])),
                math.log1p(max(0.0, q["tenengrad"])),
                math.log1p(max(0.0, q["norm_lap"])),
                max(0.0, q["contrast"]),
                float(c["conf"]),
                1.0 if c["valid_fmt"] else 0.0,
                1.0 if c["name"] == "BEST_PLATE_CROP.jpg" else 0.0,
            ], dtype=np.float64)
            c["rank_score"] = float(((vec - mu) / sigma) @ weights)
    else:
        for c in cands:
            c["rank_score"] = (1.5 if c["valid_fmt"] else 0.0) + math.log1p(c["qual"]["tenengrad"]) + float(c["conf"])

    ranked = sorted(cands, key=lambda x: x["rank_score"], reverse=True)
    top_crop = ranked[0]

    valid_cands = [c for c in ranked if c["txt"] and c["valid_fmt"]]
    if not valid_cands:
        return "", 0.0, top_crop

    # Convert rank scores into bounded softmax quality weights so sharper/clearer crops dominate voting
    max_rs = max(c["rank_score"] for c in valid_cands)
    votes = {}
    plate_best_crop = {}
    plate_support_count = {}

    for c in valid_cands:
        q_weight = math.exp(max(-12.0, min(0.0, c["rank_score"] - max_rs)))
        txt = c["txt"]
        votes[txt] = votes.get(txt, 0.0) + (q_weight * float(c["conf"]))
        plate_support_count[txt] = plate_support_count.get(txt, 0) + 1
        if txt not in plate_best_crop or c["rank_score"] > plate_best_crop[txt]["rank_score"]:
            plate_best_crop[txt] = c

    winner_plate = max(votes.items(), key=lambda kv: (kv[1], plate_best_crop[kv[0]]["conf"]))[0]

    # Anchor protection: keep top-ranked crop's plate unless an alternative has >=2 supporting crops
    if top_crop["valid_fmt"] and top_crop["txt"] != winner_plate and plate_support_count.get(winner_plate, 0) < 2:
        winner_plate = top_crop["txt"]

    chosen_crop = plate_best_crop[winner_plate]
    winner_conf = max(c["conf"] for c in valid_cands if c["txt"] == winner_plate)
    return winner_plate, float(winner_conf), chosen_crop


def evaluate_legibility(chosen_crop: dict, winner_plate: str, winner_conf: float, all_cands: list, category: str, gate_cfg: dict) -> tuple:
    """Evaluates standalone legibility probability using frozen Models/legibility_gate.json with generalization guards."""
    if not chosen_crop or not winner_plate or not is_valid_pakistani_plate(winner_plate):
        return False, 0.0

    q = chosen_crop["qual"]
    if q["w"] < MIN_PHYSICAL_WIDTH or q["h"] < MIN_PHYSICAL_HEIGHT:
        return False, 0.0

    lg = gate_cfg.get("legibility_gate")
    if not lg:
        return (winner_conf >= 0.65), float(winner_conf)

    mu = np.array(lg["mu"], dtype=np.float64)
    sigma = np.array(lg["sigma"], dtype=np.float64)
    weights = np.array(lg["weights"], dtype=np.float64)
    bias = float(lg["bias"])
    cutoffs = lg.get("cutoffs", {})

    agree = sum(1 for x in all_cands if x.get("txt") and x["txt"] == winner_plate) / float(max(1, len(all_cands)))

    vec = np.array([
        math.log(max(1.0, q["w"])),
        math.log(max(1.0, q["h"])),
        math.log1p(max(0.0, q["tenengrad"])),
        math.log1p(max(0.0, q["norm_lap"])),
        max(0.0, q["contrast"]),
        float(winner_conf),
        float(agree),
        1.0 if "bike" in category.lower() else 0.0,
        1.0 if "rickshaw" in category.lower() else 0.0,
    ], dtype=np.float64)

    fv = (vec - mu) / sigma
    logit = float(np.clip(fv @ weights + bias, -30.0, 30.0))
    prob = 1.0 / (1.0 + math.exp(-logit))

    cat_low = category.lower()
    if "bike" in cat_low:
        raw_th = float(cutoffs.get("Bikes_Motorcycles", cutoffs.get("default", 0.50)))
    elif "rickshaw" in cat_low:
        raw_th = float(cutoffs.get("Rickshaws", cutoffs.get("default", 0.50)))
    else:
        raw_th = float(cutoffs.get("Cars", cutoffs.get("default", 0.50)))

    # Generalization floor prevents small-sample calibration floors (e.g. 0.25) from admitting blurry plates on unseen videos
    effective_th = max(MIN_GENERALIZATION_CUTOFF, raw_th) if raw_th < 0.35 else raw_th
    return (prob >= effective_th), prob


def fmt_eta(seconds: float) -> str:
    s = max(0, int(seconds))
    m, sec = divmod(s, 60)
    return f"{m}m {sec:02d}s" if m > 0 else f"{sec}s"


def main():
    parser = argparse.ArgumentParser(description="Standalone Generalizable Karachi License Plate Reader")
    parser.add_argument("--no-cache", action="store_true", help="Ignore ocr_crop_cache.json and re-run PaddleOCR on all crops")
    args = parser.parse_args()

    if not os.path.isdir(CROPPED_DIR):
        print(f"[ERROR] Cropped photos directory not found: {CROPPED_DIR}", flush=True)
        sys.exit(1)

    gate_cfg = load_frozen_gate()
    if gate_cfg:
        cutoffs = gate_cfg.get("legibility_gate", {}).get("cutoffs", {})
        print(f"Loaded frozen legibility gate (reviewed={gate_cfg.get('reviewed_samples')} tracks) | Raw cutoffs: {cutoffs}", flush=True)
    else:
        print("[WARN] Models/legibility_gate.json not found; using default confidence fallback.", flush=True)

    cache = {}
    if not args.no_cache and os.path.isfile(CACHE_JSON):
        try:
            with open(CACHE_JSON, "r", encoding="utf-8") as f:
                cache = json.load(f)
            print(f"Loaded {len(cache)} cached crop OCR entries.", flush=True)
        except Exception:
            cache = {}

    ocr = None
    rec_dir = find_custom_rec_model_dir()
    fieldnames, existing_map = load_existing_master_rows()

    preferred_order = ["Cars", "Rickshaws", "Auto_Rickshaws", "Bikes_Motorcycles", "Unknown"]
    all_cats = [c for c in os.listdir(CROPPED_DIR) if os.path.isdir(os.path.join(CROPPED_DIR, c))]
    categories = sorted(all_cats, key=lambda c: (preferred_order.index(c) if c in preferred_order else 99, c))

    cache_dirty = False
    new_ocr_calls = 0
    cat_summary = {}
    t_start = time.time()

    for cat in categories:
        cat_dir = os.path.join(CROPPED_DIR, cat)
        folders = sorted([f for f in os.listdir(cat_dir) if os.path.isdir(os.path.join(cat_dir, f))])
        n_folders = len(folders)
        if n_folders == 0:
            continue

        print(f"\n▶ Reading {cat} ({n_folders} tracks)...", flush=True)
        st_cat = {"total": 0, "accepted": 0, "rejected": 0}
        cat_t0 = time.time()

        for idx, folder in enumerate(folders, 1):
            st_cat["total"] += 1
            folder_path = os.path.join(cat_dir, folder)
            crop_paths = collect_track_plate_crops(folder_path)

            cands = []
            for cp in crop_paths:
                st = os.stat(cp)
                rel_key = os.path.relpath(cp, PROJECT_ROOT).replace("\\", "/")
                sig = f"{int(st.st_mtime)}_{st.st_size}"
                cached = cache.get(rel_key)
                if cached and cached.get("sig") == sig:
                    qual = cached["qual"]
                    txt = re.sub(r"[^A-Z0-9]", "", str(cached.get("txt", "")).upper())
                    cf = float(cached.get("conf", 0.0))
                else:
                    if ocr is None:
                        print(f"Initializing PaddleOCR ({rec_dir or 'default weights'}) for uncached crops...", flush=True)
                        ocr = init_ocr_engine(rec_dir)
                    img = cv2.imread(cp)
                    qual = compute_crop_quality(img)
                    txt, cf = recognize_crop(ocr, img, cat)
                    cache[rel_key] = {"sig": sig, "qual": qual, "txt": txt, "conf": cf}
                    cache_dirty = True
                    new_ocr_calls += 1

                cands.append({
                    "name": os.path.basename(cp),
                    "path": cp,
                    "qual": qual,
                    "txt": txt,
                    "conf": cf,
                    "valid_fmt": is_valid_pakistani_plate(txt),
                })

            winner_plate, winner_conf, chosen_crop = consensus_select_plate_and_crop(cands, gate_cfg)
            is_legible, leg_prob = evaluate_legibility(chosen_crop, winner_plate, winner_conf, cands, cat, gate_cfg)

            row = existing_map.get((cat, folder), {
                "Vehicle_ID": folder,
                "Category": cat,
                "Helmet_Status": "N/A",
                "Seatbelt_Status": "N/A",
                "Phone_Status": "N/A",
                "Overloading_Status": "N/A",
            })
            row["Vehicle_ID"] = folder
            row["Category"] = cat
            row["Plate_Image_Path"] = chosen_crop.get("path", "") if chosen_crop else ""

            if is_legible and winner_plate:
                row["Plate_Number"] = winner_plate
                row["Plate_Confidence"] = f"{winner_conf:.4f}"
                st_cat["accepted"] += 1
            else:
                row["Plate_Number"] = "Unknown"
                row["Plate_Confidence"] = f"{winner_conf:.4f}"
                st_cat["rejected"] += 1

            existing_map[(cat, folder)] = row

            if idx % 100 == 0 or idx == n_folders:
                elapsed = max(0.01, time.time() - cat_t0)
                rate = idx / elapsed
                eta = (n_folders - idx) / max(0.01, rate)
                print(
                    f"  [{cat:<17}] {idx:>4}/{n_folders:<4} | Readable: {st_cat['accepted']:>3} | "
                    f"{rate:>5.1f} tracks/s | ETA: {fmt_eta(eta)}",
                    flush=True,
                )

        cat_summary[cat] = st_cat

    if cache_dirty:
        os.makedirs(os.path.dirname(CACHE_JSON), exist_ok=True)
        with open(CACHE_JSON, "w", encoding="utf-8") as f:
            json.dump(cache, f)

    os.makedirs(os.path.dirname(MASTER_CSV), exist_ok=True)
    with open(MASTER_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for key in sorted(existing_map.keys()):
            r = existing_map[key]
            for col in fieldnames:
                r.setdefault(col, "")
            writer.writerow({col: r[col] for col in fieldnames})

    print("\n" + "=" * 72, flush=True)
    print(f"PRODUCTION PLATE READING COMPLETE ({fmt_eta(time.time() - t_start)} | {new_ocr_calls} new crops decoded)", flush=True)
    for cat, st in sorted(cat_summary.items()):
        print(f"  [{cat:<18}] Total: {st['total']:>4} | Forwarded Readable: {st['accepted']:>4} | Held Back Unreadable: {st['rejected']:>4}", flush=True)
    print("=" * 72, flush=True)


if __name__ == "__main__":
    main()