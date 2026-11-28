import os
import re
import csv
import json
import math
import threading
from datetime import datetime
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs, quote, unquote
import cv2
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.normpath(os.path.join(SCRIPT_DIR, ".."))
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")
CROPPED_DIR = os.path.join(OUTPUT_DIR, "cropped_photos")
MASTER_CSV = os.path.join(OUTPUT_DIR, "master_violation_log.csv")
CACHE_JSON = os.path.join(OUTPUT_DIR, "ocr_crop_cache.json")
DECISIONS_CSV = os.path.join(OUTPUT_DIR, "legibility_decisions.csv")
FROZEN_GATE_JSON = os.path.join(PROJECT_ROOT, "Models", "legibility_gate.json")

HOST = "127.0.0.1"
PORT = 8766

STATE_LOCK = threading.Lock()
TRACKS = []
DECISIONS = {}  # vehicle_id -> {"decision": "yes"|"no", "preferred_crop": str, "category": str, "timestamp": str}


def norm_id(val: str) -> str:
    s = str(val).strip().replace("\\", "/")
    if "/" in s:
        parts = [p for p in s.split("/") if p]
        id_parts = [p for p in parts if p.lower().startswith("id_")]
        s = id_parts[-1] if id_parts else parts[-1]
    return s.lower().strip()


def is_valid_pakistani_plate(text: str) -> bool:
    t = re.sub(r"[^A-Z0-9]", "", str(text).upper())
    if not t or len(t) < 4 or len(t) > 8:
        return False
    if re.match(r"^[A-Z]{1,4}\d{1,4}$", t):
        return True
    if re.match(r"^[A-Z]\d{7}$", t):
        return True
    if re.match(r"^[A-Z]{2}\d{5,6}$", t):
        return True
    return False


def load_violation_tags() -> dict:
    tags = {}

    def add_tag(vid_raw: str, label: str):
        k = norm_id(vid_raw)
        if not k:
            return
        lst = tags.setdefault(k, [])
        if label not in lst:
            lst.append(label)

    if os.path.isfile(MASTER_CSV):
        with open(MASTER_CSV, "r", newline="", encoding="utf-8", errors="replace") as f:
            for r in csv.DictReader(f):
                vid = r.get("Vehicle_ID", "")
                if "without" in str(r.get("Helmet_Status", "")).lower() or "no helmet" in str(r.get("Helmet_Status", "")).lower():
                    add_tag(vid, "No Helmet")
                if "no_seatbelt" in str(r.get("Seatbelt_Status", "")).lower() or "without" in str(r.get("Seatbelt_Status", "")).lower():
                    add_tag(vid, "No Seatbelt")
                if "tinted" in str(r.get("Tinted_Status", "")).lower() and "clear" not in str(r.get("Tinted_Status", "")).lower():
                    add_tag(vid, "Tinted Glass")
                ov = str(r.get("Overloading_Status", "")).lower()
                if ov in ("yes", "violation", "overloaded", "true", "1") or ("overload" in ov and "no" not in ov):
                    add_tag(vid, "Overloading")

    module_specs = [
        ("helmet_results.csv", ["vehicle_id", "Vehicle_ID"], ["status", "helmet_status", "label"], ["without_helmet", "no_helmet"], "No Helmet"),
        ("seatbelt_results.csv", ["vehicle_id", "Vehicle_ID"], ["status", "seatbelt_status", "label"], ["no_seatbelt_frame", "no_seatbelt"], "No Seatbelt"),
        ("tinted_windshield_results.csv", ["vehicle_id", "Vehicle_ID"], ["status", "tinted_status", "label"], ["tinted_violation"], "Tinted Glass"),
        ("overloading_results.csv", ["vehicle_id", "Vehicle_ID"], ["track_confirmed_violation", "status"], ["yes", "true", "1", "violation"], "Bike Overloading"),
        ("rickshaw_overloading_results.csv", ["vehicle_id", "Vehicle_ID"], ["track_confirmed_violation", "status"], ["yes", "true", "1", "violation"], "Rickshaw Overloading"),
    ]
    for fn, id_cols, st_cols, pos_vals, badge in module_specs:
        p = os.path.join(OUTPUT_DIR, fn)
        if not os.path.isfile(p):
            continue
        with open(p, "r", newline="", encoding="utf-8", errors="replace") as f:
            for r in csv.DictReader(f):
                vid = next((r[c] for c in id_cols if c in r and r[c]), "")
                st = next((str(r[c]).strip().lower() for c in st_cols if c in r and r[c]), "")
                if any(pv in st for pv in pos_vals):
                    add_tag(vid, badge)
    return tags


def quick_crop_quality(img_path: str) -> dict:
    im = cv2.imread(img_path)
    if im is None or im.size == 0:
        return {"w": 0, "h": 0, "tenengrad": 0.0, "norm_lap": 0.0, "contrast": 0.0}
    h, w = im.shape[:2]
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mean_val = float(np.mean(gray)) + 15.0
    smooth = cv2.GaussianBlur(gray, (3, 3), 0.8)
    lap_var = float(cv2.Laplacian(smooth, cv2.CV_32F, ksize=3).var())
    norm_lap = (lap_var / (mean_val ** 2)) * 1000.0
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
    tenengrad = float(np.mean(gx * gx + gy * gy)) / mean_val
    p10, p90 = np.percentile(smooth, [10, 90])
    contrast = float(p90 - p10) / mean_val
    return {"w": int(w), "h": int(h), "tenengrad": float(tenengrad), "norm_lap": float(norm_lap), "contrast": float(contrast)}


def load_decisions() -> None:
    if not os.path.isfile(DECISIONS_CSV):
        return
    with open(DECISIONS_CSV, "r", newline="", encoding="utf-8", errors="replace") as f:
        for r in csv.DictReader(f):
            vid = str(r.get("vehicle_id", "")).strip()
            dec = str(r.get("decision", "")).strip().lower()
            if vid and dec in ("yes", "no"):
                DECISIONS[vid] = {
                    "decision": dec,
                    "preferred_crop": str(r.get("preferred_crop", "")).strip(),
                    "category": str(r.get("category", "")).strip(),
                    "timestamp": str(r.get("timestamp", "")).strip(),
                }


def flush_decisions() -> None:
    os.makedirs(os.path.dirname(DECISIONS_CSV), exist_ok=True)
    tmp = DECISIONS_CSV + ".tmp"
    cols = ["vehicle_id", "category", "decision", "preferred_crop", "timestamp"]
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for vid, rec in DECISIONS.items():
            w.writerow({
                "vehicle_id": vid,
                "category": rec.get("category", ""),
                "decision": rec["decision"],
                "preferred_crop": rec.get("preferred_crop", ""),
                "timestamp": rec.get("timestamp", ""),
            })
    os.replace(tmp, DECISIONS_CSV)


def build_tracks_index() -> None:
    global TRACKS
    load_decisions()
    vtags = load_violation_tags()

    cache = {}
    if os.path.isfile(CACHE_JSON):
        try:
            with open(CACHE_JSON, "r", encoding="utf-8") as f:
                cache = json.load(f)
        except Exception:
            cache = {}

    master_map = {}
    if os.path.isfile(MASTER_CSV):
        with open(MASTER_CSV, "r", newline="", encoding="utf-8", errors="replace") as f:
            for r in csv.DictReader(f):
                master_map[(str(r.get("Category", "")).strip(), str(r.get("Vehicle_ID", "")).strip())] = dict(r)

    items = []
    if not os.path.isdir(CROPPED_DIR):
        return

    for cat in sorted(os.listdir(CROPPED_DIR)):
        cat_dir = os.path.join(CROPPED_DIR, cat)
        if not os.path.isdir(cat_dir):
            continue
        for folder in sorted(os.listdir(cat_dir)):
            folder_path = os.path.join(cat_dir, folder)
            if not os.path.isdir(folder_path):
                continue

            files = sorted(os.listdir(folder_path))
            veh_img = ""
            cands = []
            for fn in files:
                low = fn.lower()
                if not low.endswith((".jpg", ".jpeg", ".png")):
                    continue
                url = f"/img/{quote(cat)}/{quote(folder)}/{quote(fn)}"
                if "plate" in low:
                    full_p = os.path.join(folder_path, fn)
                    rel_key = os.path.relpath(full_p, PROJECT_ROOT).replace("\\", "/")
                    c_entry = cache.get(rel_key)
                    if c_entry:
                        qual = c_entry["qual"]
                        txt = re.sub(r"[^A-Z0-9]", "", str(c_entry.get("txt", "")).upper())
                        conf = float(c_entry.get("conf", 0.0))
                    else:
                        qual = quick_crop_quality(full_p)
                        txt, conf = "", 0.0
                    cands.append({
                        "name": fn,
                        "url": url,
                        "w": qual["w"],
                        "h": qual["h"],
                        "tenengrad": round(qual["tenengrad"], 1),
                        "norm_lap": round(qual["norm_lap"], 2),
                        "contrast": round(qual["contrast"], 3),
                        "txt": txt,
                        "conf": round(conf, 3),
                        "valid_fmt": is_valid_pakistani_plate(txt),
                    })
                elif fn == "BEST.jpg" or not veh_img:
                    veh_img = url

            if not cands:
                continue

            # Sort candidates by Tenengrad sharpness descending so sharpest appears #1
            cands.sort(key=lambda c: (c["tenengrad"], c["w"]), reverse=True)
            mrow = master_map.get((cat, folder), {})
            chosen_name = os.path.basename(str(mrow.get("Plate_Image_Path", "")).strip())
            for c in cands:
                c["is_chosen"] = (c["name"] == chosen_name)

            best_c = cands[0]
            top_txt = next((c["txt"] for c in cands if c["txt"]), "")
            top_conf = max([c["conf"] for c in cands], default=0.0)
            agree = sum(1 for c in cands if c["txt"] and c["txt"] == top_txt) / float(len(cands))
            violations = vtags.get(norm_id(folder), [])
            chosen_not_sharpest = bool(chosen_name and chosen_name != best_c["name"] and len(cands) > 1)

            items.append({
                "vehicle_id": folder,
                "category": cat,
                "vehicle_img": veh_img,
                "cands": cands,
                "chosen_crop": chosen_name,
                "chosen_not_sharpest": chosen_not_sharpest,
                "violations": violations,
                "has_violation": len(violations) > 0,
                "pred_plate": top_txt or str(mrow.get("Plate_Number", "")),
                "pred_conf": round(top_conf, 3),
                "features": {
                    "w": best_c["w"],
                    "h": best_c["h"],
                    "tenengrad": best_c["tenengrad"],
                    "norm_lap": best_c["norm_lap"],
                    "contrast": best_c["contrast"],
                    "conf": top_conf,
                    "agree": agree,
                    "is_bike": 1.0 if "bike" in cat.lower() else 0.0,
                    "is_rickshaw": 1.0 if "rickshaw" in cat.lower() else 0.0,
                },
            })

    def sort_key(t):
        v_pri = 0 if t["has_violation"] else 1
        c_pri = 0 if "bike" in t["category"].lower() else (1 if "rickshaw" in t["category"].lower() else 2)
        return (v_pri, c_pri, -t["features"]["tenengrad"], t["vehicle_id"])

    items.sort(key=sort_key)
    TRACKS = items


def filter_tracks(scope: str) -> list:
    if scope == "violations_bikes":
        return [t for t in TRACKS if t["has_violation"] and "bike" in t["category"].lower()]
    if scope == "violations_all":
        return [t for t in TRACKS if t["has_violation"]]
    if scope == "suspects":
        return [t for t in TRACKS if t["chosen_not_sharpest"]]
    if scope == "cars_rickshaws":
        return [t for t in TRACKS if "bike" not in t["category"].lower()]
    return TRACKS


def build_payload(scope: str = "violations_all", idx: int = None, mode: str = "next_unreviewed") -> dict:
    pool = filter_tracks(scope)
    total = len(pool)
    yes_cnt = sum(1 for t in pool if DECISIONS.get(t["vehicle_id"], {}).get("decision") == "yes")
    no_cnt = sum(1 for t in pool if DECISIONS.get(t["vehicle_id"], {}).get("decision") == "no")
    rev_cnt = yes_cnt + no_cnt

    if total == 0:
        return {"total": 0, "reviewed": 0, "yes": 0, "no": 0, "current": None, "prefetch": []}

    pos = 0
    if mode == "exact" and idx is not None:
        pos = max(0, min(total - 1, idx))
    elif mode == "prev" and idx is not None:
        pos = max(0, idx - 1)
    else:
        start = 0 if idx is None else (idx + 1)
        found = None
        for off in range(total):
            cand = (start + off) % total
            if pool[cand]["vehicle_id"] not in DECISIONS:
                found = cand
                break
        pos = found if found is not None else min(total - 1, start % total)

    cur = dict(pool[pos])
    cur["pos"] = pos
    cur["saved"] = DECISIONS.get(cur["vehicle_id"])

    prefetch = []
    for step in range(1, 5):
        pt = pool[(pos + step) % total]
        if pt["vehicle_img"]:
            prefetch.append(pt["vehicle_img"])
        for c in pt["cands"][:4]:
            prefetch.append(c["url"])

    return {
        "total": total,
        "reviewed": rev_cnt,
        "yes": yes_cnt,
        "no": no_cnt,
        "current": cur,
        "prefetch": prefetch,
    }


def crop_feat_vec(c: dict) -> np.ndarray:
    """8-D feature vector describing a single candidate plate crop for pairwise ranking."""
    return np.array([
        math.log(max(1.0, c["w"])),
        math.log(max(1.0, c["h"])),
        math.log1p(max(0.0, c["tenengrad"])),
        math.log1p(max(0.0, c["norm_lap"])),
        max(0.0, c["contrast"]),
        float(c["conf"]),
        1.0 if c.get("valid_fmt") else 0.0,
        1.0 if c["name"] == "BEST_PLATE_CROP.jpg" else 0.0,
    ], dtype=np.float64)


def track_feat_vec(selected_c: dict, all_cands: list, cat: str) -> np.ndarray:
    """9-D feature vector anchored on the selected best crop for track-level legibility gating."""
    sel_txt = selected_c.get("txt", "")
    agree = sum(1 for x in all_cands if x.get("txt") and x["txt"] == sel_txt) / float(max(1, len(all_cands)))
    return np.array([
        math.log(max(1.0, selected_c["w"])),
        math.log(max(1.0, selected_c["h"])),
        math.log1p(max(0.0, selected_c["tenengrad"])),
        math.log1p(max(0.0, selected_c["norm_lap"])),
        max(0.0, selected_c["contrast"]),
        float(selected_c["conf"]),
        float(agree),
        1.0 if "bike" in cat.lower() else 0.0,
        1.0 if "rickshaw" in cat.lower() else 0.0,
    ], dtype=np.float64)


def calibrate_and_freeze_gate() -> dict:
    """Learns both Pairwise Crop Selection weights and Track Legibility Gate from human reviews."""
    # Stage 1: Fit Pairwise Crop Ranker from Yes tracks where user picked preferred_crop among >=2 cands
    pair_X, pair_y = [], []
    all_crop_vecs = []
    override_count = 0

    for t in TRACKS:
        for c in t["cands"]:
            all_crop_vecs.append(crop_feat_vec(c))
        dec = DECISIONS.get(t["vehicle_id"])
        if not dec or dec["decision"] != "yes" or len(t["cands"]) < 2:
            continue
        pref_name = dec.get("preferred_crop", "")
        pos_c = next((c for c in t["cands"] if c["name"] == pref_name), None)
        if not pos_c:
            continue
        if t.get("chosen_crop") and pref_name != t["chosen_crop"]:
            override_count += 1
        v_pos = crop_feat_vec(pos_c)
        for neg_c in t["cands"]:
            if neg_c["name"] == pref_name:
                continue
            v_neg = crop_feat_vec(neg_c)
            pair_X.append(v_pos - v_neg)
            pair_y.append(1.0)
            pair_X.append(v_neg - v_pos)
            pair_y.append(0.0)

    if all_crop_vecs:
        C_mat = np.vstack(all_crop_vecs)
        c_mu = C_mat.mean(axis=0)
        c_sigma = C_mat.std(axis=0) + 1e-6
    else:
        c_mu = np.zeros(8, dtype=np.float64)
        c_sigma = np.ones(8, dtype=np.float64)

    # Prior weights favoring sharpness, width, valid format, and confidence; refined by user pairwise choices
    c_weights = np.array([0.35, 0.20, 0.85, 0.30, 0.20, 0.60, 0.70, 0.25], dtype=np.float64)
    if len(pair_X) >= 10:
        PX = np.vstack(pair_X) / c_sigma
        py = np.array(pair_y, dtype=np.float64)
        rw = c_weights.copy()
        for _ in range(500):
            logits = np.clip(PX @ rw, -30.0, 30.0)
            probs = 1.0 / (1.0 + np.exp(-logits))
            grad = (PX.T @ (probs - py)) / len(py) + 0.05 * (rw - c_weights)
            rw -= 0.15 * grad
        c_weights = rw

    def pick_best_crop(track: dict) -> dict:
        dec = DECISIONS.get(track["vehicle_id"])
        if dec and dec["decision"] == "yes" and dec.get("preferred_crop"):
            explicit = next((c for c in track["cands"] if c["name"] == dec["preferred_crop"]), None)
            if explicit:
                return explicit
        best_c = track["cands"][0]
        best_score = -1e18
        for c in track["cands"]:
            fv = (crop_feat_vec(c) - c_mu) / c_sigma
            sc = float(fv @ c_weights)
            if sc > best_score:
                best_score = sc
                best_c = c
        return best_c

    # Stage 2: Fit Track Legibility Gate anchored on each track's selected/top-ranked crop
    X_list, y_list, cats = [], [], []
    for t in TRACKS:
        dec = DECISIONS.get(t["vehicle_id"])
        if not dec:
            continue
        chosen_c = pick_best_crop(t)
        X_list.append(track_feat_vec(chosen_c, t["cands"], t["category"]))
        y_list.append(1.0 if dec["decision"] == "yes" else 0.0)
        cats.append(t["category"])

    if len(X_list) < 20 or len(set(y_list)) < 2:
        return {"ok": False, "error": "Review at least 20 tracks with both Yes and No examples before calibrating."}

    X = np.vstack(X_list)
    y = np.array(y_list, dtype=np.float64)
    mu = X.mean(axis=0)
    sigma = X.std(axis=0) + 1e-6
    Xn = (X - mu) / sigma

    w = np.zeros(Xn.shape[1], dtype=np.float64)
    b = 0.0
    for _ in range(600):
        logits = np.clip(Xn @ w + b, -30.0, 30.0)
        probs = 1.0 / (1.0 + np.exp(-logits))
        err = probs - y
        w -= 0.15 * ((Xn.T @ err) / len(y) + 0.04 * w)
        b -= 0.15 * float(np.mean(err))

    all_probs = 1.0 / (1.0 + np.exp(-np.clip(Xn @ w + b, -30.0, 30.0)))

    def best_threshold(mask: np.ndarray, default_th: float) -> tuple:
        if mask.sum() < 10 or len(set(y[mask])) < 2:
            return default_th, 0.0
        sub_p = all_probs[mask]
        sub_y = y[mask]
        best_th, best_f1, best_acc = default_th, -1.0, 0.0
        for th in np.linspace(0.25, 0.85, 61):
            pred = (sub_p >= th).astype(np.float64)
            tp = float(np.sum((pred == 1) & (sub_y == 1)))
            fp = float(np.sum((pred == 1) & (sub_y == 0)))
            fn = float(np.sum((pred == 0) & (sub_y == 1)))
            prec = tp / max(1.0, tp + fp)
            rec = tp / max(1.0, tp + fn)
            f1 = 2 * prec * rec / max(1e-6, prec + rec)
            if f1 > best_f1:
                best_f1 = f1
                best_th = float(th)
                best_acc = float(np.mean(pred == sub_y))
        return round(best_th, 3), round(best_acc * 100.0, 1)

    bike_mask = np.array(["bike" in c.lower() for c in cats])
    rick_mask = np.array(["rickshaw" in c.lower() for c in cats])
    car_mask = ~(bike_mask | rick_mask)

    global_th, global_acc = best_threshold(np.ones(len(y), dtype=bool), 0.50)
    bike_th, bike_acc = best_threshold(bike_mask, global_th)
    rick_th, rick_acc = best_threshold(rick_mask, global_th)
    car_th, car_acc = best_threshold(car_mask, global_th)

    gate_payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "reviewed_samples": int(len(y)),
        "crop_overrides_learned": int(override_count),
        "crop_ranker": {
            "feature_names": ["log_w", "log_h", "log1p_tenengrad", "log1p_norm_lap", "contrast", "conf", "valid_fmt", "is_best_file"],
            "mu": [round(float(v), 6) for v in c_mu],
            "sigma": [round(float(v), 6) for v in c_sigma],
            "weights": [round(float(v), 6) for v in c_weights],
        },
        "legibility_gate": {
            "feature_names": ["log_w", "log_h", "log1p_tenengrad", "log1p_norm_lap", "contrast", "conf", "agree", "is_bike", "is_rickshaw"],
            "mu": [round(float(v), 6) for v in mu],
            "sigma": [round(float(v), 6) for v in sigma],
            "weights": [round(float(v), 6) for v in w],
            "bias": round(float(b), 6),
            "cutoffs": {
                "Bikes_Motorcycles": bike_th,
                "Rickshaws": rick_th,
                "Cars": car_th,
                "default": global_th,
            },
        },
    }

    os.makedirs(os.path.dirname(FROZEN_GATE_JSON), exist_ok=True)
    with open(FROZEN_GATE_JSON, "w", encoding="utf-8") as f:
        json.dump(gate_payload, f, indent=2)

    # Immediately apply both Crop Ranker + Legibility Gate to master_violation_log.csv
    accepted_counts = {}
    if os.path.isfile(MASTER_CSV):
        with open(MASTER_CSV, "r", newline="", encoding="utf-8", errors="replace") as f:
            reader = csv.DictReader(f)
            cols = list(reader.fieldnames or [])
            rows = list(reader)

        track_lookup = {(t["category"], t["vehicle_id"]): t for t in TRACKS}
        for r in rows:
            cat = str(r.get("Category", "")).strip()
            vid = str(r.get("Vehicle_ID", "")).strip()
            t = track_lookup.get((cat, vid))
            if not t:
                continue

            best_c = pick_best_crop(t)
            best_c_path = os.path.join(CROPPED_DIR, cat, vid, best_c["name"])
            r["Plate_Image_Path"] = best_c_path

            fv = (track_feat_vec(best_c, t["cands"], cat) - mu) / sigma
            prob = 1.0 / (1.0 + math.exp(-float(np.clip(fv @ w + b, -30.0, 30.0))))
            th = bike_th if "bike" in cat.lower() else (rick_th if "rickshaw" in cat.lower() else car_th)

            dec = DECISIONS.get(vid)
            cand_plate = re.sub(r"[^A-Z0-9]", "", str(best_c.get("txt", "")).upper())
            is_readable = (dec["decision"] == "yes") if dec else (prob >= th)

            if is_readable and cand_plate and cand_plate != "UNKNOWN":
                r["Plate_Number"] = cand_plate
                r["Plate_Confidence"] = f"{float(best_c.get('conf', 0.0)):.4f}"
                accepted_counts[cat] = accepted_counts.get(cat, 0) + 1
            else:
                r["Plate_Number"] = "Unknown"

        tmp_m = MASTER_CSV + ".tmp"
        with open(tmp_m, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=cols)
            writer.writeheader()
            for r in rows:
                writer.writerow({c: r.get(c, "") for c in cols})
        os.replace(tmp_m, MASTER_CSV)

    return {
        "ok": True,
        "gate_path": FROZEN_GATE_JSON,
        "reviewed": int(len(y)),
        "overrides": int(override_count),
        "cutoffs": gate_payload["legibility_gate"]["cutoffs"],
        "agreement": {"Bikes": bike_acc, "Rickshaws": rick_acc, "Cars": car_acc, "Overall": global_acc},
        "accepted_counts": accepted_counts,
    }


HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>e-Challan Plate Legibility &amp; Crop Selector</title>
<style>
  body { font-family: system-ui, -apple-system, sans-serif; background: #0b1120; color: #f1f5f9; margin: 0; padding: 18px; }
  .wrap { max-width: 1260px; margin: 0 auto; }
  .topbar { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px; background: #1e293b; padding: 12px 18px; border-radius: 12px; border: 1px solid #334155; margin-bottom: 16px; }
  .stats span { margin-right: 16px; font-weight: 700; font-size: 14px; }
  .num { color: #38bdf8; font-size: 17px; }
  .yes-num { color: #22c55e; font-size: 17px; }
  .no-num { color: #f87171; font-size: 17px; }
  select, button { padding: 9px 14px; border-radius: 8px; border: none; font-weight: 700; font-size: 13px; cursor: pointer; }
  select { background: #0f172a; color: #f1f5f9; border: 1px solid #475569; }
  .btn-yes { background: #16a34a; color: #fff; font-size: 16px; padding: 14px 24px; }
  .btn-no { background: #dc2626; color: #fff; font-size: 16px; padding: 14px 24px; }
  .btn-nav { background: #334155; color: #e2e8f0; }
  .btn-cal { background: #0284c7; color: #fff; }
  .grid { display: grid; grid-template-columns: 350px 1fr; gap: 18px; }
  .panel { background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 16px; }
  .veh-img { width: 100%; max-height: 360px; object-fit: contain; background: #020617; border-radius: 8px; display: block; }
  .cands { display: grid; grid-template-columns: repeat(auto-fill, minmax(185px, 1fr)); gap: 12px; margin: 12px 0 18px; }
  .cand { background: #0f172a; border: 2px solid #334155; border-radius: 8px; padding: 8px; text-align: center; cursor: pointer; position: relative; transition: border-color 0.12s, transform 0.08s; }
  .cand:hover { border-color: #64748b; }
  .cand.prev-chosen { border-style: dashed; border-color: #38bdf8; }
  .cand.selected-best { border-style: solid; border-color: #22c55e; background: #052e16; }
  .cand img { width: 100%; height: 92px; object-fit: contain; display: block; margin-bottom: 6px; }
  .key-num { position: absolute; top: 6px; left: 6px; background: #1e293b; border: 1px solid #475569; color: #e2e8f0; font-size: 11px; font-weight: 800; padding: 1px 6px; border-radius: 4px; }
  .vbadge { display: inline-block; padding: 3px 9px; border-radius: 999px; font-size: 12px; font-weight: 700; background: #7f1d1d; color: #fecaca; margin-right: 6px; }
  .cbadge { display: inline-block; padding: 3px 9px; border-radius: 999px; font-size: 12px; font-weight: 700; background: #0f172a; color: #38bdf8; margin-right: 6px; }
  .pred-box { background: #0f172a; border: 1px solid #334155; border-radius: 8px; padding: 10px 14px; margin-bottom: 14px; display: flex; justify-content: space-between; align-items: center; }
  .actions { display: flex; gap: 14px; align-items: center; flex-wrap: wrap; }
  kbd { background: #0f172a; border: 1px solid #475569; border-radius: 4px; padding: 2px 6px; font-family: monospace; }
</style>
</head>
<body>
<div class="wrap">
  <div class="topbar">
    <div class="stats">
      <span>Queue: <b class="num" id="stProg">0 / 0</b></span>
      <span>Yes (Forward): <b class="yes-num" id="stYes">0</b></span>
      <span>No (Hold Back): <b class="no-num" id="stNo">0</b></span>
    </div>
    <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
      <select id="scopeSel" onchange="loadState('next_unreviewed', null)">
        <option value="violations_bikes">Violation Bikes Only (Priority)</option>
        <option value="violations_all" selected>All Violation Tracks</option>
        <option value="suspects">Chosen != Sharpest (Suspects)</option>
        <option value="cars_rickshaws">Cars &amp; Rickshaws</option>
        <option value="all">All Tracks</option>
      </select>
      <button class="btn-nav" onclick="nav('prev')">← Prev (Ctrl+Z)</button>
      <button class="btn-nav" onclick="nav('next')">Skip →</button>
      <button class="btn-cal" onclick="calibrateGate()">Calibrate &amp; Freeze Gate</button>
    </div>
  </div>

  <div class="grid">
    <div class="panel">
      <div id="badgesRow" style="margin-bottom:8px;"></div>
      <div id="vidText" style="font-size:12px;color:#94a3b8;margin-bottom:8px;word-break:break-all;"></div>
      <img id="vehImg" class="veh-img" src="" alt="Vehicle">
    </div>

    <div class="panel">
      <div class="pred-box">
        <div>
          <span style="font-size:12px;color:#94a3b8;">Selected Crop Reading (<b id="selCropName" style="color:#22c55e;">—</b>):</span><br>
          <b id="predText" style="font-size:24px;letter-spacing:2px;color:#f8fafc;">—</b>
        </div>
        <div id="sharpSummary" style="text-align:right;font-size:12px;color:#94a3b8;"></div>
      </div>

      <div style="font-weight:700;font-size:13px;color:#cbd5e1;">
        Click any crop (or press <kbd>1</kbd>–<kbd>9</kbd>) to choose which crop should be used, then press <kbd>Y</kbd> or <kbd>N</kbd>:
      </div>
      <div class="cands" id="candsGrid"></div>

      <div class="actions">
        <button class="btn-yes" onclick="vote('yes')">✓ YES — Readable with Selected Crop (Y)</button>
        <button class="btn-no" onclick="vote('no')">✕ NO — All Too Blurry, Hold Back (N)</button>
      </div>
      <div id="statusLine" style="margin-top:12px;font-size:13px;color:#38bdf8;"></div>
    </div>
  </div>
</div>

<script>
let curTrack = null;
let selectedCropName = '';
const preCache = new Set();

function prefetch(urls) {
  (urls || []).forEach(u => {
    if (!preCache.has(u)) { preCache.add(u); const im = new Image(); im.src = u; }
  });
}

function selectCrop(cropName) {
  if (!curTrack || !curTrack.cands) return;
  const cand = curTrack.cands.find(c => c.name === cropName) || curTrack.cands[0];
  if (!cand) return;
  selectedCropName = cand.name;

  document.getElementById('selCropName').textContent = cand.name;
  document.getElementById('predText').textContent = cand.txt || 'NONE';
  const f = curTrack.features || {};
  document.getElementById('sharpSummary').innerHTML =
    `Crop Size: <b>${cand.w}x${cand.h}px</b> &nbsp;|&nbsp; Sharpness: <b>${cand.tenengrad}</b><br>` +
    `Crop Conf: <b>${cand.conf.toFixed(2)}</b> &nbsp;|&nbsp; Track Consensus: <b>${Math.round((f.agree || 0)*100)}%</b>`;

  document.querySelectorAll('.cand').forEach(el => {
    const isSel = el.dataset.name === selectedCropName;
    el.classList.toggle('selected-best', isSel);
    const tag = el.querySelector('.sel-badge');
    if (tag) tag.style.display = isSel ? 'inline-block' : 'none';
  });
}

function render(data) {
  document.getElementById('stProg').textContent = `${data.reviewed} / ${data.total}`;
  document.getElementById('stYes').textContent = data.yes;
  document.getElementById('stNo').textContent = data.no;
  prefetch(data.prefetch);
  curTrack = data.current;
  if (!curTrack) return;

  const badges = [`<span class="cbadge">${curTrack.category} (#${curTrack.pos + 1})</span>`];
  (curTrack.violations || []).forEach(v => badges.push(`<span class="vbadge">${v}</span>`));
  document.getElementById('badgesRow').innerHTML = badges.join('');
  document.getElementById('vidText').textContent = curTrack.vehicle_id;
  document.getElementById('vehImg').src = curTrack.vehicle_img || '';

  const defaultCrop = (curTrack.saved && curTrack.saved.preferred_crop)
    ? curTrack.saved.preferred_crop
    : (curTrack.cands[0] ? curTrack.cands[0].name : '');

  const grid = document.getElementById('candsGrid');
  grid.innerHTML = '';
  (curTrack.cands || []).forEach((c, idx) => {
    const div = document.createElement('div');
    div.className = 'cand' + (c.is_chosen ? ' prev-chosen' : '');
    div.dataset.name = c.name;
    div.onclick = () => selectCrop(c.name);
    div.innerHTML = `
      <span class="key-num">${idx + 1}</span>
      <img src="${c.url}">
      <div style="font-size:11px;font-weight:700;color:#e2e8f0;">${c.name}</div>
      <div style="margin:3px 0;">
        <span class="sel-badge" style="display:none;background:#16a34a;color:#fff;font-size:10px;font-weight:800;padding:1px 6px;border-radius:4px;">SELECTED</span>
        ${c.is_chosen ? '<span style="background:#0284c7;color:#fff;font-size:10px;font-weight:700;padding:1px 6px;border-radius:4px;">OLD CHOSEN</span>' : ''}
      </div>
      <div style="font-size:11px;color:#94a3b8;">${c.w}x${c.h}px | Sharp: <b>${c.tenengrad}</b></div>
      <div style="font-size:11px;color:#38bdf8;">Read: ${c.txt || '—'} (${c.conf.toFixed(2)})</div>`;
    grid.appendChild(div);
  });

  selectCrop(defaultCrop);

  document.getElementById('statusLine').textContent = curTrack.saved
    ? `Already reviewed: ${curTrack.saved.decision.toUpperCase()} ${curTrack.saved.preferred_crop ? '(' + curTrack.saved.preferred_crop + ')' : ''} [${curTrack.saved.timestamp}]`
    : 'Press 1-9 (or click) to pick the clearest crop, then Y to forward or N to hold back.';
}

async function loadState(mode = 'next_unreviewed', idx = null) {
  const scope = document.getElementById('scopeSel').value;
  const q = `?scope=${encodeURIComponent(scope)}&mode=${encodeURIComponent(mode)}` + (idx !== null ? `&idx=${idx}` : '');
  const res = await fetch('/api/state' + q);
  render(await res.json());
}

async function vote(decision) {
  if (!curTrack) return;
  const scope = document.getElementById('scopeSel').value;
  const res = await fetch('/api/vote', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      scope,
      pos: curTrack.pos,
      vehicle_id: curTrack.vehicle_id,
      category: curTrack.category,
      decision,
      preferred_crop: decision === 'yes' ? selectedCropName : ''
    })
  });
  render(await res.json());
}

function nav(dir) {
  if (!curTrack) return;
  if (dir === 'prev') loadState('prev', curTrack.pos);
  else loadState('exact', curTrack.pos + 1);
}

async function calibrateGate() {
  const res = await fetch('/api/calibrate', { method: 'POST' });
  const d = await res.json();
  if (!d.ok) { alert(d.error); return; }
  alert(
    `Frozen Crop Ranker & Legibility Gate Saved to:\\n${d.gate_path}\\n\\n` +
    `Reviewed Tracks: ${d.reviewed} (Crop Overrides Learned: ${d.overrides})\\n` +
    `Learned Cutoffs: Bikes=${d.cutoffs.Bikes_Motorcycles}, Rickshaws=${d.cutoffs.Rickshaws}, Cars=${d.cutoffs.Cars}\\n` +
    `Human Agreement: Overall=${d.agreement.Overall}%, Bikes=${d.agreement.Bikes}%\\n` +
    `Accepted Readable Tracks: ${JSON.stringify(d.accepted_counts)}`
  );
}

document.addEventListener('keydown', (e) => {
  if (e.key >= '1' && e.key <= '9' && curTrack && curTrack.cands) {
    const idx = parseInt(e.key, 10) - 1;
    if (idx < curTrack.cands.length) {
      e.preventDefault();
      selectCrop(curTrack.cands[idx].name);
    }
  } else if (e.key.toLowerCase() === 'y' || e.key === 'Enter' || e.key === 'ArrowRight') {
    e.preventDefault(); vote('yes');
  } else if (e.key.toLowerCase() === 'n' || e.key === 'Backspace' || e.key === 'Delete') {
    e.preventDefault(); vote('no');
  } else if (((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') || e.key === 'ArrowLeft') {
    e.preventDefault(); nav('prev');
  }
});

loadState('next_unreviewed', null);
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def send_json(self, obj: dict):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        p = urlparse(self.path)
        if p.path == "/":
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif p.path == "/api/state":
            qs = parse_qs(p.query)
            scope = qs.get("scope", ["violations_all"])[0]
            mode = qs.get("mode", ["next_unreviewed"])[0]
            idx = int(qs["idx"][0]) if "idx" in qs else None
            with STATE_LOCK:
                payload = build_payload(scope=scope, idx=idx, mode=mode)
            self.send_json(payload)
        elif p.path.startswith("/img/"):
            rel = [unquote(x) for x in p.path[len("/img/"):].split("/")]
            fp = os.path.normpath(os.path.join(CROPPED_DIR, *rel))
            if not fp.startswith(os.path.abspath(CROPPED_DIR)) or not os.path.isfile(fp):
                self.send_error(404)
                return
            with open(fp, "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Cache-Control", "public, max-age=86400")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        else:
            self.send_error(404)

    def do_POST(self):
        p = urlparse(self.path)
        n = int(self.headers.get("Content-Length", "0"))
        data = json.loads(r.decode("utf-8")) if (r := self.rfile.read(n)) else {}
        if p.path == "/api/vote":
            vid = str(data.get("vehicle_id", "")).strip()
            dec = str(data.get("decision", "no")).strip().lower()
            pref = str(data.get("preferred_crop", "")).strip() if dec == "yes" else ""
            with STATE_LOCK:
                DECISIONS[vid] = {
                    "decision": dec,
                    "preferred_crop": pref,
                    "category": str(data.get("category", "")).strip(),
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                }
                flush_decisions()
                payload = build_payload(scope=data.get("scope", "violations_all"), idx=int(data.get("pos", 0)), mode="next_unreviewed")
            self.send_json(payload)
        elif p.path == "/api/calibrate":
            with STATE_LOCK:
                res = calibrate_and_freeze_gate()
            self.send_json(res)
        else:
            self.send_error(404)


def main():
    print("Indexing violation tracks & cached sharpness metrics...")
    build_tracks_index()
    print(f"Loaded {len(TRACKS)} candidate tracks ({sum(1 for t in TRACKS if t['has_violation'])} violation-flagged).")
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"Open in browser: http://{HOST}:{PORT}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nReviewer stopped.")


if __name__ == "__main__":
    main()