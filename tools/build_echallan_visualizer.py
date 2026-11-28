import os
import re
import csv
import html
import pandas as pd

# ==========================================
# CONFIGURATION & PATHS
# ==========================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.normpath(os.path.join(SCRIPT_DIR, "../output"))
CROPPED_PHOTOS_DIR = os.path.join(OUTPUT_DIR, "cropped_photos")
MASTER_CSV = os.path.join(OUTPUT_DIR, "master_violation_log.csv")
DASHBOARD_HTML = os.path.join(OUTPUT_DIR, "echallan_dashboard.html")

MIN_PLATE_CONF = 0.42
MIN_SINGLE_FRAME_CONF = 0.48


def discover_csv(explicit_names, include_keywords=(), exclude_keywords=()):
    """Finds a violation CSV in OUTPUT_DIR by exact candidate name first, then keyword scan."""
    for name in explicit_names:
        p = os.path.join(OUTPUT_DIR, name)
        if os.path.exists(p):
            return p
    if os.path.isdir(OUTPUT_DIR):
        for fn in sorted(os.listdir(OUTPUT_DIR)):
            low = fn.lower()
            if not low.endswith(".csv"):
                continue
            if include_keywords and not any(k in low for k in include_keywords):
                continue
            if exclude_keywords and any(k in low for k in exclude_keywords):
                continue
            return os.path.join(OUTPUT_DIR, fn)
    return None


def norm_id(val):
    """Normalizes track IDs while preserving the video filename prefix so multi-video IDs never collide."""
    s = str(val).strip().replace("\\", "/")
    if "/" in s:
        parts = [p for p in s.split("/") if p]
        id_parts = [p for p in parts if p.lower().startswith("id_")]
        if id_parts:
            s = id_parts[-1]
        elif len(parts) >= 2 and "." in parts[-1]:
            s = parts[-2]
        else:
            s = os.path.splitext(parts[-1])[0]

    s = s.lower().strip()
    if s.startswith("id_"):
        s = s[3:]

    m = re.match(r"^(.*?)(\d+)((?:_[a-z]+)?)$", s)
    if m:
        prefix, num_str, suffix = m.groups()
        return f"{prefix}{int(num_str)}{suffix}"
    return s


def build_folder_index(base_dir):
    """Maps (category, norm_id(folder_name)) -> exact folder path on disk."""
    index = {}
    if not os.path.isdir(base_dir):
        return index
    for cat in sorted(os.listdir(base_dir)):
        cat_dir = os.path.join(base_dir, cat)
        if not os.path.isdir(cat_dir):
            continue
        for folder in sorted(os.listdir(cat_dir)):
            full_path = os.path.join(cat_dir, folder)
            if os.path.isdir(full_path):
                index[(cat, norm_id(folder))] = full_path
    return index


def to_rel_web_path(abs_or_rel_path):
    """Converts any local image path into a browser-safe relative POSIX path from OUTPUT_DIR."""
    if not abs_or_rel_path:
        return ""
    p = str(abs_or_rel_path).strip()
    if not p or p.lower() == "nan":
        return ""
    if not os.path.isabs(p):
        cand1 = os.path.normpath(os.path.join(OUTPUT_DIR, p))
        cand2 = os.path.normpath(os.path.join(SCRIPT_DIR, "..", p))
        if os.path.exists(cand1):
            p = cand1
        elif os.path.exists(cand2):
            p = cand2
    if os.path.exists(p):
        try:
            return os.path.relpath(p, OUTPUT_DIR).replace("\\", "/")
        except ValueError:
            return p.replace("\\", "/")
    return ""


def detect_csv_columns(df, domain_keywords=()):
    cols = list(df.columns)
    lower_map = {c.lower().strip(): c for c in cols}

    id_col = next(
        (lower_map[k] for k in ("track_id", "vehicle_id", "folder", "car_id", "bike_id", "rickshaw_id", "id") if k in lower_map),
        None,
    )
    if id_col is None:
        for c in cols:
            if any(str(s).startswith("id_") for s in df[c].dropna().head(15)):
                id_col = c
                break

    cls_col = next(
        (
            lower_map[k]
            for k in (
                "predicted_class", "helmet_status", "seatbelt_status", "tint_status",
                "tinted_status", "overloading_status", "frame_status", "class_name",
                "class", "status", "prediction", "label", "violation", "result",
            )
            if k in lower_map
        ),
        None,
    )
    if cls_col is None and domain_keywords:
        for c in cols:
            if c == id_col:
                continue
            sample = " ".join(df[c].dropna().astype(str).head(30).tolist()).lower()
            if any(k in sample for k in domain_keywords):
                cls_col = c
                break

    conf_col = next(
        (lower_map[k] for k in ("mean_conf", "confidence", "conf", "score", "prob", "probability") if k in lower_map),
        None,
    )
    img_col = next(
        (lower_map[k] for k in ("annotated_path", "image_path", "crop_path", "frame_path", "file_path", "path") if k in lower_map),
        None,
    )
    confirmed_col = next(
        (lower_map[k] for k in ("track_confirmed_violation", "confirmed_violation", "is_violation", "challan") if k in lower_map),
        None,
    )
    count_col = next(
        (lower_map[k] for k in ("rider_count", "passenger_count", "person_count", "head_count", "count") if k in lower_map),
        None,
    )

    return id_col, cls_col, conf_col, img_col, confirmed_col, count_col


def safe_float(val, default=0.0):
    try:
        return float(val)
    except (ValueError, TypeError):
        return default


def safe_bool(val):
    return str(val).strip().lower() in ("true", "1", "yes", "y")


def find_vehicle_thumbnail(folder_path, csv_img_candidate=""):
    """Finds the best vehicle/annotated crop thumbnail without accidentally picking a plate crop."""
    if csv_img_candidate:
        rel = to_rel_web_path(csv_img_candidate)
        if rel:
            return rel

    if not folder_path or not os.path.isdir(folder_path):
        return ""

    preferred_names = ("BEST_VEHICLE_CROP.jpg", "VEHICLE_CROP.jpg", "BEST.jpg", "vehicle.jpg", "best_crop.jpg")
    for pname in preferred_names:
        p = os.path.join(folder_path, pname)
        if os.path.exists(p):
            return to_rel_web_path(p)

    candidates = []
    for fn in sorted(os.listdir(folder_path)):
        low = fn.lower()
        if not low.endswith((".jpg", ".jpeg", ".png")):
            continue
        if "plate" in low:
            continue
        full_p = os.path.join(folder_path, fn)
        if os.path.isfile(full_p):
            candidates.append((os.path.getsize(full_p), full_p))

    if candidates:
        candidates.sort(key=lambda x: x[0], reverse=True)
        return to_rel_web_path(candidates[0][1])

    return ""


def parse_binary_violations(csv_path, mode):
    """
    Aggregates frame-level helmet, seatbelt, or tinted windshield predictions per track ID.
    Returns dict: vid_norm -> {"raw_id": str, "is_violation": bool, "status": str, "frames": str, "max_conf": float, "sample_img": str}
    """
    results = {}
    if not csv_path or not os.path.exists(csv_path):
        return results

    df = pd.read_csv(csv_path)
    if df.empty:
        return results

    kw_map = {
        "helmet": ("helmet",),
        "seatbelt": ("seatbelt", "belt", "buckled"),
        "tinted": ("tint", "tinted", "clear", "dark"),
    }
    id_col, cls_col, conf_col, img_col, confirmed_col, _ = detect_csv_columns(df, kw_map.get(mode, ()))
    if not id_col or (not cls_col and not confirmed_col):
        print(f"[!] Warning: Could not parse columns in {os.path.basename(csv_path)}: {list(df.columns)}")
        return results

    unique_labels = sorted(df[cls_col].dropna().astype(str).unique().tolist()) if cls_col else ["(bool_confirmed)"]
    print(f"[{mode.upper()}] Loaded {os.path.basename(csv_path)} | labels={unique_labels}")

    for raw_tid, group in df.groupby(id_col):
        raw_tid_str = str(raw_tid).strip()
        vid_norm = norm_id(raw_tid_str)
        pos_viol = 0
        neg_clean = 0
        max_viol_conf = 0.0
        best_img = ""

        has_explicit_bool = bool(confirmed_col) and any(safe_bool(v) for v in group[confirmed_col])

        for _, row in group.iterrows():
            conf = safe_float(row[conf_col], 1.0) if conf_col else 1.0
            img_val = str(row[img_col]).strip() if img_col else ""

            if cls_col:
                lbl_raw = str(row[cls_col]).strip().lower()
                lbl_compact = re.sub(r"[^a-z0-9]", "", lbl_raw)
            else:
                lbl_compact = "violation" if safe_bool(row[confirmed_col]) else "noviolation"

            if lbl_compact in ("noviolation", "none", "nan", "", "unknown", "nodetection"):
                is_viol, is_ok = False, False
            elif mode == "helmet":
                is_viol = any(k in lbl_compact for k in ("nohelmet", "withouthelmet", "notwearinghelmet")) or lbl_compact in ("no", "false", "0")
                is_ok = (not is_viol) and ("helmet" in lbl_compact or lbl_compact in ("yes", "true", "1"))
            elif mode == "seatbelt":
                is_viol = (
                    any(k in lbl_compact for k in ("noseatbelt", "nobelt", "withoutseatbelt", "withoutbelt", "unbuckled", "notbuckled", "notwearing"))
                    or lbl_compact in ("no", "false", "0")
                )
                is_ok = (not is_viol) and (
                    any(k in lbl_compact for k in ("seatbelt", "belt", "buckled"))
                    or lbl_compact in ("yes", "true", "1")
                )
            else:  # tinted
                is_ok = any(k in lbl_compact for k in ("notint", "untinted", "clear", "normal", "transparent", "nontinted")) or lbl_compact in ("no", "false", "0")
                is_viol = (not is_ok) and (
                    any(k in lbl_compact for k in ("tinted", "tint", "dark", "illegal", "black", "violation"))
                    or lbl_compact in ("yes", "true", "1")
                )

            if is_viol:
                pos_viol += 1
                if conf >= max_viol_conf:
                    max_viol_conf = conf
                    if img_val and img_val.lower() != "nan":
                        best_img = img_val
            elif is_ok:
                neg_clean += 1

        total_eval = pos_viol + neg_clean
        is_confirmed = has_explicit_bool or (
            (pos_viol >= 2 and pos_viol >= neg_clean)
            or (total_eval == 1 and pos_viol == 1 and max_viol_conf >= MIN_SINGLE_FRAME_CONF)
        )

        pos_name = {"helmet": "No Helmet", "seatbelt": "No Seatbelt", "tinted": "Tinted Windshield"}[mode]
        status_label = pos_name if is_confirmed else ("Compliant" if neg_clean > 0 else "Unverified")

        prev = results.get(vid_norm)
        if prev is None or (is_confirmed and not prev["is_violation"]) or (max_viol_conf > prev["max_conf"]):
            results[vid_norm] = {
                "raw_id": raw_tid_str,
                "is_violation": is_confirmed,
                "status": status_label,
                "frames": f"{pos_viol}/{max(1, total_eval)} frames",
                "max_conf": max_viol_conf,
                "sample_img": best_img,
            }

    return results


def parse_overloading_violations(csv_path, mode_label="Overloading", default_min_count=3):
    """
    Parses bike or rickshaw overloading CSVs. Uses track_confirmed_violation directly when available,
    otherwise falls back to multi-frame consensus on overloading labels or rider/passenger counts.
    """
    results = {}
    if not csv_path or not os.path.exists(csv_path):
        return results

    df = pd.read_csv(csv_path)
    if df.empty:
        return results

    id_col, cls_col, conf_col, img_col, confirmed_col, count_col = detect_csv_columns(
        df, ("overload", "overloaded", "double", "solo", "violation")
    )
    if not id_col:
        print(f"[!] Warning: Could not find ID column in {os.path.basename(csv_path)}: {list(df.columns)}")
        return results

    print(f"[{mode_label.upper()}] Loaded {os.path.basename(csv_path)} | id='{id_col}', confirmed='{confirmed_col}', count='{count_col}'")

    for raw_tid, group in df.groupby(id_col):
        raw_tid_str = str(raw_tid).strip()
        vid_norm = norm_id(raw_tid_str)

        has_explicit_bool = bool(confirmed_col) and any(safe_bool(v) for v in group[confirmed_col])
        viol_frames = 0
        total_frames = len(group)
        max_conf = 0.0
        best_img = ""
        peak_count = 0

        for _, row in group.iterrows():
            conf = safe_float(row[conf_col], 1.0) if conf_col else 1.0
            img_val = str(row[img_col]).strip() if img_col else ""
            cnt = int(safe_float(row[count_col], 0)) if count_col else 0
            peak_count = max(peak_count, cnt)

            frame_viol = False
            if cls_col:
                lbl_compact = re.sub(r"[^a-z0-9]", "", str(row[cls_col]).strip().lower())
                if any(k in lbl_compact for k in ("overloading", "overloaded", "violation", "excess")) and "no" not in lbl_compact:
                    frame_viol = True
            if count_col and cnt >= default_min_count:
                frame_viol = True

            if frame_viol:
                viol_frames += 1
                if conf >= max_conf:
                    max_conf = conf
                    if img_val and img_val.lower() != "nan":
                        best_img = img_val
            elif not best_img and img_val and img_val.lower() != "nan":
                best_img = img_val

        is_confirmed = has_explicit_bool or (
            (total_frames >= 4 and viol_frames >= 3 and (viol_frames / float(total_frames)) >= 0.35)
            or (2 <= total_frames <= 3 and viol_frames >= 2)
            or (total_frames == 1 and viol_frames == 1 and max_conf >= 0.55)
        )

        if "track_violation_frames" in df.columns and "track_total_frames" in df.columns:
            vf = int(safe_float(group["track_violation_frames"].iloc[0], viol_frames))
            tf = int(safe_float(group["track_total_frames"].iloc[0], total_frames))
            frames_str = f"{vf}/{max(1, tf)} frames"
        else:
            frames_str = f"{viol_frames}/{max(1, total_frames)} frames"

        if peak_count > 0:
            frames_str += f" (max {peak_count})"

        results[vid_norm] = {
            "raw_id": raw_tid_str,
            "is_violation": is_confirmed,
            "status": mode_label if is_confirmed else "Normal",
            "frames": frames_str,
            "max_conf": max_conf,
            "sample_img": best_img,
        }

    return results


def resolve_plate_info(plate_map, categories, vid_norm, fallback_vid, folder_index):
    """Returns plate metadata dict if a readable plate exists, else a non-blocking placeholder dict."""
    for cat in categories:
        if (cat, vid_norm) in plate_map:
            pinfo = plate_map[(cat, vid_norm)]
            f_path = folder_index.get((cat, vid_norm), "")
            plate_rel = to_rel_web_path(pinfo["plate_img"]) or to_rel_web_path(os.path.join(f_path, "BEST_PLATE_CROP.jpg"))
            return {
                "has_plate": True,
                "vid_raw": pinfo["vid_raw"],
                "category": cat,
                "plate": pinfo["plate"],
                "conf": f"{pinfo['conf']:.2f}",
                "plate_img": plate_rel,
                "folder_path": f_path,
            }

    f_path = ""
    matched_cat = categories[0]
    for cat in categories:
        if (cat, vid_norm) in folder_index:
            f_path = folder_index[(cat, vid_norm)]
            matched_cat = cat
            break

    raw_folder_name = os.path.basename(f_path) if f_path else fallback_vid
    plate_rel = to_rel_web_path(os.path.join(f_path, "BEST_PLATE_CROP.jpg")) if f_path else ""
    return {
        "has_plate": False,
        "vid_raw": raw_folder_name,
        "category": matched_cat,
        "plate": "NO READABLE PLATE",
        "conf": "N/A",
        "plate_img": plate_rel,
        "folder_path": f_path,
    }


def main():
    if not os.path.exists(MASTER_CSV):
        print(f"ERROR: Master log not found at {MASTER_CSV}")
        return

    folder_index = build_folder_index(CROPPED_PHOTOS_DIR)

    # 1. Load OCR plate reads keyed by (Category, video-qualified norm_id)
    plate_map = {}
    raw_rows = []
    with open(MASTER_CSV, mode="r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [
            "Vehicle_ID", "Category", "Plate_Number", "Plate_Confidence",
            "Helmet_Status", "Seatbelt_Status", "Phone_Status", "Plate_Image_Path"
        ])
        for extra_col in ("Overloading_Status", "Tinted_Status"):
            if extra_col not in fieldnames:
                fieldnames.append(extra_col)

        for row in reader:
            raw_rows.append(row)
            cat = str(row.get("Category", "")).strip()
            vid_raw = str(row.get("Vehicle_ID", "")).strip()
            vid_norm = norm_id(vid_raw)
            plate = str(row.get("Plate_Number", "")).strip()
            conf = safe_float(row.get("Plate_Confidence", 0.0), 0.0)
            p_img = str(row.get("Plate_Image_Path", "")).strip()

            if plate and plate.lower() not in ("unknown", "none", "nan") and conf >= MIN_PLATE_CONF:
                existing = plate_map.get((cat, vid_norm))
                if existing is None or conf > existing["conf"]:
                    plate_map[(cat, vid_norm)] = {
                        "vid_raw": vid_raw,
                        "category": cat,
                        "plate": plate,
                        "conf": conf,
                        "plate_img": p_img,
                    }

    # 2. Discover and parse all 5 violation CSVs
    helmet_csv = discover_csv(["helmet_results.csv", "helmet_violations.csv"], include_keywords=("helmet",))
    seatbelt_csv = discover_csv(["seatbelt_results.csv", "seatbelt_violations.csv"], include_keywords=("seatbelt", "belt"))
    bike_overload_csv = discover_csv(
        ["overloading_results.csv", "bike_overloading_results.csv"],
        include_keywords=("overload",),
        exclude_keywords=("rickshaw",),
    )
    rickshaw_overload_csv = discover_csv(
        ["rickshaw_overloading_results.csv", "rickshaw_results.csv", "auto_rickshaw_overloading.csv"],
        include_keywords=("rickshaw",),
    )
    tinted_csv = discover_csv(
        ["tinted_results.csv", "tint_results.csv", "tinted_windshield_results.csv", "window_tint_results.csv"],
        include_keywords=("tint",),
    )

    helmet_results = parse_binary_violations(helmet_csv, mode="helmet")
    seatbelt_results = parse_binary_violations(seatbelt_csv, mode="seatbelt")
    tinted_results = parse_binary_violations(tinted_csv, mode="tinted")
    bike_overload_results = parse_overloading_violations(bike_overload_csv, mode_label="Bike Overloading", default_min_count=3)
    rickshaw_overload_results = parse_overloading_violations(rickshaw_overload_csv, mode_label="Rickshaw Overloading", default_min_count=4)

    # 3. Synchronize violation statuses back into master_violation_log.csv
    for row in raw_rows:
        cat = str(row.get("Category", "")).strip()
        vn = norm_id(row.get("Vehicle_ID", ""))
        if cat == "Cars":
            sb = seatbelt_results.get(vn)
            tn = tinted_results.get(vn)
            row["Seatbelt_Status"] = sb["status"] if sb else "Checked"
            row["Tinted_Status"] = tn["status"] if tn else "Checked"
            row["Helmet_Status"] = "N/A"
            row["Overloading_Status"] = "N/A"
        elif cat in ("Rickshaws", "Auto_Rickshaws"):
            rk = rickshaw_overload_results.get(vn)
            row["Overloading_Status"] = rk["status"] if rk else "Checked"
            row["Helmet_Status"] = "N/A"
            row["Seatbelt_Status"] = "N/A"
            row["Tinted_Status"] = "N/A"
        else:
            hm = helmet_results.get(vn)
            ov = bike_overload_results.get(vn)
            row["Helmet_Status"] = hm["status"] if hm else "Checked"
            row["Overloading_Status"] = ov["status"] if ov else "Checked"
            row["Seatbelt_Status"] = "N/A"
            row["Tinted_Status"] = "N/A"

    with open(MASTER_CSV, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(raw_rows)

    # 4. Build consolidated e-Challan records
    challans = []
    skipped_unreadable_cars = 0
    skipped_unreadable_bikes = 0

    # A) STRICT PLATE-REQUIRED: Cars Seatbelt
    for vn, sb in sorted(seatbelt_results.items()):
        if not sb["is_violation"]:
            continue
        pinfo = plate_map.get(("Cars", vn))
        if not pinfo:
            skipped_unreadable_cars += 1
            continue
        f_path = folder_index.get(("Cars", vn), "")
        veh_rel = find_vehicle_thumbnail(f_path, sb["sample_img"])
        plate_rel = to_rel_web_path(pinfo["plate_img"]) or to_rel_web_path(os.path.join(f_path, "BEST_PLATE_CROP.jpg"))
        challans.append({
            "vid": pinfo["vid_raw"],
            "filter_key": "SEATBELT",
            "badge_cls": "badge-seatbelt",
            "violation": "No Seatbelt (Car)",
            "plate": pinfo["plate"],
            "has_plate": True,
            "conf": f"{pinfo['conf']:.2f}",
            "evidence": sb["frames"],
            "veh_img": veh_rel,
            "plate_img": plate_rel,
        })

    # B) STRICT PLATE-REQUIRED: Bikes Helmet
    bike_categories = [c for c in ("Bikes_Motorcycles", "Rickshaws", "Auto_Rickshaws") if os.path.isdir(os.path.join(CROPPED_PHOTOS_DIR, c))]
    if not bike_categories:
        bike_categories = ["Bikes_Motorcycles"]

    for vn, hm in sorted(helmet_results.items()):
        if not hm["is_violation"]:
            continue
        matched_cat = None
        pinfo = None
        for bcat in bike_categories:
            if (bcat, vn) in plate_map:
                matched_cat = bcat
                pinfo = plate_map[(bcat, vn)]
                break
        if not pinfo:
            skipped_unreadable_bikes += 1
            continue
        f_path = folder_index.get((matched_cat, vn), "")
        veh_rel = find_vehicle_thumbnail(f_path, hm["sample_img"])
        plate_rel = to_rel_web_path(pinfo["plate_img"]) or to_rel_web_path(os.path.join(f_path, "BEST_PLATE_CROP.jpg"))
        challans.append({
            "vid": pinfo["vid_raw"],
            "filter_key": "HELMET",
            "badge_cls": "badge-helmet",
            "violation": "No Helmet (Bike)",
            "plate": pinfo["plate"],
            "has_plate": True,
            "conf": f"{pinfo['conf']:.2f}",
            "evidence": hm["frames"],
            "veh_img": veh_rel,
            "plate_img": plate_rel,
        })

    # C) PLATE-OPTIONAL: Cars Tinted Windshield
    for vn, tn in sorted(tinted_results.items()):
        if not tn["is_violation"]:
            continue
        pinfo = resolve_plate_info(plate_map, ["Cars"], vn, tn["raw_id"], folder_index)
        veh_rel = find_vehicle_thumbnail(pinfo["folder_path"], tn["sample_img"])
        challans.append({
            "vid": pinfo["vid_raw"],
            "filter_key": "TINTED",
            "badge_cls": "badge-tinted",
            "violation": "Tinted Windshield (Car)",
            "plate": pinfo["plate"],
            "has_plate": pinfo["has_plate"],
            "conf": pinfo["conf"],
            "evidence": tn["frames"],
            "veh_img": veh_rel,
            "plate_img": pinfo["plate_img"],
        })

    # D) PLATE-OPTIONAL: Bike Overloading
    for vn, ov in sorted(bike_overload_results.items()):
        if not ov["is_violation"]:
            continue
        pinfo = resolve_plate_info(plate_map, ["Bikes_Motorcycles"], vn, ov["raw_id"], folder_index)
        veh_rel = find_vehicle_thumbnail(pinfo["folder_path"], ov["sample_img"])
        challans.append({
            "vid": pinfo["vid_raw"],
            "filter_key": "BIKE_OVERLOAD",
            "badge_cls": "badge-overload",
            "violation": "Bike Overloading (3+ Riders)",
            "plate": pinfo["plate"],
            "has_plate": pinfo["has_plate"],
            "conf": pinfo["conf"],
            "evidence": ov["frames"],
            "veh_img": veh_rel,
            "plate_img": pinfo["plate_img"],
        })

    # E) PLATE-OPTIONAL: Rickshaw Overloading
    for vn, rk in sorted(rickshaw_overload_results.items()):
        if not rk["is_violation"]:
            continue
        pinfo = resolve_plate_info(plate_map, ["Rickshaws", "Auto_Rickshaws", "Bikes_Motorcycles"], vn, rk["raw_id"], folder_index)
        veh_rel = find_vehicle_thumbnail(pinfo["folder_path"], rk["sample_img"])
        challans.append({
            "vid": pinfo["vid_raw"],
            "filter_key": "RICKSHAW_OVERLOAD",
            "badge_cls": "badge-rickshaw",
            "violation": "Rickshaw Overloading",
            "plate": pinfo["plate"],
            "has_plate": pinfo["has_plate"],
            "conf": pinfo["conf"],
            "evidence": rk["frames"],
            "veh_img": veh_rel,
            "plate_img": pinfo["plate_img"],
        })

    cnt_sb = sum(1 for c in challans if c["filter_key"] == "SEATBELT")
    cnt_hm = sum(1 for c in challans if c["filter_key"] == "HELMET")
    cnt_tn = sum(1 for c in challans if c["filter_key"] == "TINTED")
    cnt_bo = sum(1 for c in challans if c["filter_key"] == "BIKE_OVERLOAD")
    cnt_rk = sum(1 for c in challans if c["filter_key"] == "RICKSHAW_OVERLOAD")

    tn_with_plate = sum(1 for c in challans if c["filter_key"] == "TINTED" and c["has_plate"])
    bo_with_plate = sum(1 for c in challans if c["filter_key"] == "BIKE_OVERLOAD" and c["has_plate"])
    rk_with_plate = sum(1 for c in challans if c["filter_key"] == "RICKSHAW_OVERLOAD" and c["has_plate"])

    # 5. Render interactive HTML E-Challan Audit Hub
    cards_html = []
    for idx, ch in enumerate(challans, 1):
        veh_tag = f'<img src="{html.escape(ch["veh_img"])}" alt="Vehicle">' if ch["veh_img"] else '<div class="no-img">No Vehicle Crop</div>'
        plate_tag = f'<img src="{html.escape(ch["plate_img"])}" alt="Plate">' if ch["plate_img"] else '<div class="no-img">No Plate Crop</div>'
        banner_cls = "plate-banner" if ch["has_plate"] else "plate-banner plate-missing"
        plate_caption = f"Plate Crop (Conf: {ch['conf']})" if ch["has_plate"] else "Plate Optional (Unreadable / Absent)"

        cards_html.append(f"""
        <div class="card" data-fkey="{html.escape(ch['filter_key'])}" data-search="{html.escape((ch['plate'] + ' ' + ch['vid'] + ' ' + ch['violation']).lower())}">
          <div class="card-head">
            <span class="pill {ch['badge_cls']}">{html.escape(ch['violation'])}</span>
            <span class="idx">#{idx}</span>
          </div>
          <div class="media-row">
            <div class="media-box">{veh_tag}<span>Evidence ({html.escape(ch['evidence'])})</span></div>
            <div class="media-box">{plate_tag}<span>{html.escape(plate_caption)}</span></div>
          </div>
          <div class="{banner_cls}">{html.escape(ch['plate'])}</div>
          <div class="vid-sub">{html.escape(ch['vid'])}</div>
        </div>
        """)

    page_html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Karachi Traffic Violation E-Challan Audit Hub</title>
  <style>
    body {{ font-family: system-ui, -apple-system, sans-serif; background: #0b1120; color: #f1f5f9; margin: 0; padding: 24px; }}
    .container {{ max-width: 1420px; margin: 0 auto; }}
    h1 {{ margin: 0 0 18px 0; font-size: 24px; }}
    .stats {{ display: flex; flex-wrap: wrap; gap: 14px; margin-bottom: 20px; }}
    .stat {{ background: #1e293b; padding: 14px 18px; border-radius: 12px; min-width: 170px; border: 1px solid #334155; }}
    .stat .num {{ font-size: 26px; font-weight: 800; color: #38bdf8; }}
    .stat .lbl {{ font-size: 12px; color: #94a3b8; margin-top: 2px; }}
    .controls {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 22px; align-items: center; }}
    .btn {{ background: #1e293b; color: #e2e8f0; border: 1px solid #334155; padding: 8px 14px; border-radius: 8px; cursor: pointer; font-weight: 600; font-size: 13px; }}
    .btn.active {{ background: #0284c7; border-color: #38bdf8; color: #fff; }}
    input[type=search] {{ background: #1e293b; color: #fff; border: 1px solid #334155; padding: 8px 14px; border-radius: 8px; width: 250px; font-size: 14px; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(330px, 1fr)); gap: 18px; }}
    .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 14px; padding: 14px; display: flex; flex-direction: column; gap: 10px; }}
    .card-head {{ display: flex; justify-content: space-between; align-items: center; }}
    .pill {{ padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 700; }}
    .badge-seatbelt {{ background: #7f1d1d; color: #fecaca; }}
    .badge-helmet {{ background: #78350f; color: #fde68a; }}
    .badge-tinted {{ background: #312e81; color: #c7d2fe; }}
    .badge-overload {{ background: #831843; color: #fbcfe8; }}
    .badge-rickshaw {{ background: #065f46; color: #a7f3d0; }}
    .idx {{ color: #64748b; font-size: 13px; font-weight: 700; }}
    .media-row {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }}
    .media-box {{ background: #020617; border-radius: 8px; padding: 6px; text-align: center; }}
    .media-box img {{ width: 100%; height: 120px; object-fit: contain; display: block; border-radius: 4px; }}
    .media-box span {{ display: block; font-size: 11px; color: #94a3b8; margin-top: 4px; }}
    .no-img {{ height: 120px; display: flex; align-items: center; justify-content: center; color: #475569; font-size: 12px; }}
    .plate-banner {{ background: #0f172a; border: 1px solid #38bdf8; color: #38bdf8; font-size: 20px; font-weight: 800; letter-spacing: 2px; text-align: center; padding: 8px; border-radius: 8px; }}
    .plate-banner.plate-missing {{ border-color: #475569; color: #94a3b8; font-size: 14px; letter-spacing: 1px; }}
    .vid-sub {{ font-size: 11px; color: #64748b; text-align: center; word-break: break-all; }}
  </style>
  <script>
    let activeFilter = 'ALL';
    function setFilter(fkey, btn) {{
      activeFilter = fkey;
      document.querySelectorAll('.btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      applyFilters();
    }}
    function applyFilters() {{
      const q = document.getElementById('searchBox').value.trim().toLowerCase();
      document.querySelectorAll('.card').forEach(card => {{
        const fk = card.getAttribute('data-fkey');
        const s = card.getAttribute('data-search');
        const catOk = (activeFilter === 'ALL') || (fk === activeFilter);
        const qOk = !q || s.includes(q);
        card.style.display = (catOk && qOk) ? 'flex' : 'none';
      }});
    }}
  </script>
</head>
<body>
<div class="container">
  <h1>Karachi E-Challan Violation Audit Hub</h1>
  <div class="stats">
    <div class="stat"><div class="num">{len(challans)}</div><div class="lbl">Total Active Challans</div></div>
    <div class="stat"><div class="num">{cnt_sb}</div><div class="lbl">Cars Seatbelt (Plate Req)</div></div>
    <div class="stat"><div class="num">{cnt_hm}</div><div class="lbl">Bikes Helmet (Plate Req)</div></div>
    <div class="stat"><div class="num">{cnt_tn}</div><div class="lbl">Cars Tinted ({tn_with_plate} w/ Plate)</div></div>
    <div class="stat"><div class="num">{cnt_bo}</div><div class="lbl">Bike Overloading ({bo_with_plate} w/ Plate)</div></div>
    <div class="stat"><div class="num">{cnt_rk}</div><div class="lbl">Rickshaw Overloading ({rk_with_plate} w/ Plate)</div></div>
  </div>
  <div class="controls">
    <button class="btn active" onclick="setFilter('ALL', this)">All ({len(challans)})</button>
    <button class="btn" onclick="setFilter('SEATBELT', this)">Seatbelt ({cnt_sb})</button>
    <button class="btn" onclick="setFilter('HELMET', this)">Helmet ({cnt_hm})</button>
    <button class="btn" onclick="setFilter('TINTED', this)">Tinted ({cnt_tn})</button>
    <button class="btn" onclick="setFilter('BIKE_OVERLOAD', this)">Bike Overloading ({cnt_bo})</button>
    <button class="btn" onclick="setFilter('RICKSHAW_OVERLOAD', this)">Rickshaw Overloading ({cnt_rk})</button>
    <input id="searchBox" type="search" placeholder="Search plate, track ID, or violation..." oninput="applyFilters()">
  </div>
  <div class="grid">
    {''.join(cards_html)}
  </div>
</div>
</body>
</html>
"""

    with open(DASHBOARD_HTML, mode="w", encoding="utf-8") as out_f:
        out_f.write(page_html)

    print("=" * 64)
    print(f"E-CHALLAN DASHBOARD GENERATED: {DASHBOARD_HTML}")
    print(f"Total Active Challans     : {len(challans)}")
    print(f"  - Seatbelt (Cars)       : {cnt_sb} (held back unreadable: {skipped_unreadable_cars})")
    print(f"  - Helmet (Bikes)        : {cnt_hm} (held back unreadable: {skipped_unreadable_bikes})")
    print(f"  - Tinted Windshield     : {cnt_tn} ({tn_with_plate} with plate, {cnt_tn - tn_with_plate} without)")
    print(f"  - Bike Overloading      : {cnt_bo} ({bo_with_plate} with plate, {cnt_bo - bo_with_plate} without)")
    print(f"  - Rickshaw Overloading  : {cnt_rk} ({rk_with_plate} with plate, {cnt_rk - rk_with_plate} without)")
    print("=" * 64)


if __name__ == "__main__":
    main()