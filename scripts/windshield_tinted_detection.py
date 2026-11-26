import os
import sys
import csv
import shutil
import cv2
import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.normpath(os.path.join(SCRIPT_DIR, ".."))

# -------------------------
# PATHS (Reads cached boxes from seatbelt_results.csv — ZERO YOLO models loaded)
# -------------------------
SEATBELT_CSV_PATH = os.path.join(PROJECT_ROOT, "output", "seatbelt_results.csv")
WS_METADATA_FALLBACK = os.path.join(PROJECT_ROOT, "output", "windshield_crops", "windshield_metadata.csv")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output", "tinted_windshield_results")
CSV_PATH = os.path.join(PROJECT_ROOT, "output", "tinted_windshield_results.csv")

# =========================================================
# TINT & TEMPORAL CONSISTENCY KNOBS (~2 second runtime)
# =========================================================
CLEAN_OUTPUT_BEFORE_RUN = True
MIN_WS_WIDTH_PX = 130
MIN_WS_HEIGHT_PX = 55

# Inner glass ROI margins (keeps lower dashboard, tissue boxes & steering wheel hands inside ROI)
INNER_MARGIN_X = 0.14
INNER_MARGIN_TOP = 0.15
INNER_MARGIN_BOTTOM = 0.15
CORE_EXTRA_X = 0.06
CORE_EXTRA_Y = 0.04

# Specular sky-glare filter
GLARE_V_THRES = 230
GLARE_S_THRES = 45
MAX_GLARE_RATIO = 0.45

# Hard transparency vetoes (zeroes tint_score immediately when cabin details resolve in light)
OCCUPANT_HARD_VETO_CONF = 0.25        # Cached seatbelt/occupant box >= 0.25 proves see-through glass
SKIN_RATIO_VETO_THRES = 0.014         # >= 1.4% warm skin pixels (hands/face) hard-vetoes tint
INTERIOR_OBJ_DELTA_V = 24.0           # Pixels >= median + 24 V indicate visible cabin objects in shadow
INTERIOR_OBJ_VETO_RATIO = 0.014       # >= 1.4% crisp core pixels hard-vetoes tint
INTERIOR_OBJ_MIN_EDGE_P90 = 28.0

# Frame & Track-Level Consensus Thresholds
TINT_SCORE_THRESHOLD = 0.65           # Per-frame score threshold for a dark-tint candidate frame
MIN_VIOLATION_FRAMES = 2              # Minimum candidate frames required in a multi-frame track
SINGLE_FRAME_MIN_SCORE = 0.74         # Single-frame track override threshold
TRACK_MEAN_MIN_SCORE = 0.55           # Mean tint_score across ALL valid (non-glare) frames must be >= 0.55
MAX_ZERO_SCORE_RATIO = 0.20           # Rejects tracks where >20% of valid frames drop to <= 0.05 in light


def load_cached_frame_inputs():
    """
    Loads cached windshield bounding boxes and occupant visibility flags from
    seatbelt_results.csv (with fallback to windshield_metadata.csv).
    """
    if os.path.exists(SEATBELT_CSV_PATH):
        df = pd.read_csv(SEATBELT_CSV_PATH)
        grouped = {}
        for _, row in df.iterrows():
            vid = str(row["vehicle_id"]).strip()
            fname = str(row["filename"]).strip()
            src_path = str(row["source_path"]).strip()
            if pd.isna(row["ws_x1"]) or pd.isna(row["ws_y1"]):
                continue

            key = (vid, fname)
            occ_vis = bool(row["occupant_visible"]) if "occupant_visible" in df.columns else False
            occ_conf = float(row["max_occ_conf"]) if "max_occ_conf" in df.columns and not pd.isna(row["max_occ_conf"]) else 0.0
            ws_conf = float(row["ws_conf"]) if "ws_conf" in df.columns and not pd.isna(row["ws_conf"]) else 0.0

            if key not in grouped:
                grouped[key] = {
                    "vehicle_id": vid,
                    "filename": fname,
                    "source_path": src_path,
                    "ws_box": (int(row["ws_x1"]), int(row["ws_y1"]), int(row["ws_x2"]), int(row["ws_y2"])),
                    "ws_conf": ws_conf,
                    "occupant_visible": occ_vis,
                    "max_occ_conf": occ_conf,
                }
            else:
                grouped[key]["occupant_visible"] = grouped[key]["occupant_visible"] or occ_vis
                grouped[key]["max_occ_conf"] = max(grouped[key]["max_occ_conf"], occ_conf)

        print(f"Loaded {len(grouped)} cached front-car frames from {SEATBELT_CSV_PATH}")
        return list(grouped.values())

    if os.path.exists(WS_METADATA_FALLBACK):
        df = pd.read_csv(WS_METADATA_FALLBACK)
        df = df[(df["category"] == "Cars") & (df["status"] == "detected")]
        items = []
        for _, row in df.iterrows():
            items.append({
                "vehicle_id": str(row["vehicle_id"]).strip(),
                "filename": str(row["source_filename"]).strip(),
                "source_path": str(row["source_path"]).strip(),
                "ws_box": (int(row["ws_x1"]), int(row["ws_y1"]), int(row["ws_x2"]), int(row["ws_y2"])),
                "ws_conf": float(row["confidence"]),
                "occupant_visible": False,
                "max_occ_conf": 0.0,
            })
        print(f"Loaded {len(items)} cached frames from fallback {WS_METADATA_FALLBACK}")
        return items

    print("Error: No cached windshield data found. Run windsheild_extractor.py and seatbelt_detection.py first.")
    sys.exit(1)


def detect_skin_transmission(inner_bgr, valid_mask):
    ycrcb = cv2.cvtColor(inner_bgr, cv2.COLOR_BGR2YCrCb)
    y_c, cr_c, cb_c = ycrcb[:, :, 0], ycrcb[:, :, 1], ycrcb[:, :, 2]
    skin_mask = (
        valid_mask
        & (y_c >= 48)
        & (y_c <= 225)
        & (cr_c >= 134)
        & (cr_c <= 173)
        & (cb_c >= 78)
        & (cb_c <= 126)
    )
    return float(np.sum(skin_mask)) / float(max(1, int(np.sum(valid_mask))))


def analyze_windshield_optics(img_bgr, ws_box, occupant_visible, max_occ_conf):
    h, w = img_bgr.shape[:2]
    wx1, wy1, wx2, wy2 = ws_box
    ws_w, ws_h = wx2 - wx1, wy2 - wy1

    mx = int(ws_w * INNER_MARGIN_X)
    my_top = int(ws_h * INNER_MARGIN_TOP)
    my_bot = int(ws_h * INNER_MARGIN_BOTTOM)
    ix1, iy1 = max(0, wx1 + mx), max(0, wy1 + my_top)
    ix2, iy2 = min(w, wx2 - mx), min(h, wy2 - my_bot)

    if ix2 <= ix1 + 10 or iy2 <= iy1 + 10:
        return None

    inner_bgr = img_bgr[iy1:iy2, ix1:ix2]
    inner_hsv = cv2.cvtColor(inner_bgr, cv2.COLOR_BGR2HSV)
    inner_gray = cv2.cvtColor(inner_bgr, cv2.COLOR_BGR2GRAY)

    # Specular sky-glare check
    v_chan, s_chan = inner_hsv[:, :, 2], inner_hsv[:, :, 1]
    glare_mask = (v_chan >= GLARE_V_THRES) & (s_chan <= GLARE_S_THRES)
    glare_ratio = float(np.mean(glare_mask))
    valid_mask = ~glare_mask

    if glare_ratio > MAX_GLARE_RATIO or np.sum(valid_mask) < 40:
        return {
            "status": "glare_occluded",
            "inner_box": (ix1, iy1, ix2, iy2),
            "glare_ratio": round(glare_ratio, 3),
            "glass_v": 0.0,
            "hood_v": 0.0,
            "lum_ratio": 0.0,
            "edge_energy": 0.0,
            "edge_p90": 0.0,
            "dyn_range": 0.0,
            "skin_ratio": 0.0,
            "interior_obj_ratio": 0.0,
            "veto_reason": "glare",
            "raw_score": 0.0,
            "tint_score": 0.0,
            "is_tinted": False,
        }

    valid_v = v_chan[valid_mask]
    glass_v = float(np.median(valid_v))
    glass_p97_v = float(np.percentile(valid_v, 97))
    dyn_range = max(0.0, glass_p97_v - glass_v)
    skin_ratio = detect_skin_transmission(inner_bgr, valid_mask)

    # Core ROI inset slightly to skip corner registration stickers while retaining lower dash items
    in_h, in_w = v_chan.shape
    cx1, cy1 = int(in_w * CORE_EXTRA_X), int(in_h * CORE_EXTRA_Y)
    cx2 = max(cx1 + 6, int(in_w * (1.0 - CORE_EXTRA_X)))
    cy2 = max(cy1 + 6, int(in_h * (1.0 - CORE_EXTRA_Y)))

    core_v = v_chan[cy1:cy2, cx1:cx2]
    core_valid = valid_mask[cy1:cy2, cx1:cx2]
    bright_obj_mask = core_valid & (core_v >= (glass_v + INTERIOR_OBJ_DELTA_V))
    interior_obj_ratio = float(np.sum(bright_obj_mask)) / float(max(1, int(np.sum(core_valid))))

    # Exterior hood exposure reference
    hy1 = min(h - 1, wy2 + max(2, int(ws_h * 0.04)))
    hy2 = min(h, wy2 + max(12, int(ws_h * 0.28)))
    hx1 = max(0, wx1 + int(ws_w * 0.15))
    hx2 = min(w, wx2 - int(ws_w * 0.15))
    if hy2 > hy1 + 4 and hx2 > hx1 + 8:
        hood_v = float(np.median(cv2.cvtColor(img_bgr[hy1:hy2, hx1:hx2], cv2.COLOR_BGR2HSV)[:, :, 2]))
    else:
        hood_v = glass_v
    lum_ratio = glass_v / max(hood_v, 45.0)

    # Edge sharpness
    sobel_x = cv2.Sobel(inner_gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(inner_gray, cv2.CV_64F, 0, 1, ksize=3)
    grad_mag = np.hypot(sobel_x, sobel_y)
    valid_grad = grad_mag[valid_mask]
    edge_energy = float(np.mean(valid_grad))
    edge_p90 = float(np.percentile(valid_grad, 90))

    # Composite sub-scores
    upper_crush_score = float(np.clip((112.0 - glass_p97_v) / 48.0, 0.0, 1.0))
    flat_range_score = float(np.clip((45.0 - dyn_range) / 28.0, 0.0, 1.0))
    abs_dark_score = float(np.clip((78.0 - glass_v) / 42.0, 0.0, 1.0))
    rel_dark_score = float(np.clip((0.40 - lum_ratio) / 0.20, 0.0, 1.0))
    darkness_score = 0.55 * abs_dark_score + 0.45 * rel_dark_score
    flat_edge_score = float(np.clip((42.0 - edge_p90) / 24.0, 0.0, 1.0))

    raw_score = (
        0.34 * upper_crush_score
        + 0.28 * flat_range_score
        + 0.22 * darkness_score
        + 0.16 * flat_edge_score
    )

    # Hard Transparency Vetoes
    veto_reason = "none"
    if occupant_visible and max_occ_conf >= OCCUPANT_HARD_VETO_CONF:
        tint_score = 0.0
        veto_reason = f"occ_hard({max_occ_conf:.2f})"
    elif interior_obj_ratio >= INTERIOR_OBJ_VETO_RATIO and edge_p90 >= INTERIOR_OBJ_MIN_EDGE_P90:
        tint_score = 0.0
        veto_reason = f"cabin_obj({interior_obj_ratio*100:.1f}%)"
    elif skin_ratio >= SKIN_RATIO_VETO_THRES:
        tint_score = 0.0
        veto_reason = f"skin({skin_ratio*100:.1f}%)"
    else:
        tint_score = raw_score

    is_tinted = tint_score >= TINT_SCORE_THRESHOLD
    status = "tinted_violation" if is_tinted else "clear_glass"

    return {
        "status": status,
        "inner_box": (ix1, iy1, ix2, iy2),
        "glare_ratio": round(glare_ratio, 3),
        "glass_v": round(glass_v, 1),
        "hood_v": round(hood_v, 1),
        "lum_ratio": round(lum_ratio, 3),
        "edge_energy": round(edge_energy, 1),
        "edge_p90": round(edge_p90, 1),
        "dyn_range": round(dyn_range, 1),
        "skin_ratio": round(skin_ratio, 4),
        "interior_obj_ratio": round(interior_obj_ratio, 4),
        "veto_reason": veto_reason,
        "raw_score": round(raw_score, 3),
        "tint_score": round(tint_score, 3),
        "is_tinted": is_tinted,
    }


def draw_tint_overlay(img, ws_box, optics, occupant_visible, max_occ_conf):
    annotated = img.copy()
    h, w = annotated.shape[:2]
    wx1, wy1, wx2, wy2 = ws_box
    ix1, iy1, ix2, iy2 = optics["inner_box"]

    if optics["status"] == "tinted_violation":
        box_color = (0, 0, 255)
        banner_bg = (0, 0, 195)
        banner_txt = f"TINTED WINDSHIELD VIOLATION (Score: {optics['tint_score']:.2f})"
    elif optics["status"] == "glare_occluded":
        box_color = (0, 200, 255)
        banner_bg = (140, 100, 10)
        banner_txt = f"SKIPPED: HEAVY SKY GLARE ({optics['glare_ratio']*100:.0f}%)"
    else:
        box_color = (0, 220, 0)
        banner_bg = (25, 135, 45)
        veto_tag = f" | Veto:{optics['veto_reason']}" if optics["veto_reason"] != "none" else ""
        banner_txt = f"CLEAR WINDSHIELD (Score: {optics['tint_score']:.2f}{veto_tag})"

    cv2.rectangle(annotated, (wx1, wy1), (wx2, wy2), box_color, 2)
    cv2.rectangle(annotated, (ix1, iy1), (ix2, iy2), (255, 220, 0), 1)
    cv2.rectangle(annotated, (0, 0), (w, 34), banner_bg, -1)
    cv2.putText(annotated, banner_txt, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2)

    occ_str = f"{max_occ_conf:.2f}" if occupant_visible else "NO"
    telemetry = (
        f"V:{optics['glass_v']:.0f} R:{optics['lum_ratio']:.2f} | DynP97:{optics['dyn_range']:.0f} | "
        f"Obj:{optics['interior_obj_ratio']*100:.1f}% | Occ:{occ_str}"
    )
    cv2.rectangle(annotated, (0, max(34, h - 26)), (w, h), (20, 20, 20), -1)
    cv2.putText(annotated, telemetry, (8, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (210, 240, 210), 1)
    return annotated


def main():
    cached_items = load_cached_frame_inputs()

    if CLEAN_OUTPUT_BEFORE_RUN and os.path.exists(OUTPUT_DIR):
        try:
            shutil.rmtree(OUTPUT_DIR)
        except PermissionError as e:
            print(f"Warning: Could not clean {OUTPUT_DIR} ({e}); overwriting in place.")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    by_vehicle = {}
    for item in cached_items:
        by_vehicle.setdefault(item["vehicle_id"], []).append(item)

    all_records = []
    vehicle_diag = []
    light_suppressed_cars = []

    for id_folder in sorted(by_vehicle.keys()):
        out_dir = os.path.join(OUTPUT_DIR, id_folder)
        os.makedirs(out_dir, exist_ok=True)
        track_records = []

        for item in sorted(by_vehicle[id_folder], key=lambda x: x["filename"]):
            img = cv2.imread(item["source_path"])
            if img is None:
                continue

            h, w = img.shape[:2]
            wx1, wy1, wx2, wy2 = item["ws_box"]
            wx1, wy1 = max(0, wx1), max(0, wy1)
            wx2, wy2 = min(w, wx2), min(h, wy2)
            if (wx2 - wx1) < MIN_WS_WIDTH_PX or (wy2 - wy1) < MIN_WS_HEIGHT_PX:
                continue

            optics = analyze_windshield_optics(
                img, (wx1, wy1, wx2, wy2), item["occupant_visible"], item["max_occ_conf"]
            )
            if optics is None:
                continue

            annotated = draw_tint_overlay(
                img, (wx1, wy1, wx2, wy2), optics, item["occupant_visible"], item["max_occ_conf"]
            )
            out_path = os.path.join(out_dir, f"tinted_{item['filename']}")
            cv2.imwrite(out_path, annotated)

            track_records.append({
                "vehicle_id": id_folder,
                "filename": item["filename"],
                "frame_status": optics["status"],
                "is_tinted_frame": optics["is_tinted"],
                "raw_score": optics["raw_score"],
                "tint_score": optics["tint_score"],
                "glass_v": optics["glass_v"],
                "hood_v": optics["hood_v"],
                "lum_ratio": optics["lum_ratio"],
                "edge_energy": optics["edge_energy"],
                "glare_ratio": optics["glare_ratio"],
                "occupant_visible": item["occupant_visible"],
                "max_occ_conf": round(item["max_occ_conf"], 3),
                "ws_conf": round(item["ws_conf"], 3),
                "dyn_range": optics["dyn_range"],
                "interior_obj_ratio": optics["interior_obj_ratio"],
                "veto_reason": optics["veto_reason"],
                "annotated_path": out_path,
                "source_path": item["source_path"],
            })

        if not track_records:
            continue

        valid_eval_frames = [r for r in track_records if r["frame_status"] != "glare_occluded"]
        tinted_frames = [r for r in valid_eval_frames if r["is_tinted_frame"]]

        # Track-wide mean across ALL non-glare frames + clear-in-light veto checks
        total_valid = len(valid_eval_frames)
        track_mean_score = (
            round(sum(r["tint_score"] for r in valid_eval_frames) / total_valid, 3)
            if total_valid > 0
            else 0.0
        )
        zero_score_frames = sum(1 for r in valid_eval_frames if r["tint_score"] <= 0.05)
        vetoed_frames = sum(1 for r in valid_eval_frames if r["veto_reason"] != "none")
        zero_ratio = (zero_score_frames / float(total_valid)) if total_valid > 0 else 1.0

        # Physical consistency guard: if a car proves see-through when entering light
        # (dropping to 0.00 / vetoed or dragging the track-wide mean below 0.55), reject it
        has_sufficient_frames = (
            len(tinted_frames) >= MIN_VIOLATION_FRAMES
            or (
                total_valid == 1
                and len(tinted_frames) == 1
                and tinted_frames[0]["tint_score"] >= SINGLE_FRAME_MIN_SCORE
            )
        )
        passes_light_consistency = (
            track_mean_score >= TRACK_MEAN_MIN_SCORE
            and zero_ratio <= MAX_ZERO_SCORE_RATIO
            and (vetoed_frames == 0 or (total_valid >= 5 and track_mean_score >= 0.62))
        )

        track_confirmed = has_sufficient_frames and passes_light_consistency
        if has_sufficient_frames and not passes_light_consistency:
            light_suppressed_cars.append(id_folder)

        best_frame = max(track_records, key=lambda r: r["raw_score"])
        vehicle_diag.append((
            best_frame["raw_score"],
            track_mean_score,
            id_folder,
            track_confirmed,
            len(tinted_frames),
            total_valid,
            vetoed_frames,
            zero_score_frames,
            best_frame["veto_reason"],
        ))

        for r in track_records:
            r["track_confirmed_violation"] = track_confirmed
            r["track_violation_frames"] = len(tinted_frames)
            r["track_total_frames"] = total_valid
            r["track_mean_score"] = track_mean_score
            r["zero_score_frames"] = zero_score_frames
            r["mean_conf"] = track_mean_score
            all_records.append(r)

    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "vehicle_id", "filename", "frame_status", "track_confirmed_violation",
            "track_violation_frames", "track_total_frames", "track_mean_score", "zero_score_frames",
            "mean_conf", "raw_score", "tint_score", "glass_v", "hood_v", "lum_ratio",
            "edge_energy", "glare_ratio", "occupant_visible", "max_occ_conf", "ws_conf",
            "dyn_range", "interior_obj_ratio", "veto_reason", "annotated_path", "source_path"
        ])
        for r in all_records:
            writer.writerow([
                r["vehicle_id"], r["filename"], r["frame_status"], r["track_confirmed_violation"],
                r["track_violation_frames"], r["track_total_frames"], r["track_mean_score"], r["zero_score_frames"],
                r["mean_conf"], r["raw_score"], r["tint_score"], r["glass_v"], r["hood_v"], r["lum_ratio"],
                r["edge_energy"], r["glare_ratio"], r["occupant_visible"], r["max_occ_conf"], r["ws_conf"],
                r["dyn_range"], r["interior_obj_ratio"], r["veto_reason"], r["annotated_path"], r["source_path"]
            ])

    confirmed_cars = sorted({r["vehicle_id"] for r in all_records if r["track_confirmed_violation"]})
    fluke_cars = sorted({
        r["vehicle_id"] for r in all_records
        if r.get("is_tinted_frame", False) and not r.get("track_confirmed_violation", False)
    })

    print("\n" + "=" * 72)
    print("STAGE-2B FAST TINTED WINDSHIELD ANALYSIS COMPLETE (0 YOLO)")
    print("=" * 72)
    print(f"Total front car crops evaluated      : {len(all_records)}")
    print(f"Suppressed by clear-in-light check   : {len(light_suppressed_cars)} cars -> {light_suppressed_cars}")
    print(f"Total flukes/shadow tracks suppressed: {len(fluke_cars)} cars")
    print(f"Confirmed tinted glass challans      : {len(confirmed_cars)} cars -> {confirmed_cars}")
    print(f"Results CSV saved at                 : {CSV_PATH}")

    print("\nTop 12 Highest-Raw-Score Vehicles (Track-Level Telemetry):")
    vehicle_diag.sort(key=lambda x: (x[1], x[0]), reverse=True)
    for max_raw, mean_s, vid, conf_flag, t_cnt, v_cnt, vet_cnt, z_cnt, v_reason in vehicle_diag[:12]:
        print(
            f"  {vid:<28} | MaxRaw:{max_raw:.2f} | TrackMean:{mean_s:.2f} | "
            f"TintFrms:{t_cnt}/{v_cnt} | Vetoed:{vet_cnt} | ZeroFrms:{z_cnt} | CHALLAN:{conf_flag}"
        )


if __name__ == "__main__":
    main()