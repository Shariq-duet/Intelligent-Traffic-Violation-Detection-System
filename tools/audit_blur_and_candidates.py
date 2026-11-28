import os
import re
import csv
import html
import cv2
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.normpath(os.path.join(SCRIPT_DIR, ".."))
CROPPED_DIR = os.path.join(PROJECT_ROOT, "output", "cropped_photos")
MASTER_CSV = os.path.join(PROJECT_ROOT, "output", "master_violation_log.csv")
GT_CSV = os.path.join(PROJECT_ROOT, "output", "plate_ground_truth.csv")
AUDIT_HTML = os.path.join(PROJECT_ROOT, "output", "plate_candidates_audit.html")


def compute_crop_metrics(img_path: str) -> dict:
    """Computes dimensions, brightness-normalized LoG variance, and Tenengrad edge energy."""
    if not img_path or not os.path.isfile(img_path):
        return {"w": 0, "h": 0, "norm_lap": 0.0, "tenengrad": 0.0}
    img = cv2.imread(img_path)
    if img is None or img.size == 0:
        return {"w": 0, "h": 0, "norm_lap": 0.0, "tenengrad": 0.0}

    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mean_val = float(np.mean(gray)) + 15.0

    # Gaussian-smoothed Laplacian suppresses sensor noise while measuring stroke sharpness
    smooth = cv2.GaussianBlur(gray, (3, 3), 0.8)
    lap_var = float(cv2.Laplacian(smooth, cv2.CV_32F, ksize=3).var())
    norm_lap = (lap_var / (mean_val ** 2)) * 1000.0

    # Tenengrad (Sobel gradient energy) normalized by mean intensity
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
    tenengrad = float(np.mean(gx * gx + gy * gy)) / mean_val

    return {
        "w": w,
        "h": h,
        "norm_lap": round(norm_lap, 3),
        "tenengrad": round(tenengrad, 2),
    }


def main():
    if not os.path.exists(MASTER_CSV) or not os.path.exists(GT_CSV):
        print("[ERROR] Missing master_violation_log.csv or plate_ground_truth.csv")
        return

    gt_map = {}
    with open(GT_CSV, "r", newline="", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            vid = str(row.get("vehicle_id", "")).strip()
            gt_map[vid] = {
                "category": str(row.get("category", "")).strip(),
                "status": str(row.get("status", "")).strip().lower(),
                "plate_text": re.sub(r"[^A-Z0-9]", "", str(row.get("plate_text", "")).upper()),
            }

    master_rows = []
    with open(MASTER_CSV, "r", newline="", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            master_rows.append(dict(row))

    readable_sharpness = []
    unreadable_sharpness = []
    false_reads_on_unreadable = []
    blurry_veto_cases = []
    gt_mismatches = []
    html_cards = []

    for row in master_rows:
        vid = str(row.get("Vehicle_ID", "")).strip()
        cat = str(row.get("Category", "")).strip()
        pred = re.sub(r"[^A-Z0-9]", "", str(row.get("Plate_Number", "")).upper())
        if pred in ("UNKNOWN", "NONE", "NAN"):
            pred = ""
        try:
            conf = float(row.get("Plate_Confidence", 0.0))
        except ValueError:
            conf = 0.0
        chosen_path = str(row.get("Plate_Image_Path", "")).strip()
        chosen_name = os.path.basename(chosen_path) if chosen_path else ""

        folder_path = os.path.join(CROPPED_DIR, cat, vid)
        if not os.path.isdir(folder_path):
            continue

        cand_files = sorted([
            fn for fn in os.listdir(folder_path)
            if fn.lower().endswith((".jpg", ".jpeg", ".png")) and "plate" in fn.lower()
        ])
        if not cand_files:
            continue

        cand_stats = []
        best_crop_metric = None
        chosen_crop_metric = None
        max_sharp_metric = None

        for fn in cand_files:
            full_p = os.path.join(folder_path, fn)
            m = compute_crop_metrics(full_p)
            m["name"] = fn
            m["rel_url"] = f"cropped_photos/{cat}/{vid}/{fn}"
            m["is_chosen"] = (fn == chosen_name)
            m["is_best"] = (fn == "BEST_PLATE_CROP.jpg")
            cand_stats.append(m)

            if m["is_best"]:
                best_crop_metric = m
            if m["is_chosen"]:
                chosen_crop_metric = m
            if max_sharp_metric is None or m["tenengrad"] > max_sharp_metric["tenengrad"]:
                max_sharp_metric = m

        gt = gt_map.get(vid, {"status": "unknown", "plate_text": ""})
        gt_status = gt["status"]
        gt_text = gt["plate_text"]

        if max_sharp_metric:
            if gt_status == "readable":
                readable_sharpness.append(max_sharp_metric)
            elif gt_status == "unreadable":
                unreadable_sharpness.append(max_sharp_metric)

        issues = []
        if gt_status == "unreadable" and pred:
            false_reads_on_unreadable.append((cat, vid, pred, conf, chosen_crop_metric or max_sharp_metric))
            issues.append("false_unreadable")

        if pred and best_crop_metric and chosen_crop_metric and chosen_name != "BEST_PLATE_CROP.jpg":
            if chosen_crop_metric["tenengrad"] < best_crop_metric["tenengrad"] * 0.85:
                blurry_veto_cases.append((cat, vid, gt_text or "UNREADABLE", pred, conf, chosen_crop_metric, best_crop_metric))
                issues.append("blurry_veto")

        if gt_status == "readable" and pred != gt_text:
            gt_mismatches.append((cat, vid, gt_text, pred or "<EMPTY>", conf, chosen_crop_metric or max_sharp_metric))
            issues.append("gt_mismatch")

        if issues:
            issue_str = " ".join(issues)
            thumbs_html = []
            for cs in cand_stats:
                border = "#22c55e" if cs["is_chosen"] else ("#38bdf8" if cs["is_best"] else "#334155")
                badges = []
                if cs["is_chosen"]:
                    badges.append('<span style="background:#16a34a;color:#fff;padding:1px 5px;border-radius:4px;">CHOSEN</span>')
                if cs["is_best"]:
                    badges.append('<span style="background:#0284c7;color:#fff;padding:1px 5px;border-radius:4px;">BEST_CROP</span>')
                thumbs_html.append(
                    f'<div style="border:2px solid {border};border-radius:6px;padding:6px;background:#0f172a;text-align:center;">'
                    f'<img src="{html.escape(cs["rel_url"])}" style="height:64px;max-width:150px;object-fit:contain;display:block;margin:0 auto 4px;">'
                    f'<div style="font-size:11px;color:#e2e8f0;font-weight:700;">{html.escape(cs["name"])} {" ".join(badges)}</div>'
                    f'<div style="font-size:10px;color:#94a3b8;">{cs["w"]}x{cs["h"]}px | Tenengrad: <b>{cs["tenengrad"]}</b> | LoG: {cs["norm_lap"]}</div>'
                    f'</div>'
                )

            gt_badge = f"GT: {gt_text}" if gt_status == "readable" else "GT: HUMAN-UNREADABLE"
            html_cards.append(
                f'<div class="card" data-issues="{issue_str}" style="background:#1e293b;border:1px solid #334155;border-radius:10px;padding:12px;margin-bottom:12px;">'
                f'<div style="display:flex;justify-content:space-between;margin-bottom:8px;font-size:13px;">'
                f'<span><b>[{html.escape(cat)}]</b> {html.escape(vid)}</span>'
                f'<span><b style="color:#f87171;">PRED: {html.escape(pred or "NONE")} ({conf:.2f})</b> &nbsp;|&nbsp; <b style="color:#38bdf8;">{html.escape(gt_badge)}</b> &nbsp;|&nbsp; Flags: {html.escape(issue_str)}</span>'
                f'</div>'
                f'<div style="display:flex;flex-wrap:wrap;gap:8px;">{"".join(thumbs_html)}</div>'
                f'</div>'
            )

    print("=" * 76)
    print("BLUR & CANDIDATE SELECTION AUDIT REPORT")
    print("=" * 76)
    print(f"False OCR reads on HUMAN-UNREADABLE tracks : {len(false_reads_on_unreadable)} / {len(unreadable_sharpness)}")
    by_cat_fp = {}
    for c, _, _, _, _ in false_reads_on_unreadable:
        by_cat_fp[c] = by_cat_fp.get(c, 0) + 1
    for c, cnt in sorted(by_cat_fp.items()):
        print(f"  - {c:<20}: {cnt} unreadable tracks falsely given a plate prediction")

    print(f"\nTracks where a blurrier candidate beat BEST_PLATE_CROP : {len(blurry_veto_cases)}")
    for c, v, gtt, pr, cf, ch_m, b_m in blurry_veto_cases[:15]:
        print(f"  [{c:<17}] {v} | GT={gtt:<10} PRED={pr:<8} ({cf:.2f}) | Chosen Tenengrad={ch_m['tenengrad']} vs BEST={b_m['tenengrad']}")

    if readable_sharpness and unreadable_sharpness:
        r_ten = np.percentile([x["tenengrad"] for x in readable_sharpness], [15, 25, 50])
        u_ten = np.percentile([x["tenengrad"] for x in unreadable_sharpness], [50, 75, 85])
        r_w = np.percentile([x["w"] for x in readable_sharpness], [10, 25, 50])
        u_w = np.percentile([x["w"] for x in unreadable_sharpness], [50, 75, 85])
        print("\nSharpness & Width Distribution (Data-Driven Cutoff Calibration):")
        print(f"  Readable GT   (n={len(readable_sharpness):>3}) -> Width p10/p25/p50: {r_w[0]:.0f}/{r_w[1]:.0f}/{r_w[2]:.0f}px | Tenengrad p15/p25/p50: {r_ten[0]:.1f}/{r_ten[1]:.1f}/{r_ten[2]:.1f}")
        print(f"  Unreadable GT (n={len(unreadable_sharpness):>4}) -> Width p50/p75/p85: {u_w[0]:.0f}/{u_w[1]:.0f}/{u_w[2]:.0f}px | Tenengrad p50/p75/p85: {u_ten[0]:.1f}/{u_ten[1]:.1f}/{u_ten[2]:.1f}")

    # Write interactive HTML candidate inspector
    page = f"""<!doctype html><html><head><meta charset="utf-8"><title>Plate Candidates Blur Audit</title>
    <style>body{{font-family:system-ui,sans-serif;background:#0b1120;color:#f1f5f9;padding:18px;}}
    button{{padding:8px 14px;margin-right:8px;border:none;border-radius:6px;background:#334155;color:#fff;font-weight:700;cursor:pointer;}}
    button.active{{background:#0284c7;}}</style></head><body>
    <h2>Plate Candidates &amp; Blur Audit ({len(html_cards)} flagged tracks)</h2>
    <div style="margin-bottom:14px;">
      <button class="active" onclick="flt('all', this)">All Flagged ({len(html_cards)})</button>
      <button onclick="flt('false_unreadable', this)">False Reads on Unreadable Blur ({len(false_reads_on_unreadable)})</button>
      <button onclick="flt('blurry_veto', this)">Blurry Crop Beat BEST_CROP ({len(blurry_veto_cases)})</button>
      <button onclick="flt('gt_mismatch', this)">Readable GT Mismatches ({len(gt_mismatches)})</button>
    </div>
    <div id="list">{"".join(html_cards[:350])}</div>
    <script>function flt(tag, btn){{
      document.querySelectorAll('button').forEach(b=>b.classList.remove('active')); btn.classList.add('active');
      document.querySelectorAll('.card').forEach(c=>{{
        c.style.display = (tag==='all' || c.dataset.issues.includes(tag)) ? 'block' : 'none';
      }});
    }}</script></body></html>"""
    with open(AUDIT_HTML, "w", encoding="utf-8") as f:
        f.write(page)
    print(f"\nSaved side-by-side candidate gallery -> {AUDIT_HTML}")


if __name__ == "__main__":
    main()