"""
e-Challan Database Forwarding & Audit Visualizer Generator
=========================================================
Consolidates verified traffic violations across Cars, Bikes, and Rickshaws:
  1. Seatbelt violations from output/seatbelt_results.csv (gated on track_confirmed_violation == True).
  2. Helmet violations from output/helmet_results.csv.
  3. Motorcycle Triple Riding from output/triple_riding_results.csv.
  4. Rickshaw passenger protrusion & overcrowding from output/rickshaw_overloading_batch_results.csv.

Enforces readable Pakistani number plate gating so unplated / unreadable vehicles
(such as unplated emergency ambulances or blurry distant plates) are excluded from e-Challan issuance.
"""

import os
import re
import json
import pandas as pd
from datetime import datetime

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.normpath(os.path.join(SCRIPT_DIR, ".."))
OUTPUT_DIR = os.path.join(REPO_ROOT, "output")

SEATBELT_CSV = os.path.join(OUTPUT_DIR, "seatbelt_results.csv")
SEATBELT_IMG_DIR = os.path.join(OUTPUT_DIR, "seatbelt_results", "Cars")
HELMET_CSV = os.path.join(OUTPUT_DIR, "helmet_results.csv")
TRIPLE_CSV = os.path.join(OUTPUT_DIR, "triple_riding_results.csv")
RICKSHAW_CSV = os.path.join(OUTPUT_DIR, "rickshaw_overloading_batch_results.csv")
PLATE_OCR_CSV = os.path.join(OUTPUT_DIR, "master_violation_log.csv")

FINAL_CSV_PATH = os.path.join(OUTPUT_DIR, "final_consolidated_violations.csv")
HTML_OUTPUT_PATH = os.path.join(OUTPUT_DIR, "echallan_database_visualizer.html")

# Readability & Gating Controls
MIN_LEGIBLE_PLATE_CONF = 0.55
GATE_CARS_ON_READABLE_PLATE = True       # Excludes unplated vehicles (e.g. ambulances without plates)
GATE_BIKES_ON_READABLE_PLATE = True      # Excludes bikes with unreadable/missing plates
GATE_RICKSHAWS_ON_READABLE_PLATE = False # Set True if rickshaws without readable plates should also be held

FINE_RATES = {
    "No Seatbelt": 5000,
    "No Helmet": 2000,
    "Triple Riding": 3000,
    "Rickshaw Overloading / Protrusion": 2000,
}

LEGAL_SECTIONS = {
    "No Seatbelt": "Section 90-B MVO (1965) — Driving Without Fastened Seatbelt",
    "No Helmet": "Section 89-A MVO (1965) — Operating Two-Wheeler Without Helmet",
    "Triple Riding": "Section 89-B MVO (1965) — Motorcycle Pillion Overloading (Triple Riding)",
    "Rickshaw Overloading / Protrusion": "Section 95/112 MVO (1965) — Overcrowding & Passenger Protrusion Hazard",
}


def norm_id(val):
    s = str(val).lower().strip()
    if s.startswith("rickshaw_"):
        s = s[len("rickshaw_"):]
    if s.startswith("id_"):
        s = s[3:]
    elif s.startswith("id"):
        s = s[2:]
    return s


def rel_path(abs_p):
    if not abs_p or pd.isna(abs_p):
        return ""
    p = str(abs_p).replace("\\", "/")
    out_dir = OUTPUT_DIR.replace("\\", "/")
    if p.startswith(out_dir):
        return p[len(out_dir):].lstrip("/")
    if "output/" in p:
        return p.split("output/", 1)[1]
    return p


def resolve_existing_file(path_str):
    if not path_str or pd.isna(path_str):
        return ""
    p = str(path_str).strip()
    if os.path.exists(p):
        return os.path.normpath(p)
    alt = os.path.join(OUTPUT_DIR, rel_path(p))
    if os.path.exists(alt):
        return os.path.normpath(alt)
    return ""


def get_vehicle_photo(category, vid_norm):
    """Finds BEST.jpg or fallback vehicle crop across id_ and rickshaw_id folder conventions."""
    candidates = [f"id_{vid_norm}", f"rickshaw_id{vid_norm}", f"rickshaw_id_{vid_norm}"]
    for folder_name in candidates:
        car_dir = os.path.join(OUTPUT_DIR, "cropped_photos", category, folder_name)
        if os.path.exists(car_dir):
            best_cand = os.path.join(car_dir, "BEST.jpg")
            if os.path.exists(best_cand):
                return best_cand
            cands = [
                f for f in sorted(os.listdir(car_dir))
                if f.lower().endswith((".jpg", ".png", ".jpeg"))
                and "plate" not in f.lower()
                and "windshield" not in f.lower()
            ]
            if cands:
                return os.path.join(car_dir, cands[-1])
    return ""


def is_valid_plate_format(plate_txt):
    return bool(re.match(r"^[A-Z]{2,4}\d{1,4}$", str(plate_txt).strip().upper()))


def build_challans():
    print("=" * 70)
    print("Building Consolidated e-Challan Database & Visualizer")
    print("=" * 70)

    # 1. Load Plate Data from automated OCR (master_violation_log.csv)
    plate_map = {}
    if os.path.exists(PLATE_OCR_CSV):
        df_lp = pd.read_csv(PLATE_OCR_CSV)
        for _, row in df_lp.iterrows():
            cat = str(row.get("Category", "")).strip()
            vid = norm_id(row.get("Vehicle_ID", row.get("vehicle_id", "")))

            plate_txt = str(row.get("Plate_Number", row.get("plate_number", ""))).strip().upper()
            plate_conf_raw = row.get("Plate_Confidence", row.get("plate_confidence", 0.0))
            try:
                plate_conf = float(plate_conf_raw)
            except (ValueError, TypeError):
                plate_conf = 0.0

            raw_img_path = str(row.get("Plate_Image_Path", row.get("plate_image_path", ""))).strip()
            plate_abs = resolve_existing_file(raw_img_path)

            # Fallback to BEST_PLATE_CROP.jpg on disk if CSV path was empty or moved
            if not plate_abs:
                for fn_cand in (f"id_{vid}", f"rickshaw_id{vid}", f"rickshaw_id_{vid}"):
                    disk_cand = os.path.join(OUTPUT_DIR, "cropped_photos", cat, fn_cand, "BEST_PLATE_CROP.jpg")
                    if os.path.exists(disk_cand):
                        plate_abs = disk_cand
                        break

            # FIX: Use rel_path(plate_abs) instead of broken hardcoded license_plates/crops/ path
            plate_rel = rel_path(plate_abs) if plate_abs else ""
            crop_fn = os.path.basename(plate_abs) if plate_abs else ""

            is_legible = (
                plate_txt not in ("", "UNKNOWN", "NAN", "NONE")
                and is_valid_plate_format(plate_txt)
                and plate_conf >= MIN_LEGIBLE_PLATE_CONF
            )

            plate_map[(cat, vid)] = {
                "display_plate": plate_txt if is_legible else "UNREADABLE / NO PLATE",
                "clean_text": plate_txt if is_legible else "",
                "raw_text": plate_txt,
                "actual_text": "",
                "review_status": "ocr_auto",
                "is_legible": is_legible,
                "legibility_status": "OCR Readable" if is_legible else "Unreadable / Not Detected",
                "det_conf": plate_conf,
                "ocr_conf": plate_conf,
                "crop_filename": crop_fn,
                "plate_image_abs": plate_abs,
                "plate_image_rel": plate_rel,
            }
        print(f" Loaded {len(plate_map)} automated OCR plate records from master_violation_log.csv.")
    else:
        print(f" [WARN] master_violation_log.csv not found at {PLATE_OCR_CSV}.")

    challan_vehicles = {}

    # -----------------------------------------------------------------
    # 2. CARS: Seatbelt Violations (respects track_confirmed_violation + readable plate gate)
    # -----------------------------------------------------------------
    skipped_unplated_cars = 0
    if os.path.exists(SEATBELT_CSV):
        df_sb = pd.read_csv(SEATBELT_CSV)
        cond = (
            df_sb["label"].astype(str).str.lower().str.contains("no")
            & df_sb["label"].astype(str).str.lower().str.contains("seatbelt")
        )
        if "track_confirmed_violation" in df_sb.columns:
            cond = cond & (df_sb["track_confirmed_violation"].astype(str).str.lower() == "true")

        nosb_rows = df_sb[cond]

        for vid_raw, group in nosb_rows.groupby("vehicle_id"):
            vid = norm_id(vid_raw)
            key = ("Cars", vid)
            pinfo = plate_map.get(key, {
                "display_plate": "UNREADABLE / NO PLATE",
                "is_legible": False,
                "legibility_status": "Unreadable / Not Detected",
                "plate_image_abs": "",
                "plate_image_rel": "",
                "det_conf": 0.0,
                "ocr_conf": 0.0,
                "review_status": "unreviewed",
            })

            if GATE_CARS_ON_READABLE_PLATE and not pinfo.get("is_legible", False):
                skipped_unplated_cars += 1
                continue

            best_det = group.sort_values("confidence", ascending=False).iloc[0]
            conf = float(best_det["confidence"])
            img_name = str(best_det["image_name"])
            car_img_abs = get_vehicle_photo("Cars", vid)

            annotated_abs = resolve_existing_file(best_det.get("annotated_path", ""))
            if not annotated_abs:
                annotated_abs = os.path.join(SEATBELT_IMG_DIR, f"id_{vid}", f"detected_{img_name}")
            if not os.path.exists(annotated_abs):
                annotated_abs = os.path.join(OUTPUT_DIR, "cropped_photos", "Cars", f"id_{vid}", img_name)
            if not os.path.exists(annotated_abs):
                annotated_abs = car_img_abs

            if key not in challan_vehicles:
                challan_vehicles[key] = {
                    "category": "Cars",
                    "category_icon": "🚗",
                    "vid_norm": vid,
                    "vehicle_id": f"id_{vid}",
                    "car_image_abs": car_img_abs,
                    "car_image_rel": rel_path(car_img_abs),
                    "plate_info": pinfo,
                    "violations": [],
                }

            challan_vehicles[key]["violations"].append({
                "type": "No Seatbelt",
                "fine": FINE_RATES["No Seatbelt"],
                "section": LEGAL_SECTIONS["No Seatbelt"],
                "evidence_image_abs": annotated_abs,
                "evidence_image_rel": rel_path(annotated_abs),
                "details": f"Front occupant unbelted (Model Confidence: {conf:.1%})",
            })
        print(f" Added {len([k for k in challan_vehicles if k[0] == 'Cars'])} Car Seatbelt Violations.")
        if GATE_CARS_ON_READABLE_PLATE:
            print(f" Filtered out {skipped_unplated_cars} cars without readable plates (e.g. unplated ambulances).")

    # -----------------------------------------------------------------
    # 3. BIKES: Helmet Violations
    # -----------------------------------------------------------------
    skipped_unreadable_bikes = 0
    if os.path.exists(HELMET_CSV):
        df_h = pd.read_csv(HELMET_CSV)

        if "track_id" not in df_h.columns and "vehicle_id" in df_h.columns:
            df_h = df_h.rename(columns={
                "vehicle_id": "track_id",
                "helmet_status": "predicted_class",
                "image_name": "crop_path",
            })
            df_h["predicted_class"] = df_h["predicted_class"].apply(
                lambda x: "WithoutHelmet" if "without" in str(x).lower()
                else ("WithHelmet" if "with" in str(x).lower() else str(x))
            )

        for tid, group in df_h.groupby("track_id"):
            vid = norm_id(tid)
            key = ("Bikes_Motorcycles", vid)
            classes = group["predicted_class"].tolist()

            if "WithoutHelmet" in classes and "WithHelmet" not in classes:
                pinfo = plate_map.get(key, {})
                if GATE_BIKES_ON_READABLE_PLATE and not pinfo.get("is_legible", False):
                    skipped_unreadable_bikes += 1
                    continue

                car_img_abs = get_vehicle_photo("Bikes_Motorcycles", vid)
                best_row = group.sort_values("confidence", ascending=False).iloc[0]

                crop_col = str(best_row.get("crop_path", ""))
                helmet_dir = os.path.join(OUTPUT_DIR, "helmet_results", "Bikes_Motorcycles", f"id_{vid}")
                helmet_ann = os.path.join(helmet_dir, f"helmet_{os.path.basename(crop_col)}")
                if os.path.exists(helmet_ann):
                    evid_img_abs = helmet_ann
                elif crop_col and os.path.exists(crop_col):
                    evid_img_abs = crop_col
                else:
                    evid_img_abs = car_img_abs

                if key not in challan_vehicles:
                    challan_vehicles[key] = {
                        "category": "Bikes_Motorcycles",
                        "category_icon": "🏍️",
                        "vid_norm": vid,
                        "vehicle_id": f"id_{vid}",
                        "car_image_abs": car_img_abs,
                        "car_image_rel": rel_path(car_img_abs),
                        "plate_info": pinfo,
                        "violations": [],
                    }

                challan_vehicles[key]["violations"].append({
                    "type": "No Helmet",
                    "fine": FINE_RATES["No Helmet"],
                    "section": LEGAL_SECTIONS["No Helmet"],
                    "evidence_image_abs": evid_img_abs if os.path.exists(evid_img_abs) else car_img_abs,
                    "evidence_image_rel": rel_path(evid_img_abs if os.path.exists(evid_img_abs) else car_img_abs),
                    "details": f"Rider operating two-wheeler without safety helmet (Confidence: {float(best_row.get('confidence', 0.8)):.1%})",
                })
        print(f" Added {len([k for k in challan_vehicles if k[0] == 'Bikes_Motorcycles'])} Bike Helmet Violations.")
        print(f" Filtered out {skipped_unreadable_bikes} bikes with unreadable/blurry number plates.")

    # -----------------------------------------------------------------
    # 4. BIKES: Triple Riding Violations
    # -----------------------------------------------------------------
    if os.path.exists(TRIPLE_CSV):
        df_tr = pd.read_csv(TRIPLE_CSV)
        tr_viols = df_tr[df_tr["is_violation"] == True]
        for _, row in tr_viols.iterrows():
            vid = norm_id(row["track_id"])
            key = ("Bikes_Motorcycles", vid)
            pinfo = plate_map.get(key, {})

            if GATE_BIKES_ON_READABLE_PLATE and not pinfo.get("is_legible", False):
                continue

            car_img_abs = get_vehicle_photo("Bikes_Motorcycles", vid)
            evid_rel = str(row["annotated_rel_path"])
            evid_img_abs = os.path.join(OUTPUT_DIR, evid_rel)

            if key not in challan_vehicles:
                challan_vehicles[key] = {
                    "category": "Bikes_Motorcycles",
                    "category_icon": "🏍️",
                    "vid_norm": vid,
                    "vehicle_id": f"id_{vid}",
                    "car_image_abs": car_img_abs,
                    "car_image_rel": rel_path(car_img_abs),
                    "plate_info": pinfo,
                    "violations": [],
                }

            if not any(v["type"] == "Triple Riding" for v in challan_vehicles[key]["violations"]):
                challan_vehicles[key]["violations"].append({
                    "type": "Triple Riding",
                    "fine": FINE_RATES["Triple Riding"],
                    "section": LEGAL_SECTIONS["Triple Riding"],
                    "evidence_image_abs": evid_img_abs if os.path.exists(evid_img_abs) else car_img_abs,
                    "evidence_image_rel": rel_path(evid_img_abs if os.path.exists(evid_img_abs) else car_img_abs),
                    "details": f"Overloaded motorcycle: {row.get('person_count', 3)} persons detected on vehicle",
                })

    # -----------------------------------------------------------------
    # 5. RICKSHAWS: Overloading & Protrusions
    # -----------------------------------------------------------------
    if os.path.exists(RICKSHAW_CSV):
        df_ro = pd.read_csv(RICKSHAW_CSV)
        ro_viols = df_ro[df_ro["has_protrusion"] == 1]
        for _, row in ro_viols.iterrows():
            vid = norm_id(row["track_id"])
            key = ("Rickshaws", vid)
            pinfo = plate_map.get(key, {})

            if GATE_RICKSHAWS_ON_READABLE_PLATE and not pinfo.get("is_legible", False):
                continue

            raw_rel = str(row["raw_rel_path"])
            evid_rel = str(row["annotated_rel_path"])
            car_img_abs = os.path.join(OUTPUT_DIR, raw_rel)
            if not os.path.exists(car_img_abs):
                car_img_abs = get_vehicle_photo("Rickshaws", vid)
            evid_img_abs = os.path.join(OUTPUT_DIR, evid_rel)

            if key not in challan_vehicles:
                challan_vehicles[key] = {
                    "category": "Rickshaws",
                    "category_icon": "🛺",
                    "vid_norm": vid,
                    "vehicle_id": f"rickshaw_id{vid}",
                    "car_image_abs": car_img_abs if os.path.exists(car_img_abs) else "",
                    "car_image_rel": rel_path(car_img_abs),
                    "plate_info": pinfo,
                    "violations": [],
                }

            viol_desc = str(row.get("violations", "Passenger Protrusion"))
            if not any(v["type"] == "Rickshaw Overloading / Protrusion" for v in challan_vehicles[key]["violations"]):
                challan_vehicles[key]["violations"].append({
                    "type": "Rickshaw Overloading / Protrusion",
                    "fine": FINE_RATES["Rickshaw Overloading / Protrusion"],
                    "section": LEGAL_SECTIONS["Rickshaw Overloading / Protrusion"],
                    "evidence_image_abs": evid_img_abs if os.path.exists(evid_img_abs) else car_img_abs,
                    "evidence_image_rel": rel_path(evid_img_abs if os.path.exists(evid_img_abs) else car_img_abs),
                    "details": f"Dangerous passenger protrusion outside cabin envelope: {viol_desc}",
                })
        print(f" Added {len([k for k in challan_vehicles if k[0] == 'Rickshaws'])} Rickshaw Violations.")

    def sort_key(item):
        cat_order = {"Cars": 0, "Bikes_Motorcycles": 1, "Rickshaws": 2}
        cat = item[0][0]
        vid_str = str(item[0][1])
        return (cat_order.get(cat, 3), vid_str)

    sorted_challans = sorted(challan_vehicles.items(), key=sort_key)
    print(f"\nTotal Actionable e-Challans Prepared: {len(sorted_challans)}")

    current_date = datetime.now().strftime("%Y-%m-%d")
    records = []
    csv_rows = []

    for idx, (key, cdata) in enumerate(sorted_challans, 1):
        challan_no = f"ECH-SND-2026-{str(idx).zfill(4)}"
        cat = cdata["category"]
        vid = cdata["vehicle_id"]
        pinfo = cdata.get("plate_info", {})

        plate_no = pinfo.get("display_plate", "BLURRY / UNREADABLE")
        if not plate_no or plate_no == "nan":
            plate_no = "BLURRY / UNREADABLE"

        is_legible = pinfo.get("is_legible", False)
        plate_status_label = pinfo.get("legibility_status", "Blurry / Unreadable")
        plate_conf = pinfo.get("ocr_conf", 0.0)
        review_verdict = pinfo.get("review_status", "unreviewed")

        total_fine = sum(v["fine"] for v in cdata["violations"])
        violation_types = [v["type"] for v in cdata["violations"]]

        primary_violation = cdata["violations"][0]["type"]
        primary_section = cdata["violations"][0]["section"]
        primary_details = cdata["violations"][0]["details"]
        primary_fine = cdata["violations"][0]["fine"]
        primary_evid_rel = cdata["violations"][0]["evidence_image_rel"]

        rec = {
            "challan_no": challan_no,
            "index": idx,
            "vehicle_id": vid,
            "category": cat,
            "category_icon": cdata["category_icon"],
            "plate_number": plate_no,
            "plate_status": plate_status_label,
            "is_legible": is_legible,
            "plate_confidence": round(plate_conf * 100, 1),
            "plate_review_verdict": review_verdict,
            "total_fine": total_fine,
            "issue_date": current_date,
            "car_image": cdata["car_image_rel"],
            "plate_image": pinfo.get("plate_image_rel", ""),
            "violation_count": len(cdata["violations"]),
            "violation_types": violation_types,
            "primary_violation": primary_violation,
            "primary_section": primary_section,
            "primary_details": primary_details,
            "primary_fine": primary_fine,
            "primary_evidence_image": primary_evid_rel,
            "violations_detail": cdata["violations"],
            "default_approval_status": "Approved" if is_legible else "Needs Review",
        }
        records.append(rec)

        crow = {
            "Challan_ID": challan_no,
            "Vehicle_ID": vid,
            "Category": cat,
            "Plate_Number": plate_no,
            "Plate_Status": "Verified / Legible" if is_legible else "Blurry / Unreadable",
            "Plate_Review_Verdict": review_verdict,
            "Plate_Confidence": round(plate_conf, 2),
            "Total_Fine_Amount": total_fine,
            "Issue_Date": current_date,
            "Status": "Approved (Ready for Sync)" if is_legible else "Pending Warden Review",
            "Car_Image": cdata["car_image_abs"],
            "Plate_Image": pinfo.get("plate_image_abs", ""),
            "Violation_Count": len(cdata["violations"]),
        }
        for v_idx, v in enumerate(cdata["violations"], 1):
            crow[f"Violation_{v_idx}"] = v["type"]
            crow[f"Violation_Fine_{v_idx}"] = v["fine"]
            crow[f"Violation_Section_{v_idx}"] = v["section"]
            crow[f"Violation_Details_{v_idx}"] = v["details"]
            crow[f"Violation_Image_{v_idx}"] = v["evidence_image_abs"]
        csv_rows.append(crow)

    df_out = pd.DataFrame(csv_rows)
    df_out.to_csv(FINAL_CSV_PATH, index=False)
    print(f"Saved CSV ({len(df_out)} rows) -> {FINAL_CSV_PATH}")

    html_content = render_html(records)
    with open(HTML_OUTPUT_PATH, "w", encoding="utf-8") as f:
        f.write(html_content)
    print(f"Saved HTML Visualizer -> {HTML_OUTPUT_PATH}")
    if not df_out.empty:
        print(f"Total Fines: Rs. {df_out['Total_Fine_Amount'].sum():,}")
        print(df_out["Category"].value_counts())


def render_html(records):
    records_json = json.dumps(records)
    total_challans = len(records)
    total_fine = sum(r["total_fine"] for r in records)
    legible_count = sum(1 for r in records if r["is_legible"])
    blurry_count = total_challans - legible_count

    car_count = sum(1 for r in records if r["category"] == "Cars")
    bike_count = sum(1 for r in records if r["category"] == "Bikes_Motorcycles")
    rick_count = sum(1 for r in records if r["category"] == "Rickshaws")

    sb_count = sum(1 for r in records if "No Seatbelt" in r["violation_types"])
    helm_count = sum(1 for r in records if "No Helmet" in r["violation_types"])
    trip_count = sum(1 for r in records if "Triple Riding" in r["violation_types"])
    protr_count = sum(1 for r in records if "Rickshaw Overloading / Protrusion" in r["violation_types"])

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Sindh Police Traffic Warden Service — Final e-Challan Database Forwarding & Audit Hub</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Cinzel:wght@700;800;900&family=Inter:wght@300;400;500;600;700;800;900&family=JetBrains+Mono:wght@500;700;800&family=Oswald:wght@600;700&display=swap" rel="stylesheet">
  <style>
    :root {{
      --bg: #070d18;
      --card-bg: rgba(15, 23, 42, 0.85);
      --card-hover: rgba(22, 34, 62, 0.95);
      --card-border: rgba(255, 255, 255, 0.08);
      --accent: #3b82f6;
      --accent-gold: #f59e0b;
      --accent-gold-dark: #d97706;
      --danger: #ef4444;
      --danger-soft: rgba(239, 68, 68, 0.15);
      --success: #10b981;
      --success-soft: rgba(16, 185, 129, 0.15);
      --warning: #f59e0b;
      --warning-soft: rgba(245, 158, 11, 0.15);
      --text: #f8fafc;
      --text-muted: #94a3b8;
      --text-dark: #0f172a;
      --police-navy: #0f1c3f;
    }}

    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: 'Inter', sans-serif;
      background: radial-gradient(circle at 50% 0%, #111e3b 0%, var(--bg) 85%);
      color: var(--text);
      min-height: 100vh;
      padding: 24px 36px 60px 36px;
      display: flex;
      flex-direction: column;
      gap: 24px;
    }}

    .gov-header {{
      background: linear-gradient(135deg, rgba(15, 28, 63, 0.95) 0%, rgba(20, 16, 45, 0.95) 100%);
      border: 1px solid rgba(245, 158, 11, 0.3);
      border-radius: 20px;
      padding: 24px 32px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 24px;
      box-shadow: 0 15px 40px rgba(0,0,0,0.6);
      position: relative;
      overflow: hidden;
    }}
    .gov-header::before {{
      content: '';
      position: absolute;
      top: 0; left: 0; right: 0; height: 4px;
      background: linear-gradient(90deg, #10b981, #f59e0b, #ef4444, #3b82f6);
    }}
    .gov-title-group {{
      display: flex;
      align-items: center;
      gap: 24px;
    }}
    .police-crest {{
      width: 76px;
      height: 76px;
      background: radial-gradient(circle, #f59e0b 20%, #b45309 80%);
      border-radius: 50%;
      display: flex;
      align-items: center;
      justify-content: center;
      font-size: 38px;
      box-shadow: 0 0 25px rgba(245, 158, 11, 0.4), inset 0 0 10px rgba(0,0,0,0.5);
      border: 3px solid #fef3c7;
      flex-shrink: 0;
    }}
    .gov-titles h2 {{
      font-family: 'Cinzel', serif;
      font-size: 13px;
      letter-spacing: 2px;
      color: var(--accent-gold);
      text-transform: uppercase;
      font-weight: 800;
    }}
    .gov-titles h1 {{
      font-size: 26px;
      font-weight: 800;
      letter-spacing: -0.5px;
      margin: 4px 0;
      color: #ffffff;
      display: flex;
      align-items: center;
      gap: 12px;
    }}
    .gov-titles p {{
      color: var(--text-muted);
      font-size: 14px;
    }}
    .db-sync-badge {{
      display: flex;
      flex-direction: column;
      align-items: flex-end;
      gap: 8px;
      text-align: right;
    }}
    .sync-status-pill {{
      display: inline-flex;
      align-items: center;
      gap: 8px;
      background: rgba(16, 185, 129, 0.15);
      border: 1px solid rgba(16, 185, 129, 0.4);
      color: #6ee7b7;
      padding: 6px 14px;
      border-radius: 30px;
      font-size: 13px;
      font-weight: 700;
      font-family: 'JetBrains Mono', monospace;
    }}
    .sync-pulse {{
      width: 10px;
      height: 10px;
      border-radius: 50%;
      background: #10b981;
      box-shadow: 0 0 10px #10b981;
      animation: pulse 2s infinite;
    }}
    @keyframes pulse {{
      0% {{ transform: scale(0.95); opacity: 0.8; }}
      50% {{ transform: scale(1.3); opacity: 1; }}
      100% {{ transform: scale(0.95); opacity: 0.8; }}
    }}

    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 16px;
    }}
    .kpi-card {{
      background: var(--card-bg);
      border: 1px solid var(--card-border);
      border-radius: 16px;
      padding: 18px 22px;
      display: flex;
      flex-direction: column;
      gap: 8px;
      backdrop-filter: blur(10px);
      box-shadow: 0 8px 24px rgba(0,0,0,0.3);
      position: relative;
    }}
    .kpi-label {{
      font-size: 12px;
      color: var(--text-muted);
      text-transform: uppercase;
      font-weight: 700;
      letter-spacing: 0.5px;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }}
    .kpi-val {{
      font-size: 28px;
      font-weight: 800;
      font-family: 'JetBrains Mono', monospace;
      color: #fff;
    }}
    .kpi-sub {{
      font-size: 12px;
      color: var(--text-muted);
    }}

    .sticky-bar {{
      position: sticky;
      top: 16px;
      z-index: 90;
      background: rgba(11, 19, 36, 0.95);
      border: 1px solid rgba(255, 255, 255, 0.12);
      border-radius: 18px;
      padding: 16px 24px;
      box-shadow: 0 15px 35px rgba(0,0,0,0.7);
      backdrop-filter: blur(15px);
      display: flex;
      flex-direction: column;
      gap: 14px;
    }}
    .bar-row-top {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 16px;
      flex-wrap: wrap;
    }}
    .filter-tabs {{
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
    }}
    .tab-btn {{
      background: rgba(255,255,255,0.06);
      border: 1px solid var(--card-border);
      color: var(--text-muted);
      padding: 8px 16px;
      border-radius: 10px;
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
      transition: all 0.2s;
      display: flex;
      align-items: center;
      gap: 8px;
    }}
    .tab-btn:hover {{
      background: rgba(255,255,255,0.12);
      color: #fff;
    }}
    .tab-btn.active {{
      background: var(--accent);
      border-color: var(--accent);
      color: #fff;
      font-weight: 700;
      box-shadow: 0 4px 15px rgba(59, 130, 246, 0.35);
    }}
    .btn-count {{
      background: rgba(0,0,0,0.3);
      padding: 2px 7px;
      border-radius: 20px;
      font-size: 11px;
      font-family: 'JetBrains Mono', monospace;
    }}

    .action-group {{
      display: flex;
      gap: 10px;
      align-items: center;
    }}
    .btn-primary {{
      background: linear-gradient(135deg, #10b981 0%, #059669 100%);
      color: #fff;
      border: none;
      padding: 9px 18px;
      border-radius: 10px;
      font-size: 13px;
      font-weight: 700;
      cursor: pointer;
      display: flex;
      align-items: center;
      gap: 8px;
      box-shadow: 0 4px 14px rgba(16, 185, 129, 0.3);
      transition: all 0.2s;
    }}
    .btn-primary:hover {{
      transform: translateY(-2px);
      box-shadow: 0 6px 20px rgba(16, 185, 129, 0.45);
    }}
    .btn-secondary {{
      background: rgba(255,255,255,0.08);
      border: 1px solid var(--card-border);
      color: #fff;
      padding: 9px 16px;
      border-radius: 10px;
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
      display: flex;
      align-items: center;
      gap: 6px;
      transition: all 0.2s;
    }}
    .btn-secondary:hover {{
      background: rgba(255,255,255,0.15);
    }}

    .bar-row-sub {{
      display: flex;
      gap: 14px;
      align-items: center;
      flex-wrap: wrap;
      padding-top: 10px;
      border-top: 1px solid rgba(255, 255, 255, 0.08);
    }}
    .search-box {{
      flex: 1;
      min-width: 250px;
      position: relative;
    }}
    .search-box input {{
      width: 100%;
      background: rgba(0,0,0,0.35);
      border: 1px solid var(--card-border);
      color: #fff;
      padding: 9px 14px 9px 36px;
      border-radius: 10px;
      font-size: 13px;
      outline: none;
      font-family: inherit;
    }}
    .search-box input:focus {{
      border-color: var(--accent);
      box-shadow: 0 0 10px rgba(59, 130, 246, 0.3);
    }}
    .search-icon {{
      position: absolute;
      left: 12px;
      top: 50%;
      transform: translateY(-50%);
      color: var(--text-muted);
      font-size: 14px;
    }}
    .filter-select {{
      background: rgba(0,0,0,0.35);
      border: 1px solid var(--card-border);
      color: #fff;
      padding: 8px 14px;
      border-radius: 10px;
      font-size: 13px;
      outline: none;
      cursor: pointer;
    }}

    .challan-grid {{
      display: flex;
      flex-direction: column;
      gap: 20px;
    }}
    .challan-card {{
      background: var(--card-bg);
      border: 1px solid var(--card-border);
      border-radius: 18px;
      padding: 22px 28px;
      display: flex;
      flex-direction: column;
      gap: 18px;
      box-shadow: 0 10px 30px rgba(0,0,0,0.4);
      transition: border-color 0.2s, box-shadow 0.2s;
      position: relative;
      overflow: hidden;
    }}
    .challan-card:hover {{
      border-color: rgba(245, 158, 11, 0.4);
      box-shadow: 0 14px 40px rgba(0,0,0,0.55);
    }}
    .challan-card.approved {{
      border-left: 6px solid #10b981;
    }}
    .challan-card.flagged {{
      border-left: 6px solid #f59e0b;
    }}
    .challan-card.dismissed {{
      border-left: 6px solid #ef4444;
      opacity: 0.7;
    }}

    .card-head {{
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      gap: 16px;
      flex-wrap: wrap;
    }}
    .card-meta-left {{
      display: flex;
      align-items: center;
      gap: 16px;
    }}
    .cat-avatar {{
      width: 50px;
      height: 50px;
      border-radius: 14px;
      background: rgba(255,255,255,0.06);
      border: 1px solid rgba(255,255,255,0.1);
      display: flex;
      align-items: center;
      justify-content: center;
      font-size: 26px;
    }}
    .challan-ident h3 {{
      font-family: 'JetBrains Mono', monospace;
      font-size: 20px;
      font-weight: 800;
      color: #fff;
      display: flex;
      align-items: center;
      gap: 10px;
    }}
    .challan-ident p {{
      color: var(--text-muted);
      font-size: 13px;
      margin-top: 3px;
      display: flex;
      gap: 12px;
    }}

    .card-meta-right {{
      display: flex;
      align-items: center;
      gap: 16px;
    }}
    .fine-tag {{
      text-align: right;
    }}
    .fine-title {{
      font-size: 11px;
      text-transform: uppercase;
      color: var(--text-muted);
      font-weight: 700;
    }}
    .fine-val {{
      font-size: 22px;
      font-weight: 800;
      color: #f87171;
      font-family: 'JetBrains Mono', monospace;
    }}

    .plate-badge-container {{
      display: flex;
      align-items: center;
      gap: 12px;
      background: rgba(0,0,0,0.3);
      padding: 8px 16px;
      border-radius: 12px;
      border: 1px solid rgba(255,255,255,0.06);
    }}
    .plate-emboss {{
      background: #ffffff;
      color: #000000;
      border: 3px solid #111827;
      border-radius: 6px;
      padding: 6px 16px;
      font-family: 'Oswald', sans-serif;
      font-size: 20px;
      letter-spacing: 2px;
      font-weight: 700;
      display: inline-flex;
      align-items: center;
      gap: 8px;
      box-shadow: inset 0 0 5px rgba(0,0,0,0.3), 0 2px 8px rgba(0,0,0,0.4);
      min-width: 140px;
      justify-content: center;
    }}
    .plate-emboss.commercial {{
      background: #fbbf24;
      color: #000;
    }}
    .plate-emboss.blurry {{
      background: #334155;
      color: #94a3b8;
      border-color: #475569;
      font-size: 14px;
      letter-spacing: 1px;
    }}
    .plate-tag-status {{
      font-size: 12px;
      font-weight: 700;
      display: flex;
      flex-direction: column;
      gap: 2px;
    }}

    .evidence-strip {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
      gap: 16px;
      background: rgba(0,0,0,0.25);
      border-radius: 14px;
      padding: 14px;
      border: 1px solid rgba(255,255,255,0.05);
    }}
    .evidence-panel {{
      display: flex;
      flex-direction: column;
      gap: 8px;
    }}
    .evidence-title {{
      font-size: 11px;
      font-weight: 700;
      text-transform: uppercase;
      color: var(--text-muted);
      letter-spacing: 0.5px;
      display: flex;
      justify-content: space-between;
    }}
    .evidence-thumb-wrap {{
      width: 100%;
      height: 190px;
      background: #000;
      border-radius: 10px;
      overflow: hidden;
      border: 1px solid rgba(255,255,255,0.1);
      position: relative;
      cursor: zoom-in;
      display: flex;
      align-items: center;
      justify-content: center;
    }}
    .evidence-thumb-wrap img {{
      width: 100%;
      height: 100%;
      object-fit: cover;
      transition: transform 0.3s ease;
    }}
    .evidence-thumb-wrap.plate-wrap img {{
      object-fit: contain;
      padding: 8px;
    }}
    .evidence-thumb-wrap:hover img {{
      transform: scale(1.06);
    }}
    .evidence-zoom-hint {{
      position: absolute;
      bottom: 8px;
      right: 8px;
      background: rgba(0,0,0,0.7);
      color: #fff;
      font-size: 11px;
      padding: 3px 8px;
      border-radius: 6px;
      pointer-events: none;
    }}

    .offense-box {{
      background: rgba(239, 68, 68, 0.08);
      border: 1px solid rgba(239, 68, 68, 0.25);
      border-radius: 12px;
      padding: 14px 18px;
      display: flex;
      flex-direction: column;
      gap: 6px;
    }}
    .offense-statute {{
      font-size: 13px;
      font-weight: 800;
      color: #fca5a5;
      display: flex;
      align-items: center;
      gap: 8px;
    }}
    .offense-desc {{
      font-size: 13px;
      color: #cbd5e1;
      line-height: 1.5;
    }}

    .card-audit-row {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 16px;
      flex-wrap: wrap;
      padding-top: 14px;
      border-top: 1px solid rgba(255,255,255,0.08);
    }}
    .verdict-pills {{
      display: flex;
      gap: 8px;
    }}
    .verdict-btn {{
      padding: 7px 14px;
      border-radius: 8px;
      font-size: 12px;
      font-weight: 700;
      cursor: pointer;
      border: 1px solid transparent;
      display: flex;
      align-items: center;
      gap: 6px;
      transition: all 0.2s;
    }}
    .verdict-btn.btn-approve {{
      background: rgba(16, 185, 129, 0.12);
      border-color: rgba(16, 185, 129, 0.3);
      color: #6ee7b7;
    }}
    .verdict-btn.btn-approve.active {{
      background: #10b981;
      color: #fff;
      box-shadow: 0 0 14px rgba(16, 185, 129, 0.4);
    }}
    .verdict-btn.btn-flag {{
      background: rgba(245, 158, 11, 0.12);
      border-color: rgba(245, 158, 11, 0.3);
      color: #fcd34d;
    }}
    .verdict-btn.btn-flag.active {{
      background: #f59e0b;
      color: #000;
      font-weight: 800;
      box-shadow: 0 0 14px rgba(245, 158, 11, 0.4);
    }}
    .verdict-btn.btn-dismiss {{
      background: rgba(239, 68, 68, 0.12);
      border-color: rgba(239, 68, 68, 0.3);
      color: #fca5a5;
    }}
    .verdict-btn.btn-dismiss.active {{
      background: #ef4444;
      color: #fff;
      box-shadow: 0 0 14px rgba(239, 68, 68, 0.4);
    }}

    .officer-note-box {{
      flex: 1;
      min-width: 200px;
    }}
    .officer-note-box input {{
      width: 100%;
      background: rgba(0,0,0,0.3);
      border: 1px solid var(--card-border);
      color: #fff;
      padding: 7px 12px;
      border-radius: 8px;
      font-size: 12px;
      outline: none;
    }}

    .lightbox-modal {{
      display: none;
      position: fixed;
      inset: 0;
      background: rgba(0,0,0,0.92);
      z-index: 9999;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      padding: 24px;
    }}
    .lightbox-img-wrap {{
      max-width: 90vw;
      max-height: 85vh;
      overflow: hidden;
      display: flex;
      align-items: center;
      justify-content: center;
      cursor: grab;
      border-radius: 12px;
      border: 1px solid rgba(255,255,255,0.2);
    }}
    .lightbox-img-wrap img {{
      max-width: 100%;
      max-height: 85vh;
      object-fit: contain;
      transform-origin: center center;
      transition: transform 0.05s ease-out;
    }}
    .lightbox-bar {{
      display: flex;
      gap: 16px;
      margin-top: 14px;
      align-items: center;
      color: #fff;
    }}
    .lightbox-close {{
      position: absolute;
      top: 24px;
      right: 28px;
      background: rgba(255,255,255,0.15);
      border: none;
      color: #fff;
      font-size: 24px;
      width: 44px;
      height: 44px;
      border-radius: 50%;
      cursor: pointer;
    }}

    @media print {{
      body {{
        background: #fff !important;
        color: #000 !important;
        padding: 0 !important;
      }}
      .gov-header, .kpi-grid, .sticky-bar, .card-audit-row, .lightbox-modal {{
        display: none !important;
      }}
      .challan-card {{
        page-break-after: always;
        border: 2px solid #000 !important;
        background: #fff !important;
        color: #000 !important;
        box-shadow: none !important;
        padding: 20px !important;
      }}
      .evidence-thumb-wrap img {{
        max-height: 160px;
      }}
    }}
  </style>
</head>
<body>

  <header class="gov-header">
    <div class="gov-title-group">
      <div class="police-crest">🛡️</div>
      <div class="gov-titles">
        <h2>Government of Sindh — Police Department</h2>
        <h1>Automated Traffic Violation Enforcement & e-Challan System</h1>
        <p>Centralized Pre-Forwarding Finalization Hub &middot; MongoDB Atlas & Cloudinary Dispatch Portal</p>
      </div>
    </div>
    <div class="db-sync-badge">
      <div class="sync-status-pill">
        <span class="sync-pulse"></span>
        <span>READY FOR DATABASE SYNC</span>
      </div>
      <span style="font-size: 12px; color: var(--text-muted); font-family: 'JetBrains Mono', monospace;">
        Target: traffic_violations_db.violations
      </span>
    </div>
  </header>

  <div class="kpi-grid">
    <div class="kpi-card">
      <div class="kpi-label"><span>Total e-Challans</span><span>📋</span></div>
      <div class="kpi-val" id="kpi-total">{total_challans}</div>
      <div class="kpi-sub">Verified & Legible Violations</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label"><span>Total Fine Revenue</span><span>💰</span></div>
      <div class="kpi-val" style="color: #f87171;" id="kpi-revenue">Rs. {total_fine:,}</div>
      <div class="kpi-sub">Payable via Sindh e-Pay / 1Link</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label"><span>Approved for Forwarding</span><span>🟢</span></div>
      <div class="kpi-val" style="color: #10b981;" id="kpi-approved">{legible_count}</div>
      <div class="kpi-sub">Ready for MongoDB Insertion</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label"><span>Needs Officer Review</span><span>🟡</span></div>
      <div class="kpi-val" style="color: #fbbf24;" id="kpi-flagged">{blurry_count}</div>
      <div class="kpi-sub">Manual Warden Plate Review</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label"><span>Vehicle Breakdown</span><span>🚗🏍️🛺</span></div>
      <div class="kpi-val" style="font-size: 20px;">{car_count} Cars &middot; {bike_count} Bikes &middot; {rick_count} Rickshaws</div>
      <div class="kpi-sub">Filtered (Unreadable Plates Omitted)</div>
    </div>
  </div>

  <div class="sticky-bar">
    <div class="bar-row-top">
      <div class="filter-tabs">
        <button class="tab-btn active" onclick="setFilter('all', this)">
          <span>All Challans</span><span class="btn-count" id="count-all">{total_challans}</span>
        </button>
        <button class="tab-btn" onclick="setFilter('approved', this)">
          <span>🟢 Approved for DB</span><span class="btn-count" id="count-approved">{legible_count}</span>
        </button>
        <button class="tab-btn" onclick="setFilter('flagged', this)">
          <span>🟡 Needs Review</span><span class="btn-count" id="count-flagged">{blurry_count}</span>
        </button>
        <button class="tab-btn" onclick="setFilter('dismissed', this)">
          <span>🔴 Dismissed</span><span class="btn-count" id="count-dismissed">0</span>
        </button>
      </div>

      <div class="action-group">
        <button class="btn-primary" onclick="exportFinalManifestCSV()">
          <span>💾 Export Final CSV (Database Forward)</span>
        </button>
        <button class="btn-secondary" onclick="exportFinalManifestJSON()">
          <span>📄 Export JSON (MongoDB)</span>
        </button>
        <button class="btn-secondary" onclick="window.print()">
          <span>🖨️ Print Manifest</span>
        </button>
      </div>
    </div>

    <div class="bar-row-sub">
      <div class="search-box">
        <span class="search-icon">🔍</span>
        <input type="text" id="searchInput" placeholder="Search by Challan ID (ECH-SND-...), Plate Number, Vehicle ID..." oninput="applyFilters()">
      </div>

      <select class="filter-select" id="catFilter" onchange="applyFilters()">
        <option value="all">All Categories ({total_challans})</option>
        <option value="Cars">🚗 Cars Only ({car_count})</option>
        <option value="Bikes_Motorcycles">🏍️ Bikes (Readable Plates) ({bike_count})</option>
        <option value="Rickshaws">🛺 Rickshaws ({rick_count})</option>
      </select>

      <select class="filter-select" id="violFilter" onchange="applyFilters()">
        <option value="all">All Violation Types</option>
        <option value="No Seatbelt">🚗 No Seatbelt ({sb_count})</option>
        <option value="No Helmet">🪖 No Helmet ({helm_count})</option>
        <option value="Triple Riding">🏍️ Triple Riding ({trip_count})</option>
        <option value="Rickshaw Overloading / Protrusion">🛺 Rickshaw Overloading ({protr_count})</option>
      </select>

      <select class="filter-select" id="sortFilter" onchange="applyFilters()">
        <option value="id-asc">Sort: Challan ID (Ascending)</option>
        <option value="id-desc">Sort: Challan ID (Descending)</option>
        <option value="fine-desc">Sort: Fine Amount (High to Low)</option>
        <option value="plate-legible">Sort: Verified Plates First</option>
      </select>
    </div>
  </div>

  <main class="challan-grid" id="challanContainer"></main>

  <div class="lightbox-modal" id="lightboxModal" onclick="closeLightbox(event)">
    <button class="lightbox-close" onclick="closeLightbox(event)">&times;</button>
    <div class="lightbox-img-wrap" id="lightboxWrap" onwheel="onLightboxWheel(event)">
      <img id="lightboxImg" src="" alt="Evidence Full Resolution">
    </div>
    <div class="lightbox-bar">
      <span id="lightboxCaption" style="font-weight: 600;"></span>
      <span style="color: var(--text-muted); font-size: 13px;">| Scroll wheel to Zoom (1x - 8x) &middot; Drag to pan &middot; Click outside to close</span>
    </div>
  </div>

  <script>
    const CHALLANS = {records_json};

    const STORAGE_KEY = 'echallan_warden_reviews_v2';
    let userReviews = {{}};
    try {{
      const saved = localStorage.getItem(STORAGE_KEY);
      if (saved) userReviews = JSON.parse(saved);
    }} catch(e) {{}}

    let activeFilter = 'all';

    function saveState() {{
      try {{
        localStorage.setItem(STORAGE_KEY, JSON.stringify(userReviews));
      }} catch(e) {{}}
      updateMetrics();
    }}

    function getCardStatus(c) {{
      if (userReviews[c.challan_no] && userReviews[c.challan_no].verdict) {{
        return userReviews[c.challan_no].verdict;
      }}
      return c.default_approval_status === 'Approved' ? 'approved' : 'flagged';
    }}

    function getCardPlate(c) {{
      if (userReviews[c.challan_no] && userReviews[c.challan_no].custom_plate) {{
        return userReviews[c.challan_no].custom_plate;
      }}
      return c.plate_number;
    }}

    function getCardNote(c) {{
      if (userReviews[c.challan_no] && userReviews[c.challan_no].note) {{
        return userReviews[c.challan_no].note;
      }}
      return '';
    }}

    function setVerdict(challanNo, verdict) {{
      if (!userReviews[challanNo]) userReviews[challanNo] = {{}};
      userReviews[challanNo].verdict = verdict;
      saveState();
      renderChallans();
    }}

    function updateNote(challanNo, note) {{
      if (!userReviews[challanNo]) userReviews[challanNo] = {{}};
      userReviews[challanNo].note = note;
      saveState();
    }}

    function editPlate(challanNo, oldPlate) {{
      const newP = prompt("Enter Correct / Recognized Number Plate:", oldPlate);
      if (newP !== null && newP.trim() !== '') {{
        if (!userReviews[challanNo]) userReviews[challanNo] = {{}};
        userReviews[challanNo].custom_plate = newP.trim().toUpperCase();
        userReviews[challanNo].verdict = 'approved';
        saveState();
        renderChallans();
      }}
    }}

    function updateMetrics() {{
      let approved = 0;
      let flagged = 0;
      let dismissed = 0;

      CHALLANS.forEach(c => {{
        const st = getCardStatus(c);
        if (st === 'approved') approved++;
        else if (st === 'flagged') flagged++;
        else if (st === 'dismissed') dismissed++;
      }});

      document.getElementById('kpi-approved').innerText = approved;
      document.getElementById('kpi-flagged').innerText = flagged;
      document.getElementById('count-all').innerText = CHALLANS.length;
      document.getElementById('count-approved').innerText = approved;
      document.getElementById('count-flagged').innerText = flagged;
      document.getElementById('count-dismissed').innerText = dismissed;
    }}

    function setFilter(filterType, elem) {{
      activeFilter = filterType;
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      if (elem) elem.classList.add('active');
      renderChallans();
    }}

    function applyFilters() {{
      renderChallans();
    }}

    function renderChallans() {{
      const container = document.getElementById('challanContainer');
      const query = document.getElementById('searchInput').value.toLowerCase().trim();
      const catVal = document.getElementById('catFilter').value;
      const violVal = document.getElementById('violFilter').value;
      const sortVal = document.getElementById('sortFilter').value;

      let filtered = CHALLANS.filter(c => {{
        const st = getCardStatus(c);
        if (activeFilter === 'approved' && st !== 'approved') return false;
        if (activeFilter === 'flagged' && st !== 'flagged') return false;
        if (activeFilter === 'dismissed' && st !== 'dismissed') return false;

        if (catVal !== 'all' && c.category !== catVal) return false;
        if (violVal !== 'all' && !c.violation_types.includes(violVal)) return false;

        if (query) {{
          const cardPlate = getCardPlate(c).toLowerCase();
          const cardId = c.challan_no.toLowerCase();
          const vid = c.vehicle_id.toLowerCase();
          const note = getCardNote(c).toLowerCase();
          if (!cardPlate.includes(query) && !cardId.includes(query) && !vid.includes(query) && !note.includes(query)) {{
            return false;
          }}
        }}

        return true;
      }});

      filtered.sort((a, b) => {{
        if (sortVal === 'id-desc') return b.index - a.index;
        if (sortVal === 'fine-desc') return b.total_fine - a.total_fine;
        if (sortVal === 'plate-legible') return (b.is_legible ? 1 : 0) - (a.is_legible ? 1 : 0);
        return a.index - b.index;
      }});

      if (filtered.length === 0) {{
        container.innerHTML = `<div style="text-align: center; padding: 60px 20px; color: var(--text-muted); font-size: 16px;">
          No traffic challans match the current filter criteria.
        </div>`;
        return;
      }}

      let html = '';
      filtered.forEach(c => {{
        const st = getCardStatus(c);
        const currentPlate = getCardPlate(c);
        const currentNote = getCardNote(c);
        const isCommercial = c.category === 'Rickshaws';
        const isBlurry = currentPlate.includes('BLURRY') || currentPlate.includes('UNREADABLE');

        let plateClass = isCommercial ? 'plate-emboss commercial' : 'plate-emboss';
        if (isBlurry) plateClass += ' blurry';

        const platePanelHtml = c.plate_image
          ? `<img src="${{c.plate_image}}" alt="Plate Crop" loading="lazy"><span class="evidence-zoom-hint">🔍 Zoom</span>`
          : `<span style="color: var(--text-muted); font-size: 12px;">No Plate Crop Saved</span>`;

        html += `
        <article class="challan-card ${{st}}" id="card-${{c.challan_no}}">
          <div class="card-head">
            <div class="card-meta-left">
              <div class="cat-avatar">${{c.category_icon}}</div>
              <div class="challan-ident">
                <h3>
                  <span>${{c.challan_no}}</span>
                  <span style="font-size: 11px; padding: 2px 8px; border-radius: 6px; font-weight: 700; text-transform: uppercase; background: rgba(255,255,255,0.08);">
                    ${{c.category}} &middot; ${{c.vehicle_id}}
                  </span>
                </h3>
                <p>
                  <span>📅 ${{c.issue_date}}</span>
                  <span>📍 District South, Karachi</span>
                  <span>⚖️ ${{c.violation_count}} Offense${{c.violation_count > 1 ? 's' : ''}} Logged</span>
                </p>
              </div>
            </div>

            <div class="card-meta-right">
              <div class="plate-badge-container">
                <div class="${{plateClass}}" title="Click 'Edit' below to modify plate if recognized">
                  ${{currentPlate}}
                </div>
                <div class="plate-tag-status">
                  <span style="color: ${{isBlurry ? '#fbbf24' : '#6ee7b7'}};">
                    ${{isBlurry ? '⚠️ Manual Inspection' : '✅ ' + c.plate_status}}
                  </span>
                  <span style="font-size: 10px; color: var(--text-muted);">
                    OCR Conf: ${{c.plate_confidence}}% &middot; <a href="javascript:void(0)" onclick="editPlate('${{c.challan_no}}', '${{currentPlate}}')" style="color: #60a5fa; text-decoration: none;">✏️ Edit</a>
                  </span>
                </div>
              </div>

              <div class="fine-tag">
                <div class="fine-title">Total Fine Payable</div>
                <div class="fine-val">Rs. ${{c.total_fine.toLocaleString()}}</div>
              </div>
            </div>
          </div>

          <div class="evidence-strip">
            <div class="evidence-panel">
              <div class="evidence-title">
                <span>1. Vehicle Track Snapshot</span>
                <span style="color: #60a5fa;">BEST.jpg</span>
              </div>
              <div class="evidence-thumb-wrap" onclick="openLightbox('${{c.car_image}}', '${{c.challan_no}} - Vehicle Snapshot (${{c.vehicle_id}})')">
                <img src="${{c.car_image}}" alt="Vehicle Crop" loading="lazy">
                <span class="evidence-zoom-hint">🔍 Zoom</span>
              </div>
            </div>

            <div class="evidence-panel">
              <div class="evidence-title">
                <span>2. License Plate Crop</span>
                <span style="color: #60a5fa;">YOLO Crop</span>
              </div>
              <div class="evidence-thumb-wrap plate-wrap" onclick="openLightbox('${{c.plate_image}}', '${{c.challan_no}} - Number Plate Crop')">
                ${{platePanelHtml}}
              </div>
            </div>

            <div class="evidence-panel">
              <div class="evidence-title">
                <span>3. Violation Detection Evidence</span>
                <span style="color: #f87171;">${{c.primary_violation}}</span>
              </div>
              <div class="evidence-thumb-wrap" onclick="openLightbox('${{c.primary_evidence_image}}', '${{c.challan_no}} - Violation Evidence')">
                <img src="${{c.primary_evidence_image}}" alt="Violation Evidence" loading="lazy">
                <span class="evidence-zoom-hint">🔍 Zoom</span>
              </div>
            </div>
          </div>

          <div class="offense-box">
            <div class="offense-statute">
              <span>🚨</span>
              <span>${{c.primary_section}}</span>
            </div>
            <div class="offense-desc">
              <strong>Offense Particulars:</strong> ${{c.primary_details}} &mdash; Mandatory punitive fine of <strong>Rs. ${{c.primary_fine.toLocaleString()}}</strong> assessed under Provincial Motor Vehicles Ordinance (1965).
            </div>
          </div>

          <div class="card-audit-row">
            <div class="verdict-pills">
              <button class="verdict-btn btn-approve ${{st === 'approved' ? 'active' : ''}}" onclick="setVerdict('${{c.challan_no}}', 'approved')">
                <span>✓ Approved (Forward to DB)</span>
              </button>
              <button class="verdict-btn btn-flag ${{st === 'flagged' ? 'active' : ''}}" onclick="setVerdict('${{c.challan_no}}', 'flagged')">
                <span>? Flag for Officer Review</span>
              </button>
              <button class="verdict-btn btn-dismiss ${{st === 'dismissed' ? 'active' : ''}}" onclick="setVerdict('${{c.challan_no}}', 'dismissed')">
                <span>✗ Dismiss / Reject</span>
              </button>
            </div>

            <div class="officer-note-box">
              <input type="text" placeholder="Officer audit remarks / verification notes..." value="${{currentNote}}" onchange="updateNote('${{c.challan_no}}', this.value)">
            </div>
          </div>
        </article>
        `;
      }});

      container.innerHTML = html;
    }}

    let zoomLevel = 1.0;
    function openLightbox(src, caption) {{
      if (!src) return;
      const modal = document.getElementById('lightboxModal');
      const img = document.getElementById('lightboxImg');
      const cap = document.getElementById('lightboxCaption');
      img.src = src;
      cap.innerText = caption;
      zoomLevel = 1.0;
      img.style.transform = `scale(1.0)`;
      modal.style.display = 'flex';
    }}

    function closeLightbox(e) {{
      if (e.target.id === 'lightboxModal' || e.target.classList.contains('lightbox-close')) {{
        document.getElementById('lightboxModal').style.display = 'none';
      }}
    }}

    function onLightboxWheel(e) {{
      e.preventDefault();
      const img = document.getElementById('lightboxImg');
      if (e.deltaY < 0) {{
        zoomLevel = Math.min(8.0, zoomLevel * 1.25);
      }} else {{
        zoomLevel = Math.max(1.0, zoomLevel / 1.25);
      }}
      img.style.transform = `scale(${{zoomLevel}})`;
    }}

    function exportFinalManifestCSV() {{
      const headers = [
        'Challan_ID', 'Vehicle_ID', 'Category', 'Plate_Number', 'Final_Status',
        'Officer_Remarks', 'Total_Fine_Amount', 'Issue_Date', 'Violation_1',
        'Violation_Section_1', 'Car_Image', 'Plate_Image', 'Violation_Image_1'
      ];

      let csvContent = headers.join(',') + '\\n';
      CHALLANS.forEach(c => {{
        const st = getCardStatus(c);
        const pl = getCardPlate(c);
        const note = getCardNote(c).replace(/"/g, '""');

        const row = [
          c.challan_no,
          c.vehicle_id,
          c.category,
          `"${{pl}}"`,
          st.toUpperCase(),
          `"${{note}}"`,
          c.total_fine,
          c.issue_date,
          `"${{c.primary_violation}}"`,
          `"${{c.primary_section}}"`,
          `"${{c.car_image}}"`,
          `"${{c.plate_image}}"`,
          `"${{c.primary_evidence_image}}"`
        ];
        csvContent += row.join(',') + '\\n';
      }});

      const blob = new Blob([csvContent], {{ type: 'text/csv;charset=utf-8;' }});
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = url;
      link.download = `final_echallan_database_manifest_${{new Date().toISOString().split('T')[0]}}.csv`;
      link.click();
    }}

    function exportFinalManifestJSON() {{
      const exportData = CHALLANS.map(c => ({{
        challan_id: c.challan_no,
        vehicle_id: c.vehicle_id,
        category: c.category,
        plate_number: getCardPlate(c),
        status: getCardStatus(c),
        officer_note: getCardNote(c),
        total_fine: c.total_fine,
        issue_date: c.issue_date,
        violations: c.violations_detail,
        evidence: {{
          vehicle_image: c.car_image,
          plate_image: c.plate_image,
          violation_image: c.primary_evidence_image
        }}
      }}));

      const blob = new Blob([JSON.stringify(exportData, null, 2)], {{ type: 'application/json' }});
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = url;
      link.download = `final_echallan_mongodb_${{new Date().toISOString().split('T')[0]}}.json`;
      link.click();
    }}

    updateMetrics();
    renderChallans();
  </script>
</body>
</html>
"""


if __name__ == "__main__":
    build_challans()