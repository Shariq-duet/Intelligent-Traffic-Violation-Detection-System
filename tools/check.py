import os, re, csv, pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(SCRIPT_DIR, "../output"))

def norm_id(val):
    s = str(val).strip().replace("\\", "/").lower()
    if "/" in s:
        parts = [p for p in s.split("/") if p]
        s = next((p for p in reversed(parts) if p.startswith("id_")), os.path.splitext(parts[-1])[0])
    if s.startswith("id_"):
        s = s[3:]
    m = re.match(r"^(.*?)(\d+)((?:_[a-z]+)?)$", s)
    return f"{m.group(1)}{int(m.group(2))}{m.group(3)}" if m else s

df = pd.read_csv(os.path.join(OUT, "seatbelt_results.csv"))
id_col = next(c for c in df.columns if "id" in c.lower() or any(str(x).startswith("id_") for x in df[c].dropna().head(10)))
cls_col = next(c for c in df.columns if c != id_col and any("belt" in str(x).lower() for x in df[c].dropna().head(25)))

ocr_cars = {}
with open(os.path.join(OUT, "master_violation_log.csv"), encoding="utf-8") as f:
    for r in csv.DictReader(f):
        if r.get("Category", "").strip() == "Cars":
            ocr_cars[norm_id(r["Vehicle_ID"])] = r

for tid, grp in df.groupby(id_col):
    lbls = [re.sub(r"[^a-z0-9]", "", str(x).lower()) for x in grp[cls_col]]
    viol = sum(1 for l in lbls if any(k in l for k in ("noseatbelt", "nobelt", "without", "unbuckled")))
    ok = sum(1 for l in lbls if l not in ("noviolation", "none", "nan", "") and "belt" in l and not any(k in l for k in ("noseatbelt", "nobelt", "without", "unbuckled")))
    if viol >= 2 and viol >= ok:
        vn = norm_id(tid)
        row = ocr_cars.get(vn)
        if not row or row["Plate_Number"].lower() == "unknown" or float(row["Plate_Confidence"] or 0) < 0.42:
            cdir = os.path.join(OUT, "cropped_photos", "Cars", str(tid).strip())
            n_crops = len([x for x in os.listdir(cdir) if x.endswith(".jpg")]) if os.path.isdir(cdir) else 0
            print(f"{tid} | norm={vn} | crops={n_crops} | csv={row['Plate_Number'] if row else 'MISSING'} ({row['Plate_Confidence'] if row else '-'})")