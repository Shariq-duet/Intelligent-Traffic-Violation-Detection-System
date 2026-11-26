"""
Run Bike Rider & Triple Riding Detection Across All Extracted Helmet Crops
--------------------------------------------------------------------------
Processes all 1,203 clean motorcycle crops in output/dataset_helmet/images,
evaluates occupant/rider count using YOLOv8m (person class) with the full
Rider Deduplication Engine (head-top alignment, containment suppression),
saves annotated crops, and generates an interactive review visualizer.
"""

import os
import sys
import json
import time
import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

# Fix Windows console encoding
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.normpath(os.path.join(SCRIPT_DIR, ".."))
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")

IMAGES_DIR = os.path.join(OUTPUT_DIR, "dataset_helmet", "images")
MANIFEST_PATH = os.path.join(OUTPUT_DIR, "dataset_helmet", "manifest.csv")
MODEL_PERSON = os.path.join(PROJECT_ROOT, "Models", "yolov8m.pt")

RESULTS_DIR = os.path.join(OUTPUT_DIR, "triple_riding_results")
HTML_PATH = os.path.join(OUTPUT_DIR, "triple_riding_visualizer.html")
CSV_PATH = os.path.join(OUTPUT_DIR, "triple_riding_results.csv")

os.makedirs(RESULTS_DIR, exist_ok=True)


def deduplicate_rider_boxes(det_list, crop_h=None):
    """
    Intra-Rider Box Deduplication & Sanity Filtering:
    1. Rejects phantom boxes situated solely in the lower portion of the crop (y1 > 0.60 * crop_h)
    2. Merges multi-scale / multi-part detections of the exact same rider:
       - IoU > 0.45
       - Area containment > 0.55
       - Column alignment: horizontal overlap > 0.55 AND head_diff < 40
    """
    valid_dets = []
    for d in det_list:
        x1, y1, x2, y2, conf = d
        if crop_h is not None and y1 > 0.65 * crop_h:
            continue
        valid_dets.append(d)

    valid_dets.sort(key=lambda d: d[4], reverse=True)
    kept = []

    for d in valid_dets:
        x1, y1, x2, y2, conf = d
        w, h = x2 - x1, y2 - y1
        area = w * h
        is_dup = False

        for k in kept:
            kx1, ky1, kx2, ky2, kconf = k
            kw, kh = kx2 - kx1, ky2 - ky1
            karea = kw * kh

            # Standard IoU check
            ix1, iy1 = max(x1, kx1), max(y1, ky1)
            ix2, iy2 = min(x2, kx2), min(y2, ky2)
            if ix2 > ix1 and iy2 > iy1:
                inter = (ix2 - ix1) * (iy2 - iy1)
                union = area + karea - inter
                iou = inter / union if union > 0 else 0
                if iou > 0.45:
                    is_dup = True
                    break
                smaller_area = min(area, karea)
                if smaller_area > 0 and (inter / smaller_area) > 0.58:
                    is_dup = True
                    break

            # Head-top alignment check (same head at top of saddle)
            head_diff = abs(y1 - ky1)
            h_inter = max(0, min(x2, kx2) - max(x1, kx1))
            h_union = max(x2, kx2) - min(x1, kx1)
            h_overlap = h_inter / h_union if h_union > 0 else 0

            if head_diff < 40 and h_overlap > 0.55:
                is_dup = True
                break

        if not is_dup:
            kept.append(d)

    return kept


def draw_annotations(img, detections, video_name, person_count):
    annotated = img.copy()
    h, w = annotated.shape[:2]

    colors = [
        (0, 255, 0),    # Green (Rider 1)
        (255, 160, 0),  # Cyan/Blue (Rider 2)
        (0, 0, 255),    # Red (Rider 3)
        (255, 0, 255),  # Magenta (Rider 4)
    ]

    for idx, (x1, y1, x2, y2, conf) in enumerate(detections):
        color = colors[idx % len(colors)]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
        lbl = f"Rider #{idx+1} ({conf*100:.0f}%)"
        (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(annotated, (x1, max(0, y1 - 22)), (x1 + tw + 8, y1), color, -1)
        cv2.putText(annotated, lbl, (x1 + 4, max(16, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)

    # Top Status Banner
    banner_h = 38
    if person_count >= 4:
        bg = (180, 0, 180)
        text = f"QUADRUPLE RIDING ({person_count} PERSONS - VIOLATION)"
    elif person_count == 3:
        bg = (0, 0, 220)
        text = f"TRIPLE RIDING ({person_count} PERSONS - VIOLATION)"
    elif person_count == 2:
        bg = (180, 110, 15)
        text = f"DOUBLE RIDING ({person_count} PERSONS - PILLION)"
    elif person_count == 1:
        bg = (30, 140, 30)
        text = f"SOLO RIDER (1 PERSON)"
    else:
        bg = (55, 55, 70)
        text = f"NO RIDERS DETECTED (0 PERSONS)"

    banner = np.zeros((banner_h, w, 3), dtype=np.uint8)
    banner[:] = bg
    cv2.putText(banner, text, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2)

    return np.vstack([banner, annotated])


def generate_html_visualizer(results_data):
    total = len(results_data)
    triples = [r for r in results_data if r["person_count"] >= 3]
    doubles = [r for r in results_data if r["person_count"] == 2]
    solos = [r for r in results_data if r["person_count"] == 1]
    zeros = [r for r in results_data if r["person_count"] == 0]

    json_str = json.dumps(results_data)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Motorcycle Rider & Triple Riding Audit Visualizer</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap" rel="stylesheet">
  <style>
    :root {{
      --bg: #0b0f19;
      --card: rgba(18, 25, 41, 0.85);
      --border: rgba(255, 255, 255, 0.08);
      --accent: #6366f1;
      --danger: #ef4444;
      --warning: #f59e0b;
      --success: #10b981;
      --text: #f3f4f6;
      --muted: #9ca3af;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: 'Inter', sans-serif;
      background: radial-gradient(circle at 50% 0%, #1e1b4b 0%, var(--bg) 75%);
      color: var(--text);
      min-height: 100vh;
      padding: 24px 32px;
    }}
    .header {{
      display: flex; justify-content: space-between; align-items: center; gap: 20px;
      padding: 24px; background: var(--card); border: 1px solid var(--border);
      border-radius: 18px; margin-bottom: 24px; box-shadow: 0 10px 30px rgba(0,0,0,0.5);
    }}
    .header-title {{ display: flex; align-items: center; gap: 16px; }}
    .badge {{
      background: linear-gradient(135deg, #ef4444, #f59e0b); width: 56px; height: 56px;
      border-radius: 14px; display: flex; align-items: center; justify-content: center; font-size: 28px;
    }}
    .kpi-grid {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
      gap: 16px; margin-bottom: 24px;
    }}
    .kpi-card {{
      background: var(--card); border: 1px solid var(--border);
      border-radius: 14px; padding: 18px 20px; display: flex; flex-direction: column; gap: 6px;
    }}
    .kpi-label {{ font-size: 12px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px; color: var(--muted); }}
    .kpi-val {{ font-size: 28px; font-weight: 800; font-family: 'JetBrains Mono', monospace; }}
    .kpi-val.danger {{ color: var(--danger); }}
    .kpi-val.warning {{ color: var(--warning); }}
    .kpi-val.success {{ color: var(--success); }}

    .controls {{
      display: flex; gap: 12px; flex-wrap: wrap; align-items: center; justify-content: space-between;
      margin-bottom: 24px; background: var(--card); padding: 16px 20px; border-radius: 14px; border: 1px solid var(--border);
    }}
    .filter-group {{ display: flex; gap: 8px; flex-wrap: wrap; }}
    .btn {{
      background: rgba(255,255,255,0.06); border: 1px solid var(--border);
      color: var(--text); padding: 8px 16px; border-radius: 8px; cursor: pointer;
      font-size: 13px; font-weight: 600; transition: all 0.2s;
    }}
    .btn:hover {{ background: rgba(255,255,255,0.12); }}
    .btn.active {{ background: var(--accent); border-color: var(--accent); color: #fff; }}
    .btn.active.btn-danger {{ background: var(--danger); border-color: var(--danger); }}
    .btn.active.btn-warning {{ background: var(--warning); border-color: var(--warning); color: #000; }}
    .btn.active.btn-success {{ background: var(--success); border-color: var(--success); }}
    .search-input {{
      background: rgba(0,0,0,0.4); border: 1px solid var(--border);
      border-radius: 8px; padding: 8px 14px; color: #fff; font-size: 13px; outline: none; width: 300px;
    }}
    .grid {{
      display: grid; grid-template-columns: repeat(auto-fill, minmax(320px, 1fr)); gap: 20px;
    }}
    .card {{
      background: var(--card); border: 1px solid var(--border);
      border-radius: 14px; overflow: hidden; display: flex; flex-direction: column;
      transition: transform 0.2s, border-color 0.2s;
    }}
    .card:hover {{ transform: translateY(-3px); border-color: rgba(99, 102, 241, 0.4); }}
    .card.violation {{ border-color: rgba(239, 68, 68, 0.6); box-shadow: 0 0 15px rgba(239, 68, 68, 0.2); }}
    .img-wrap {{ width: 100%; height: 320px; background: #000; overflow: hidden; cursor: zoom-in; }}
    .img-wrap img {{ width: 100%; height: 100%; object-fit: contain; }}
    .card-body {{ padding: 14px 16px; display: flex; flex-direction: column; gap: 8px; }}
    .card-meta {{ display: flex; justify-content: space-between; font-size: 13px; font-weight: 600; }}
    .tags {{ display: flex; gap: 6px; flex-wrap: wrap; }}
    .tag {{
      font-size: 11px; font-family: 'JetBrains Mono', monospace; padding: 2px 7px;
      border-radius: 4px; background: rgba(255,255,255,0.06); border: 1px solid rgba(255,255,255,0.08); color: var(--muted);
    }}
    .tag.highlight {{ color: #fbbf24; border-color: rgba(251, 191, 36, 0.3); }}
    .tag.danger {{ background: rgba(239, 68, 68, 0.15); color: #fca5a5; border-color: rgba(239, 68, 68, 0.3); }}
    .tag.success {{ background: rgba(16, 185, 129, 0.15); color: #6ee7b7; border-color: rgba(16, 185, 129, 0.3); }}
    .modal {{
      display: none; position: fixed; inset: 0; background: rgba(0,0,0,0.92);
      backdrop-filter: blur(8px); z-index: 9999; justify-content: center; align-items: center; padding: 24px;
    }}
    .modal.active {{ display: flex; }}
    .modal-img {{ max-width: 90vw; max-height: 85vh; border-radius: 10px; }}
  </style>
</head>
<body>
  <header class="header">
    <div class="header-title">
      <div class="badge">🏍️</div>
      <div>
        <h1>Motorcycle Rider & Triple Riding Audit Visualizer</h1>
        <p>Interactive verification dashboard evaluating single, double, and triple+ riding violations across all videos</p>
      </div>
    </div>
  </header>

  <section class="kpi-grid">
    <div class="kpi-card">
      <span class="kpi-label">Total Evaluated Bikes</span>
      <span class="kpi-val">{total}</span>
    </div>
    <div class="kpi-card">
      <span class="kpi-label">Triple+ Riding (Violations)</span>
      <span class="kpi-val danger">{len(triples)}</span>
    </div>
    <div class="kpi-card">
      <span class="kpi-label">Double Riding (Pillion)</span>
      <span class="kpi-val warning">{len(doubles)}</span>
    </div>
    <div class="kpi-card">
      <span class="kpi-label">Solo Riders (Normal)</span>
      <span class="kpi-val success">{len(solos)}</span>
    </div>
  </section>

  <div class="controls">
    <div class="filter-group">
      <button class="btn active" onclick="setFilter('all')">All Bikes ({total})</button>
      <button class="btn btn-danger" onclick="setFilter('triple')">🚨 Triple+ Violations ({len(triples)})</button>
      <button class="btn btn-warning" onclick="setFilter('double')">👥 Double Riding ({len(doubles)})</button>
      <button class="btn btn-success" onclick="setFilter('solo')">👤 Solo Riders ({len(solos)})</button>
      <button class="btn" onclick="setFilter('zero')">⚪ 0 Detections ({len(zeros)})</button>
    </div>
    <input type="text" class="search-input" id="searchBox" placeholder="Filter by Track ID or Video..." oninput="render()">
  </div>

  <div class="grid" id="cardGrid"></div>

  <div class="modal" id="modal" onclick="closeModal()">
    <img class="modal-img" id="modalImg" src="">
  </div>

  <script>
    const DATA = {json_str};
    let currentFilter = 'all';

    function setFilter(f) {{
      currentFilter = f;
      document.querySelectorAll('.filter-group .btn').forEach(b => b.classList.remove('active'));
      event.target.classList.add('active');
      render();
    }}

    function openModal(src) {{
      document.getElementById('modalImg').src = src;
      document.getElementById('modal').classList.add('active');
    }}

    function closeModal() {{
      document.getElementById('modal').classList.remove('active');
    }}

    function render() {{
      const q = document.getElementById('searchBox').value.toLowerCase().trim();
      const grid = document.getElementById('cardGrid');
      grid.innerHTML = '';

      const filtered = DATA.filter(d => {{
        if (currentFilter === 'triple' && d.person_count < 3) return false;
        if (currentFilter === 'double' && d.person_count !== 2) return false;
        if (currentFilter === 'solo' && d.person_count !== 1) return false;
        if (currentFilter === 'zero' && d.person_count !== 0) return false;
        if (q && !d.filename.toLowerCase().includes(q) && !d.video_stem.toLowerCase().includes(q) && !String(d.track_id).includes(q)) return false;
        return true;
      }});

      filtered.forEach(d => {{
        const isViol = d.person_count >= 3;
        const card = document.createElement('div');
        card.className = 'card' + (isViol ? ' violation' : '');
        card.innerHTML = `
          <div class="img-wrap" onclick="openModal('${{d.annotated_rel_path}}')">
            <img src="${{d.annotated_rel_path}}" loading="lazy" alt="Bike Crop">
          </div>
          <div class="card-body">
            <div class="card-meta">
              <span>Track ID: #${{d.track_id}}</span>
              <span class="tag ${{isViol ? 'danger' : (d.person_count === 2 ? 'highlight' : 'success')}}">
                ${{d.person_count >= 3 ? '🚨 TRIPLE RIDING' : (d.person_count === 2 ? '👥 DOUBLE' : '👤 SOLO')}}
              </span>
            </div>
            <div class="tags">
              <span class="tag">Occupants: ${{d.person_count}}</span>
              <span class="tag">${{d.video_stem}}</span>
              <span class="tag">Frame #${{d.frame_idx}}</span>
            </div>
          </div>
        `;
        grid.appendChild(card);
      }});
    }}

    render();
  </script>
</body>
</html>
"""
    with open(HTML_PATH, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"✅ Generated Interactive Visualizer: {HTML_PATH}", flush=True)


def main():
    print("=" * 70, flush=True)
    print("🚀 BATCH MOTORCYCLE RIDER & TRIPLE RIDING PIPELINE", flush=True)
    print("=" * 70, flush=True)
    print(f"Source Crops Dir : {IMAGES_DIR}", flush=True)
    print(f"Person Model     : {MODEL_PERSON}", flush=True)
    print(f"Results Dir      : {RESULTS_DIR}", flush=True)
    print("=" * 70, flush=True)

    if not os.path.exists(MANIFEST_PATH):
        print(f"❌ Manifest not found: {MANIFEST_PATH}", flush=True)
        return

    df_manifest = pd.read_csv(MANIFEST_PATH)
    print(f"Found {len(df_manifest)} motorcycle crops across {df_manifest['video_stem'].nunique()} videos in manifest.", flush=True)

    print("Loading YOLOv8m person detection model...", flush=True)
    model = YOLO(MODEL_PERSON)

    results_data = []
    t0 = time.time()

    for idx, row in df_manifest.iterrows():
        fname = row["filename"]
        img_path = os.path.join(IMAGES_DIR, fname)
        if not os.path.exists(img_path):
            continue

        img = cv2.imread(img_path)
        if img is None:
            continue

        h, w = img.shape[:2]

        # Run Person detection on motorcycle crop (class 0 = person)
        res = model.predict(img, classes=[0], conf=0.25, verbose=False)
        det_list = []
        if res and len(res[0].boxes) > 0:
            boxes = res[0].boxes.xyxy.cpu().numpy()
            confs = res[0].boxes.conf.cpu().numpy()
            for b, c in zip(boxes, confs):
                det_list.append([int(b[0]), int(b[1]), int(b[2]), int(b[3]), float(c)])

        # Apply deduplication engine
        deduped = deduplicate_rider_boxes(det_list, crop_h=h)
        person_count = len(deduped)

        # Draw annotations and status banner
        annotated = draw_annotations(img, deduped, row.get("video_stem", ""), person_count)
        annotated_fname = f"annotated_{fname}"
        annotated_path = os.path.join(RESULTS_DIR, annotated_fname)
        cv2.imwrite(annotated_path, annotated)

        record = {
            "filename": fname,
            "video_stem": str(row.get("video_stem", "unknown")),
            "track_id": int(row.get("track_id", -1)),
            "frame_idx": int(row.get("frame_idx", 0)),
            "person_count": person_count,
            "raw_person_count": len(det_list),
            "is_violation": int(person_count >= 3),
            "annotated_rel_path": f"triple_riding_results/{annotated_fname}"
        }
        results_data.append(record)

        if (idx + 1) % 50 == 0 or (idx + 1) == len(df_manifest):
            dur = time.time() - t0
            print(f"[{idx+1}/{len(df_manifest)}] Processed {idx+1} crops in {dur:.1f}s ({dur/(idx+1):.2f}s/crop)...", flush=True)

    # Save CSV
    df_res = pd.DataFrame(results_data)
    df_res.to_csv(CSV_PATH, index=False)
    print(f"\n📊 Saved results CSV to: {CSV_PATH}", flush=True)

    # Breakdown summary
    triples = df_res[df_res["person_count"] >= 3]
    doubles = df_res[df_res["person_count"] == 2]
    solos = df_res[df_res["person_count"] == 1]
    zeros = df_res[df_res["person_count"] == 0]

    print("\n" + "=" * 50, flush=True)
    print("📈 MOTORCYCLE OCCUPANCY AUDIT SUMMARY", flush=True)
    print("=" * 50, flush=True)
    print(f"Total Evaluated Crops : {len(df_res)}", flush=True)
    print(f"🚨 Triple+ Violations : {len(triples)} ({len(triples)/len(df_res)*100:.1f}%)", flush=True)
    print(f"👥 Double Riding      : {len(doubles)} ({len(doubles)/len(df_res)*100:.1f}%)", flush=True)
    print(f"👤 Solo Riders        : {len(solos)} ({len(solos)/len(df_res)*100:.1f}%)", flush=True)
    print(f"⚪ 0 Detections       : {len(zeros)} ({len(zeros)/len(df_res)*100:.1f}%)", flush=True)
    print("=" * 50, flush=True)

    # Generate visualizer
    generate_html_visualizer(results_data)


if __name__ == "__main__":
    main()
