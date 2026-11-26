"""
Clean Full-View Rickshaw Extraction & Occupancy Evaluation Pipeline
===================================================================
Solves edge-clipping, greedy first-frame selection, and overtight padding:
1. Boundary guard: ignores vehicle detections touching screen edges (<4% margin).
2. Proportional padding: 15% margin on all 4 sides for full vehicle framing.
3. Multi-frame candidate scoring: selects top 3 largest, sharpest, temporally spaced frames.
4. CLAHE contrast enhancement for deep cabin passenger visibility.
5. Occupant detection with YOLOv8m, spatial protrusion analysis, and deduplication.
6. Rebuilds:
   - output/dataset_rickshaws/clean_crops/ (unannotated full-view images)
   - output/rickshaw_overloading_batch_results/ (annotated visual evidence)
   - output/rickshaw_overloading_batch_results.csv (structured data)
   - output/rickshaw_overloading_batch_visualizer.html (annotated inspection)
   - output/rickshaw_raw_visualizer.html (raw visualizer)
   - output/model_review_hub.html (hub metrics)
"""

import os
import sys
import re
import json
import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

# Fix Windows console UTF-8 output
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.normpath(os.path.join(SCRIPT_DIR, ".."))
INPUT_DIR = os.path.join(PROJECT_ROOT, "input")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")

MODEL_DETECTION = os.path.join(PROJECT_ROOT, "Models", "object_detection.pt")
MODEL_PERSON = os.path.join(PROJECT_ROOT, "Models", "yolov8m.pt")

CLEAN_CROPS_DIR = os.path.join(OUTPUT_DIR, "dataset_rickshaws", "clean_crops")
ANNOTATED_DIR = os.path.join(OUTPUT_DIR, "rickshaw_overloading_batch_results")
HTML_ANNOTATED_PATH = os.path.join(OUTPUT_DIR, "rickshaw_overloading_batch_visualizer.html")
HTML_RAW_PATH = os.path.join(OUTPUT_DIR, "rickshaw_raw_visualizer.html")
CSV_PATH = os.path.join(OUTPUT_DIR, "rickshaw_overloading_batch_results.csv")
HUB_HTML_PATH = os.path.join(OUTPUT_DIR, "model_review_hub.html")

os.makedirs(CLEAN_CROPS_DIR, exist_ok=True)
os.makedirs(ANNOTATED_DIR, exist_ok=True)

OVERLOAD_THRESHOLD = 4  # Legal capacity in Karachi: driver + 3 passengers = 4


def compute_sharpness(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def apply_cabin_contrast_enhancement(img):
    """CLAHE on L-channel to penetrate cabin shadows, mesh curtains, and tinted glass."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.8, tileGridSize=(8, 8))
    enhanced_l = clahe.apply(l)
    enhanced_lab = cv2.merge((enhanced_l, a, b))
    return cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)


def deduplicate_occupants(det_list, crop_w, crop_h):
    """
    Sanity filters and intra-cabin box deduplication:
    1. Rejects boxes below vehicle floor (y1 > 0.80 * crop_h)
    2. Rejects tiny noise boxes
    3. Merges overlapping detections of the same occupant
    """
    valid = []
    for d in det_list:
        x1, y1, x2, y2, conf = d
        bw = x2 - x1
        bh = y2 - y1
        if y1 > 0.80 * crop_h:
            continue
        if bw < 18 or bh < 22:
            continue
        valid.append(d)

    valid.sort(key=lambda d: d[4], reverse=True)
    kept = []
    for d in valid:
        x1, y1, x2, y2, conf = d
        area = (x2 - x1) * (y2 - y1)
        cx = (x1 + x2) / 2.0
        is_dup = False
        for k in kept:
            kx1, ky1, kx2, ky2, kconf = k
            kbw, kbh = kx2 - kx1, ky2 - ky1
            karea = kbw * kbh
            kcx = (kx1 + kx2) / 2.0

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

            if abs(cx - kcx) < 25:
                v_inter = max(0, min(y2, ky2) - max(y1, ky1))
                v_union = max(y2, ky2) - min(y1, ky1)
                v_overlap = v_inter / v_union if v_union > 0 else 0
                if v_overlap > 0.50:
                    is_dup = True
                    break

        if not is_dup:
            kept.append(d)

    kept.sort(key=lambda d: d[0])
    return kept


def analyze_spatial_violations(detections, crop_w, crop_h):
    """Detect passengers hanging outside or protruding past the cabin edges."""
    violations = []
    classified = []

    for d in detections:
        x1, y1, x2, y2, conf = d
        cx = (x1 + x2) / 2.0

        is_left_protrusion = (x1 < 0.08 * crop_w) and (cx < 0.20 * crop_w)
        is_right_protrusion = (x2 > 0.92 * crop_w) and (cx > 0.80 * crop_w)

        if is_left_protrusion:
            zone = "protrusion_left"
            violations.append("Left Side Protrusion (Hanging Outside)")
        elif is_right_protrusion:
            zone = "protrusion_right"
            violations.append("Right Side Protrusion (Hanging Outside)")
        else:
            zone = "seated_cabin"

        classified.append((d, zone))

    return classified, list(set(violations))


def draw_rickshaw_annotations(crop_bgr, classified_dets, violations, person_count, is_overloaded):
    vis = crop_bgr.copy()
    ch, cw = vis.shape[:2]

    # Draw occupant boxes
    for d, zone in classified_dets:
        x1, y1, x2, y2, conf = d
        if zone in ("protrusion_left", "protrusion_right"):
            color = (0, 0, 255)  # Red for protrusion
            label = f"PROTRUSION {conf:.2f}"
        else:
            color = (0, 255, 0)  # Green for cabin seated
            label = f"Passenger {conf:.2f}"

        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(vis, (x1, max(0, y1 - 18)), (x1 + tw + 6, max(0, y1)), color, -1)
        cv2.putText(vis, label, (x1 + 3, max(0, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)

    # Top banner
    banner_h = 36
    overlay = vis.copy()
    cv2.rectangle(overlay, (0, 0), (cw, banner_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.70, vis, 0.30, 0, vis)

    if is_overloaded:
        status_text = f"🚨 OVERLOADED ({person_count} Occupants)"
        status_color = (0, 0, 255)
    elif violations:
        status_text = f"⚠️ PROTRUSION ({len(violations)} Hazard)"
        status_color = (0, 165, 255)
    elif person_count > 0:
        status_text = f"✅ COMPLIANT ({person_count} Occupants)"
        status_color = (0, 255, 100)
    else:
        status_text = "EMPTY / UNOCCUPIED"
        status_color = (200, 200, 200)

    cv2.putText(vis, status_text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, status_color, 2, cv2.LINE_AA)
    return vis


def generate_annotated_html(results_data):
    """Builds interactive HTML visualizer for the annotated rickshaws."""
    records_json = json.dumps(results_data)
    total_count = len(results_data)
    overloaded_count = sum(1 for r in results_data if r["is_overloaded"])
    protrusion_count = sum(1 for r in results_data if r["has_protrusion"])
    compliant_count = sum(1 for r in results_data if not r["is_overloaded"] and not r["has_protrusion"] and r["person_count"] > 0)

    videos = sorted(list(set(r["video_stem"] for r in results_data)))
    video_options = "".join([f'<option value="{v}">{v}</option>' for v in videos])

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Rickshaw Overloading & Passenger Analysis</title>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;700&display=swap" rel="stylesheet">
  <style>
    :root {{
      --bg: #0b0f19;
      --card: #151d30;
      --border: #232f48;
      --accent: #f59e0b;
      --danger: #ef4444;
      --warning: #f97316;
      --success: #10b981;
      --text: #f3f4f6;
      --muted: #9ca3af;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: 'Inter', sans-serif;
      background: radial-gradient(circle at 50% 0%, #2e1d05 0%, var(--bg) 75%);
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
      background: linear-gradient(135deg, #f59e0b, #ef4444); width: 56px; height: 56px;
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
    .btn.active {{ background: var(--accent); border-color: var(--accent); color: #000; }}
    .btn.active.btn-danger {{ background: var(--danger); border-color: var(--danger); color: #fff; }}
    .btn.active.btn-success {{ background: var(--success); border-color: var(--success); color: #fff; }}
    .select-input {{
      background: rgba(0,0,0,0.4); border: 1px solid var(--border);
      border-radius: 8px; padding: 8px 14px; color: #fff; font-size: 13px; outline: none;
    }}
    .grid {{
      display: grid; grid-template-columns: repeat(auto-fill, minmax(320px, 1fr)); gap: 20px;
    }}
    .card {{
      background: var(--card); border: 1px solid var(--border);
      border-radius: 14px; overflow: hidden; display: flex; flex-direction: column;
      transition: transform 0.2s, border-color 0.2s;
    }}
    .card:hover {{ transform: translateY(-3px); border-color: rgba(245, 158, 11, 0.4); }}
    .card.violation {{ border-color: rgba(239, 68, 68, 0.6); box-shadow: 0 0 15px rgba(239, 68, 68, 0.2); }}
    .img-wrap {{ width: 100%; height: 320px; background: #000; overflow: hidden; cursor: zoom-in; }}
    .img-wrap img {{ width: 100%; height: 100%; object-fit: contain; }}
    .card-body {{ padding: 14px 16px; display: flex; flex-direction: column; gap: 8px; }}
    .card-meta {{ display: flex; justify-content: space-between; font-size: 13px; font-weight: 600; }}
    .tags {{ display: flex; gap: 6px; flex-wrap: wrap; }}
    .tag {{
      font-size: 11px; font-family: 'JetBrains Mono', monospace; padding: 2px 7px;
      border-radius: 6px; background: rgba(255,255,255,0.08);
    }}
    .tag.danger {{ background: rgba(239, 68, 68, 0.2); color: #f87171; border: 1px solid rgba(239, 68, 68, 0.4); }}
    .tag.warning {{ background: rgba(249, 115, 22, 0.2); color: #fb923c; border: 1px solid rgba(249, 115, 22, 0.4); }}
    .tag.success {{ background: rgba(16, 185, 129, 0.2); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.4); }}
  </style>
</head>
<body>
  <div class="header">
    <div class="header-title">
      <div class="badge">🛺</div>
      <div>
        <h1 style="font-size: 22px; font-weight: 800;">Rickshaw Overloading & Passenger Analysis</h1>
        <p style="font-size: 13px; color: var(--muted); margin-top: 4px;">Full-View Temporal Extraction • CLAHE Cabin Enhancement • Legal Capacity ≥ {OVERLOAD_THRESHOLD}</p>
      </div>
    </div>
  </div>

  <div class="kpi-grid">
    <div class="kpi-card">
      <span class="kpi-label">Total Clean Crops</span>
      <span class="kpi-val">{total_count}</span>
    </div>
    <div class="kpi-card">
      <span class="kpi-label">🚨 Overloaded (≥{OVERLOAD_THRESHOLD})</span>
      <span class="kpi-val danger">{overloaded_count}</span>
    </div>
    <div class="kpi-card">
      <span class="kpi-label">⚠️ Spatial Protrusions</span>
      <span class="kpi-val warning">{protrusion_count}</span>
    </div>
    <div class="kpi-card">
      <span class="kpi-label">✅ Compliant Occupancy</span>
      <span class="kpi-val success">{compliant_count}</span>
    </div>
  </div>

  <div class="controls">
    <div class="filter-group">
      <button class="btn active" onclick="setFilter('all', this)">All ({total_count})</button>
      <button class="btn btn-danger" onclick="setFilter('overloaded', this)">🚨 Overloaded ({overloaded_count})</button>
      <button class="btn" style="color: #fb923c;" onclick="setFilter('protrusion', this)">⚠️ Protrusions ({protrusion_count})</button>
      <button class="btn btn-success" onclick="setFilter('compliant', this)">✅ Compliant ({compliant_count})</button>
      <button class="btn" onclick="setFilter('front', this)">Front Cam</button>
      <button class="btn" onclick="setFilter('back', this)">Back Cam</button>
    </div>
    <div>
      <select class="select-input" id="videoSelect" onchange="applyFilters()">
        <option value="ALL">All Videos</option>
        {video_options}
      </select>
    </div>
  </div>

  <div class="grid" id="cardGrid"></div>

  <script>
    const data = {records_json};
    let currentFilter = 'all';

    function setFilter(filt, btn) {{
      currentFilter = filt;
      document.querySelectorAll('.filter-group .btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      applyFilters();
    }}

    function applyFilters() {{
      const vid = document.getElementById('videoSelect').value;
      const filtered = data.filter(r => {{
        if (vid !== 'ALL' && r.video_stem !== vid) return false;
        if (currentFilter === 'overloaded') return r.is_overloaded;
        if (currentFilter === 'protrusion') return r.has_protrusion;
        if (currentFilter === 'compliant') return (!r.is_overloaded && !r.has_protrusion && r.person_count > 0);
        if (currentFilter === 'front') return r.camera_view === 'FRONT';
        if (currentFilter === 'back') return r.camera_view === 'BACK';
        return true;
      }});
      renderGrid(filtered);
    }}

    function renderGrid(items) {{
      const container = document.getElementById('cardGrid');
      container.innerHTML = items.map(r => `
        <div class="card ${{r.is_overloaded ? 'violation' : ''}}">
          <div class="img-wrap" onclick="window.open('${{r.annotated_rel_path}}', '_blank')">
            <img src="${{r.annotated_rel_path}}" alt="${{r.filename}}" loading="lazy">
          </div>
          <div class="card-body">
            <div class="card-meta">
              <span>Track #${{r.track_id}}</span>
              <span style="color: var(--muted); font-size: 11px;">Frame ${{r.frame_idx}}</span>
            </div>
            <div class="tags">
              <span class="tag ${{r.is_overloaded ? 'danger' : (r.person_count > 0 ? 'success' : '')}}">
                ${{r.person_count}} Occupant${{r.person_count === 1 ? '' : 's'}}
              </span>
              ${{r.has_protrusion ? '<span class="tag warning">Protrusion</span>' : ''}}
              <span class="tag">${{r.camera_view}}</span>
              <span class="tag" style="color: var(--muted);">${{r.video_stem}}</span>
            </div>
            ${{r.violations !== 'None' ? `<div style="font-size: 11px; color: #f87171;">⚠️ ${{r.violations}}</div>` : ''}}
          </div>
        </div>
      `).join('');
    }}

    applyFilters();
  </script>
</body>
</html>
"""
    with open(HTML_ANNOTATED_PATH, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Generated Annotated Visualizer: {HTML_ANNOTATED_PATH}")


def generate_raw_html(results_data):
    """Builds interactive raw visualizer for pure unannotated full-view crops."""
    records_json = json.dumps(results_data)
    total_count = len(results_data)
    front_count = sum(1 for r in results_data if r["camera_view"] == "FRONT")
    back_count = sum(1 for r in results_data if r["camera_view"] == "BACK")

    videos = sorted(list(set(r["video_stem"] for r in results_data)))
    video_options = "".join([f'<option value="{v}">{v}</option>' for v in videos])

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Raw Rickshaw Crops (Full View)</title>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;700&display=swap" rel="stylesheet">
  <style>
    :root {{
      --bg: #0b0f19;
      --card: #151d30;
      --border: #232f48;
      --accent: #38bdf8;
      --danger: #ef4444;
      --success: #10b981;
      --text: #f3f4f6;
      --muted: #9ca3af;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: 'Inter', sans-serif;
      background: radial-gradient(circle at 50% 0%, #0c2137 0%, var(--bg) 75%);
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
      background: linear-gradient(135deg, #0284c7, #38bdf8); width: 56px; height: 56px;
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
    .btn.active {{ background: var(--accent); border-color: var(--accent); color: #000; }}
    .select-input {{
      background: rgba(0,0,0,0.4); border: 1px solid var(--border);
      border-radius: 8px; padding: 8px 14px; color: #fff; font-size: 13px; outline: none;
    }}
    .grid {{
      display: grid; grid-template-columns: repeat(auto-fill, minmax(320px, 1fr)); gap: 20px;
    }}
    .card {{
      background: var(--card); border: 1px solid var(--border);
      border-radius: 14px; overflow: hidden; display: flex; flex-direction: column;
      transition: transform 0.2s, border-color 0.2s;
    }}
    .card:hover {{ transform: translateY(-3px); border-color: rgba(56, 189, 248, 0.4); }}
    .img-wrap {{ width: 100%; height: 320px; background: #000; overflow: hidden; cursor: zoom-in; }}
    .img-wrap img {{ width: 100%; height: 100%; object-fit: contain; }}
    .card-body {{ padding: 14px 16px; display: flex; flex-direction: column; gap: 8px; }}
    .card-meta {{ display: flex; justify-content: space-between; font-size: 13px; font-weight: 600; }}
    .tags {{ display: flex; gap: 6px; flex-wrap: wrap; }}
    .tag {{
      font-size: 11px; font-family: 'JetBrains Mono', monospace; padding: 2px 7px;
      border-radius: 6px; background: rgba(255,255,255,0.08);
    }}
  </style>
</head>
<body>
  <div class="header">
    <div class="header-title">
      <div class="badge">🛺</div>
      <div>
        <h1 style="font-size: 22px; font-weight: 800;">Raw Rickshaw Crops (Full View)</h1>
        <p style="font-size: 13px; color: var(--muted); margin-top: 4px;">Unmodified 100% Raw Crops • Edge Margin Guard • 15% Body Padding</p>
      </div>
    </div>
  </div>

  <div class="kpi-grid">
    <div class="kpi-card">
      <span class="kpi-label">Total Full-View Crops</span>
      <span class="kpi-val" style="color: var(--accent);">{total_count}</span>
    </div>
    <div class="kpi-card">
      <span class="kpi-label">Front View Cameras</span>
      <span class="kpi-val">{front_count}</span>
    </div>
    <div class="kpi-card">
      <span class="kpi-label">Back View Cameras</span>
      <span class="kpi-val">{back_count}</span>
    </div>
  </div>

  <div class="controls">
    <div class="filter-group">
      <button class="btn active" onclick="setFilter('all', this)">All ({total_count})</button>
      <button class="btn" onclick="setFilter('front', this)">Front View ({front_count})</button>
      <button class="btn" onclick="setFilter('back', this)">Back View ({back_count})</button>
    </div>
    <div>
      <select class="select-input" id="videoSelect" onchange="applyFilters()">
        <option value="ALL">All Videos</option>
        {video_options}
      </select>
    </div>
  </div>

  <div class="grid" id="cardGrid"></div>

  <script>
    const data = {records_json};
    let currentFilter = 'all';

    function setFilter(filt, btn) {{
      currentFilter = filt;
      document.querySelectorAll('.filter-group .btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      applyFilters();
    }}

    function applyFilters() {{
      const vid = document.getElementById('videoSelect').value;
      const filtered = data.filter(r => {{
        if (vid !== 'ALL' && r.video_stem !== vid) return false;
        if (currentFilter === 'front') return r.camera_view === 'FRONT';
        if (currentFilter === 'back') return r.camera_view === 'BACK';
        return true;
      }});
      renderGrid(filtered);
    }}

    function renderGrid(items) {{
      const container = document.getElementById('cardGrid');
      container.innerHTML = items.map(r => `
        <div class="card">
          <div class="img-wrap" onclick="window.open('${{r.raw_rel_path}}', '_blank')">
            <img src="${{r.raw_rel_path}}" alt="${{r.filename}}" loading="lazy">
          </div>
          <div class="card-body">
            <div class="card-meta">
              <span>Track #${{r.track_id}} (View ${{r.view_idx}})</span>
              <span style="color: var(--muted); font-size: 11px;">Frame ${{r.frame_idx}}</span>
            </div>
            <div class="tags">
              <span class="tag">${{r.camera_view}}</span>
              <span class="tag" style="color: var(--muted);">${{r.width}}x${{r.height}} px</span>
              <span class="tag" style="color: var(--muted);">${{r.video_stem}}</span>
            </div>
          </div>
        </div>
      `).join('');
    }}

    applyFilters();
  </script>
</body>
</html>
"""
    with open(HTML_RAW_PATH, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Generated Raw Visualizer: {HTML_RAW_PATH}")


def update_model_review_hub(results_data):
    """Updates Model Review Hub Rickshaw card metrics."""
    if not os.path.exists(HUB_HTML_PATH):
        return

    with open(HUB_HTML_PATH, "r", encoding="utf-8") as f:
        content = f.read()

    total_count = len(results_data)
    overloaded_count = sum(1 for r in results_data if r["is_overloaded"])
    protrusion_count = sum(1 for r in results_data if r["has_protrusion"])
    compliant_count = sum(1 for r in results_data if not r["is_overloaded"] and not r["has_protrusion"] and r["person_count"] > 0)

    # Replace total evaluated and counts
    content = re.sub(
        r'<span>Total Evaluated</span><span>\d+ Rickshaws</span>',
        f'<span>Total Evaluated</span><span>{total_count} Rickshaws</span>',
        content
    )
    content = re.sub(
        r'<span>Protrusions</span><span[^>]*>\d+ \([^)]+\)</span>',
        f'<span>Protrusions</span><span style="color: var(--danger);">{protrusion_count} ({(protrusion_count/max(1, total_count))*100:.1f}%)</span>',
        content
    )
    content = re.sub(
        r'<span>Normal Occupancy</span><span[^>]*>\d+</span>',
        f'<span>Normal Occupancy</span><span style="color: var(--success);">{compliant_count}</span>',
        content
    )

    with open(HUB_HTML_PATH, "w", encoding="utf-8") as f:
        f.write(content)
    print("Updated model_review_hub.html Rickshaw metrics.")


def main():
    all_videos = sorted([
        f for f in os.listdir(INPUT_DIR)
        if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv")) and not f.startswith(".")
    ])

    print(f"============================================================")
    print(f"Starting Clean Full-View Rickshaw Extraction on {len(all_videos)} Videos")
    print(f"============================================================")

    print(f"Loading Primary Vehicle Detector ({MODEL_DETECTION})...")
    detector = YOLO(MODEL_DETECTION)
    print(f"Loading Person Detector ({MODEL_PERSON})...")
    person_model = YOLO(MODEL_PERSON)

    results_data = []
    frame_step = 5
    max_frames_per_video = 1500

    for v_idx, video_name in enumerate(all_videos, 1):
        video_path = os.path.join(INPUT_DIR, video_name)
        video_stem = os.path.splitext(video_name)[0]
        clean_stem = re.sub(r'[^\w\-]', '_', video_stem)
        camera_view = "BACK" if "back" in video_stem.lower() else "FRONT"

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"[{v_idx}/{len(all_videos)}] ❌ Could not open {video_name}")
            continue

        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        scan_limit = min(total_frames, max_frames_per_video)
        print(f"\n[{v_idx}/{len(all_videos)}] Processing: {video_name} ({orig_w}x{orig_h}, {scan_limit} frames)...", flush=True)

        small_w = 640
        small_h = int(orig_h * (640.0 / orig_w))
        if small_h % 32 != 0:
            small_h = ((small_h // 32) + 1) * 32
        scale_x = small_w / orig_w
        scale_y = small_h / orig_h
        inv_scale_x = 1.0 / scale_x
        inv_scale_y = 1.0 / scale_y

        margin_left = int(orig_w * 0.04)
        margin_right = int(orig_w * 0.96)
        margin_top = int(orig_h * 0.05)
        margin_bottom = int(orig_h * 0.95)

        candidates = {}  # tid -> list of candidate dicts
        frame_idx = 0

        while frame_idx < scan_limit:
            ret = cap.grab()
            if not ret:
                break
            frame_idx += 1
            if frame_idx % frame_step != 0:
                continue

            ret, frame = cap.retrieve()
            if not ret or frame is None:
                continue

            small = cv2.resize(frame, (small_w, small_h))
            results = detector.track(
                small,
                tracker="botsort.yaml",
                persist=True,
                conf=0.25,
                classes=[5],  # 5 = rickshaw
                verbose=False
            )

            if not results or len(results) == 0 or results[0].boxes is None or results[0].boxes.id is None:
                continue

            boxes = results[0].boxes
            tids = boxes.id.cpu().numpy().astype(int)
            coords = boxes.xyxy.cpu().numpy()

            for box, tid in zip(coords, tids):
                if tid <= 0:
                    continue
                x1 = int(box[0] * inv_scale_x)
                y1 = int(box[1] * inv_scale_y)
                x2 = int(box[2] * inv_scale_x)
                y2 = int(box[3] * inv_scale_y)
                bw = x2 - x1
                bh = y2 - y1

                # Screen boundary guard
                if x1 <= margin_left or x2 >= margin_right or y1 <= margin_top or y2 >= margin_bottom:
                    continue

                # Dimension guard
                if bw < 140 or bh < 140 or bw > 1800 or bh > 1800:
                    continue
                aspect = bw / max(1, bh)
                if aspect < 0.45 or aspect > 1.80:
                    continue

                # 15% proportional padding
                pad_x = int(bw * 0.15)
                pad_y = int(bh * 0.15)
                x1p = max(0, x1 - pad_x)
                x2p = min(orig_w, x2 + pad_x)
                y1p = max(0, y1 - pad_y)
                y2p = min(orig_h, y2 + pad_y)

                crop = frame[y1p:y2p, x1p:x2p]
                if crop.size == 0:
                    continue

                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                sh = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                if sh < 25.0:
                    continue

                area = bw * bh
                score = area * np.sqrt(sh)

                if tid not in candidates:
                    candidates[tid] = []
                candidates[tid].append({
                    "frame_idx": frame_idx,
                    "crop": crop.copy(),
                    "score": score,
                    "bw": bw,
                    "bh": bh,
                    "sharpness": sh
                })

        cap.release()
        print(f"   Found {len(candidates)} rickshaw track(s) with full-view candidates.", flush=True)

        video_saved = 0
        for tid, cand_list in sorted(candidates.items()):
            cand_list.sort(key=lambda c: c["score"], reverse=True)
            selected = []
            for c in cand_list:
                if all(abs(c["frame_idx"] - s["frame_idx"]) >= 15 for s in selected):
                    selected.append(c)
                    if len(selected) == 3:
                        break

            # If fewer than 3, try lower spacing
            if len(selected) < 3:
                for c in cand_list:
                    if c not in selected and all(abs(c["frame_idx"] - s["frame_idx"]) >= 8 for s in selected):
                        selected.append(c)
                        if len(selected) == 3:
                            break

            selected.sort(key=lambda s: s["frame_idx"])

            for view_idx, s in enumerate(selected, 1):
                crop = s["crop"]
                ch, cw = crop.shape[:2]
                frame_id = s["frame_idx"]

                crop_fname = f"rickshaw_{clean_stem}_id{tid}_v{view_idx}_f{frame_id}.jpg"
                crop_path = os.path.join(CLEAN_CROPS_DIR, crop_fname)
                cv2.imwrite(crop_path, crop)
                video_saved += 1

                # Person detection with CLAHE
                enhanced = apply_cabin_contrast_enhancement(crop)
                p_res = person_model.predict(enhanced, classes=[0], conf=0.20, verbose=False)

                det_list = []
                if p_res and len(p_res[0].boxes) > 0:
                    p_boxes = p_res[0].boxes.xyxy.cpu().numpy()
                    p_confs = p_res[0].boxes.conf.cpu().numpy()
                    for pb, pc in zip(p_boxes, p_confs):
                        det_list.append([int(pb[0]), int(pb[1]), int(pb[2]), int(pb[3]), float(pc)])

                deduped = deduplicate_occupants(det_list, cw, ch)
                classified_dets, violations = analyze_spatial_violations(deduped, cw, ch)
                person_count = len(classified_dets)
                is_overloaded = person_count >= OVERLOAD_THRESHOLD
                has_protrusion = len(violations) > 0

                annotated = draw_rickshaw_annotations(crop, classified_dets, violations, person_count, is_overloaded)
                annotated_fname = f"annotated_{crop_fname}"
                annotated_path = os.path.join(ANNOTATED_DIR, annotated_fname)
                cv2.imwrite(annotated_path, annotated)

                record = {
                    "filename": crop_fname,
                    "video_stem": clean_stem,
                    "camera_view": camera_view,
                    "track_id": int(tid),
                    "view_idx": int(view_idx),
                    "frame_idx": int(frame_id),
                    "width": cw,
                    "height": ch,
                    "person_count": person_count,
                    "is_overloaded": int(is_overloaded),
                    "has_protrusion": int(has_protrusion),
                    "violations": "; ".join(violations) if violations else "None",
                    "raw_rel_path": f"dataset_rickshaws/clean_crops/{crop_fname}",
                    "annotated_rel_path": f"rickshaw_overloading_batch_results/{annotated_fname}"
                }
                results_data.append(record)

        print(f"   -> Saved & evaluated {video_saved} full-view crops for {video_name}", flush=True)

    # Save CSV
    df = pd.DataFrame(results_data)
    df.to_csv(CSV_PATH, index=False)
    print(f"\n📊 Saved results CSV to: {CSV_PATH}")

    # Generate visualizers
    generate_annotated_html(results_data)
    generate_raw_html(results_data)
    update_model_review_hub(results_data)

    print("\n============================================================")
    print("✅ RICKSHAW EXTRACTION & EVALUATION COMPLETED")
    print(f"Total Full-View Crops: {len(results_data)}")
    overloaded = [r for r in results_data if r["is_overloaded"]]
    protrusions = [r for r in results_data if r["has_protrusion"]]
    compliant = [r for r in results_data if not r["is_overloaded"] and not r["has_protrusion"] and r["person_count"] > 0]
    print(f"🚨 Overloaded (>= {OVERLOAD_THRESHOLD}): {len(overloaded)}")
    print(f"⚠️ Protrusions: {len(protrusions)}")
    print(f"✅ Compliant Occupancy: {len(compliant)}")
    print("============================================================")


if __name__ == "__main__":
    main()
