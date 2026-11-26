"""
Batch Rickshaw Extraction & Overloading Pipeline Across All Videos
------------------------------------------------------------------
1. Discovers all videos in input/ (both Front and Back views).
2. Performs fast multi-object tracking for class 5 (rickshaw) using Models/object_detection.pt.
3. Crops clean, well-framed rickshaws with aspect ratio and size guards.
4. Applies cabin CLAHE contrast enhancement and occupant detection with Models/yolov8m.pt.
5. Performs spatial cabin violation analysis (overloading threshold >= 4, body protrusions).
6. Draws annotated bounding boxes with color-coded banners.
7. Saves results and generates an interactive review visualizer.
"""

import os
import sys
import time
import json
import re
import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

# Fix Windows console encoding
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.normpath(os.path.join(SCRIPT_DIR, ".."))
INPUT_DIR = os.path.join(PROJECT_ROOT, "input")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")

MODEL_DETECTION = os.path.join(PROJECT_ROOT, "Models", "object_detection.pt")
MODEL_PERSON = os.path.join(PROJECT_ROOT, "Models", "yolov8m.pt")

CROPS_DIR = os.path.join(OUTPUT_DIR, "dataset_rickshaws", "images")
RESULTS_DIR = os.path.join(OUTPUT_DIR, "rickshaw_overloading_batch_results")
HTML_PATH = os.path.join(OUTPUT_DIR, "rickshaw_overloading_batch_visualizer.html")
CSV_PATH = os.path.join(OUTPUT_DIR, "rickshaw_overloading_batch_results.csv")

os.makedirs(CROPS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

OVERLOAD_THRESHOLD = 4  # Standard Karachi rickshaw legal capacity is driver + 3 passengers = 4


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
        bw, bh = x2 - x1, y2 - y1
        area = bw * bh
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
        bw = x2 - x1

        # Check left or right edge protrusion
        is_left_protrusion = (x1 < 0.08 * crop_w) and (cx < 0.22 * crop_w)
        is_right_protrusion = (x2 > 0.92 * crop_w) and (cx > 0.78 * crop_w)

        if is_left_protrusion:
            zone = "protrusion_left"
            violations.append("Passenger protruding on Left edge")
        elif is_right_protrusion:
            zone = "protrusion_right"
            violations.append("Passenger protruding on Right edge")
        elif cx < 0.35 * crop_w:
            zone = "driver_zone"
        else:
            zone = "cabin_zone"

        classified.append((d, zone))

    return classified, violations


def draw_rickshaw_annotations(img, classified_dets, violations, person_count, is_overloaded):
    annotated = img.copy()
    h, w = annotated.shape[:2]

    color_map = {
        "driver_zone": (0, 220, 0),       # Green
        "cabin_zone": (240, 160, 0),      # Blue
        "protrusion_left": (0, 0, 255),   # Red
        "protrusion_right": (0, 0, 255)   # Red
    }

    for idx, (det, zone) in enumerate(classified_dets):
        x1, y1, x2, y2, conf = det
        color = color_map.get(zone, (200, 200, 200))
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)

        lbl = f"#{idx+1} {zone[:10]} ({conf*100:.0f}%)"
        (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 2)
        cv2.rectangle(annotated, (x1, max(0, y1 - 20)), (x1 + tw + 6, y1), color, -1)
        cv2.putText(annotated, lbl, (x1 + 3, max(15, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 0, 0), 2)

    # Status Banner
    banner_h = 38
    has_protrusion = len(violations) > 0
    if is_overloaded or has_protrusion:
        bg = (0, 0, 220)  # Red
        if is_overloaded and has_protrusion:
            text = f"OVERLOADED ({person_count} PERSONS) + PROTRUSION"
        elif is_overloaded:
            text = f"OVERLOADED ({person_count} PERSONS >= {OVERLOAD_THRESHOLD})"
        else:
            text = f"SPATIAL PROTRUSION ({len(violations)} HANGING OUTSIDE)"
    elif person_count >= 3:
        bg = (180, 110, 15)  # Amber
        text = f"NORMAL / FULL CABIN ({person_count} OCCUPANTS)"
    elif person_count in (1, 2):
        bg = (30, 140, 30)  # Green
        text = f"NORMAL OCCUPANCY ({person_count} OCCUPANTS)"
    else:
        bg = (55, 55, 70)
        text = f"EMPTY / UNTRACKED CABIN (0 OCCUPANTS)"

    banner = np.zeros((banner_h, w, 3), dtype=np.uint8)
    banner[:] = bg
    cv2.putText(banner, text, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2)

    return np.vstack([banner, annotated])


def generate_rickshaw_html(results_data):
    total = len(results_data)
    overloaded = [r for r in results_data if r["is_overloaded"]]
    protrusions = [r for r in results_data if r["has_protrusion"]]
    normal = [r for r in results_data if not r["is_overloaded"] and not r["has_protrusion"] and r["person_count"] > 0]
    zeros = [r for r in results_data if r["person_count"] == 0]

    json_str = json.dumps(results_data)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Rickshaw Overloading & Occupancy Audit Visualizer</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap" rel="stylesheet">
  <style>
    :root {{
      --bg: #0b0f19;
      --card: rgba(18, 25, 41, 0.85);
      --border: rgba(255, 255, 255, 0.08);
      --accent: #f59e0b;
      --danger: #ef4444;
      --warning: #f59e0b;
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
    .card:hover {{ transform: translateY(-3px); border-color: rgba(245, 158, 11, 0.4); }}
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
    .tag.danger {{ background: rgba(239, 68, 68, 0.15); color: #fca5a5; border-color: rgba(239, 68, 68, 0.3); }}
    .tag.warning {{ background: rgba(245, 158, 11, 0.15); color: #fde68a; border-color: rgba(245, 158, 11, 0.3); }}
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
      <div class="badge">🛺</div>
      <div>
        <h1>Rickshaw Overloading & Occupancy Audit Visualizer</h1>
        <p>Interactive verification dashboard evaluating cabin occupancy, overcrowding, and passenger body protrusions</p>
      </div>
    </div>
  </header>

  <section class="kpi-grid">
    <div class="kpi-card">
      <span class="kpi-label">Total Evaluated Rickshaws</span>
      <span class="kpi-val">{total}</span>
    </div>
    <div class="kpi-card">
      <span class="kpi-label">Overloaded (>= {OVERLOAD_THRESHOLD} Persons)</span>
      <span class="kpi-val danger">{len(overloaded)}</span>
    </div>
    <div class="kpi-card">
      <span class="kpi-label">Spatial Protrusions</span>
      <span class="kpi-val warning">{len(protrusions)}</span>
    </div>
    <div class="kpi-card">
      <span class="kpi-label">Normal Occupancy</span>
      <span class="kpi-val success">{len(normal)}</span>
    </div>
  </section>

  <div class="controls">
    <div class="filter-group">
      <button class="btn active" onclick="setFilter('all')">All Rickshaws ({total})</button>
      <button class="btn btn-danger" onclick="setFilter('overload')">🚨 Overloaded ({len(overloaded)})</button>
      <button class="btn btn-warning" onclick="setFilter('protrusion')">⚠️ Protrusions ({len(protrusions)})</button>
      <button class="btn btn-success" onclick="setFilter('normal')">✅ Normal ({len(normal)})</button>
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
        if (currentFilter === 'overload' && !d.is_overloaded) return false;
        if (currentFilter === 'protrusion' && !d.has_protrusion) return false;
        if (currentFilter === 'normal' && (d.is_overloaded || d.has_protrusion || d.person_count === 0)) return false;
        if (currentFilter === 'zero' && d.person_count !== 0) return false;
        if (q && !d.filename.toLowerCase().includes(q) && !d.video_stem.toLowerCase().includes(q) && !String(d.track_id).includes(q)) return false;
        return true;
      }});

      filtered.forEach(d => {{
        const isViol = d.is_overloaded || d.has_protrusion;
        const card = document.createElement('div');
        card.className = 'card' + (isViol ? ' violation' : '');
        card.innerHTML = `
          <div class="img-wrap" onclick="openModal('${{d.annotated_rel_path}}')">
            <img src="${{d.annotated_rel_path}}" loading="lazy" alt="Rickshaw Crop">
          </div>
          <div class="card-body">
            <div class="card-meta">
              <span>Track ID: #${{d.track_id}}</span>
              <span class="tag ${{isViol ? 'danger' : 'success'}}">
                ${{d.is_overloaded ? '🚨 OVERLOADED' : (d.has_protrusion ? '⚠️ PROTRUSION' : '✅ NORMAL')}}
              </span>
            </div>
            <div class="tags">
              <span class="tag">Occupants: ${{d.person_count}}</span>
              <span class="tag">${{d.video_stem}}</span>
              <span class="tag">Frame #${{d.frame_idx}}</span>
              ${{d.has_protrusion ? '<span class="tag danger">Protrusion</span>' : ''}}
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
    print(f"✅ Generated Rickshaw Visualizer: {HTML_PATH}", flush=True)


def main():
    print("=" * 70, flush=True)
    print("🛺 BATCH RICKSHAW EXTRACTION & OVERLOADING PIPELINE", flush=True)
    print("=" * 70, flush=True)

    all_videos = sorted([
        f for f in os.listdir(INPUT_DIR)
        if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv"))
    ])

    print(f"Found {len(all_videos)} video(s) in {INPUT_DIR}", flush=True)

    print(f"Loading Primary Vehicle Detector ({MODEL_DETECTION})...", flush=True)
    detector = YOLO(MODEL_DETECTION)
    print(f"Loading Person Detector ({MODEL_PERSON})...", flush=True)
    person_model = YOLO(MODEL_PERSON)

    results_data = []
    frame_step = 5
    max_crops_per_id = 3
    max_frames_per_video = 1500  # Scan up to 1500 frames (~30-50s) per video for rapid execution

    for v_idx, video_name in enumerate(all_videos, 1):
        video_path = os.path.join(INPUT_DIR, video_name)
        video_stem = os.path.splitext(video_name)[0]
        clean_stem = re.sub(r'[^\w\-]', '_', video_stem)

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            continue

        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

        scan_limit = min(total_frames, max_frames_per_video)
        print(f"\n[{v_idx}/{len(all_videos)}] Scanning: {video_name} ({orig_w}x{orig_h}, {scan_limit} frames)...", flush=True)

        # High-Speed Optimized Downsampling for Fast CPU Tracking (640px width)
        small_w = 640
        small_h = int(orig_h * (640.0 / orig_w))
        if small_h % 32 != 0:
            small_h = ((small_h // 32) + 1) * 32
        scale_x = small_w / orig_w
        scale_y = small_h / orig_h
        inv_scale_x = 1.0 / scale_x
        inv_scale_y = 1.0 / scale_y

        saved_per_id = {}
        last_positions = {}
        frame_idx = 0
        video_saved = 0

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
                if saved_per_id.get(tid, 0) >= max_crops_per_id:
                    continue

                x1 = int(box[0] * inv_scale_x)
                y1 = int(box[1] * inv_scale_y)
                x2 = int(box[2] * inv_scale_x)
                y2 = int(box[3] * inv_scale_y)
                bw = x2 - x1
                bh = y2 - y1

                # Validity checks
                if bw < 140 or bh < 140 or bw > 1400 or bh > 1400:
                    continue
                aspect_ratio = bw / max(1, bh)
                if aspect_ratio < 0.40 or aspect_ratio > 1.80:
                    continue

                # Movement check
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                if tid in last_positions:
                    pcx, pcy = last_positions[tid]
                    if np.hypot(cx - pcx, cy - pcy) < 35:
                        continue
                last_positions[tid] = (cx, cy)

                # Crop with tight padding
                pad_x = min(30, int(bw * 0.08))
                pad_y = min(30, int(bh * 0.08))
                x1p = max(0, x1 - pad_x)
                x2p = min(orig_w, x2 + pad_x)
                y1p = max(0, y1 - pad_y)
                y2p = min(orig_h, y2 + pad_y)

                crop = frame[y1p:y2p, x1p:x2p]
                if crop.size == 0:
                    continue

                # Sharpness check
                sh = compute_sharpness(crop)
                if sh < 35.0:
                    continue

                crop_fname = f"rickshaw_{clean_stem}_id{tid}_f{frame_idx}.jpg"
                crop_path = os.path.join(CROPS_DIR, crop_fname)
                cv2.imwrite(crop_path, crop)
                saved_per_id[tid] = saved_per_id.get(tid, 0) + 1
                video_saved += 1

                # Now evaluate occupants on this rickshaw crop
                ch, cw = crop.shape[:2]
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

                # Draw annotations
                annotated = draw_rickshaw_annotations(crop, classified_dets, violations, person_count, is_overloaded)
                annotated_fname = f"annotated_{crop_fname}"
                annotated_path = os.path.join(RESULTS_DIR, annotated_fname)
                cv2.imwrite(annotated_path, annotated)

                record = {
                    "filename": crop_fname,
                    "video_stem": clean_stem,
                    "track_id": int(tid),
                    "frame_idx": int(frame_idx),
                    "person_count": person_count,
                    "is_overloaded": int(is_overloaded),
                    "has_protrusion": int(has_protrusion),
                    "violations": "; ".join(violations) if violations else "None",
                    "annotated_rel_path": f"rickshaw_overloading_batch_results/{annotated_fname}"
                }
                results_data.append(record)

        cap.release()
        print(f"   -> Extracted & evaluated {video_saved} rickshaw crops from {video_name}", flush=True)

    # Save CSV
    df_res = pd.DataFrame(results_data)
    df_res.to_csv(CSV_PATH, index=False)
    print(f"\n📊 Saved results CSV to: {CSV_PATH}", flush=True)

    # Summary
    overloaded = df_res[df_res["is_overloaded"] == 1]
    protrusions = df_res[df_res["has_protrusion"] == 1]
    normal = df_res[(df_res["is_overloaded"] == 0) & (df_res["has_protrusion"] == 0) & (df_res["person_count"] > 0)]

    print("\n" + "=" * 50, flush=True)
    print("📈 RICKSHAW OCCUPANCY AUDIT SUMMARY", flush=True)
    print("=" * 50, flush=True)
    print(f"Total Evaluated Rickshaws : {len(df_res)}", flush=True)
    print(f"🚨 Overloaded (>= {OVERLOAD_THRESHOLD})       : {len(overloaded)} ({len(overloaded)/max(1, len(df_res))*100:.1f}%)", flush=True)
    print(f"⚠️ Spatial Protrusions   : {len(protrusions)} ({len(protrusions)/max(1, len(df_res))*100:.1f}%)", flush=True)
    print(f"✅ Normal Occupancy       : {len(normal)} ({len(normal)/max(1, len(df_res))*100:.1f}%)", flush=True)
    print("=" * 50, flush=True)

    generate_rickshaw_html(results_data)


if __name__ == "__main__":
    main()
