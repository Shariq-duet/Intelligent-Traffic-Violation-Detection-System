"""
Run Installed Helmet Model on All Bike Crops & Generate Review Gallery
======================================================================
1. Runs Models/helmet.pt at conf=0.35 on all 1,203 motorcycle crops across all videos.
2. Exports predictions to review/helmet_predictions.csv.
3. Generates annotated crops in review/annotated_crops/.
4. Builds review/helmet_gallery.html with interactive filters and click-to-zoom.
"""

import os
import sys
import re
import csv
import json
import cv2
import pandas as pd
from collections import defaultdict, Counter
from ultralytics import YOLO

# Fix Windows console encoding
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.normpath(os.path.join(SCRIPT_DIR, ".."))

MODEL_PATH = os.path.join(PROJECT_ROOT, "Models", "helmet.pt")
CROPS_DIR = os.path.join(PROJECT_ROOT, "output", "dataset_helmet", "images")
REVIEW_DIR = os.path.join(PROJECT_ROOT, "review")
ANNOTATED_DIR = os.path.join(REVIEW_DIR, "annotated_crops")
CSV_PATH = os.path.join(REVIEW_DIR, "helmet_predictions.csv")
HTML_PATH = os.path.join(REVIEW_DIR, "helmet_gallery.html")

CONF_THRES = 0.35


def parse_metadata(filename: str):
    stem = os.path.splitext(os.path.basename(filename))[0]
    m = re.match(r"^(.*?)_bike_id0*(\d+)_f0*(\d+)", stem)
    if m:
        return m.group(1), int(m.group(2)), int(m.group(3))
    m2 = re.match(r"^(.*?)_id0*(\d+)_f0*(\d+)", stem)
    if m2:
        return m2.group(1), int(m2.group(2)), int(m2.group(3))
    return stem, 0, 0


def main():
    print("=" * 80)
    print("🚀 RUNNING HELMET MODEL INFERENCE & BUILDING GALLERY")
    print("=" * 80)
    print(f"📦 Model:         {MODEL_PATH}")
    print(f"📁 Crops Source:  {CROPS_DIR}")
    print(f"📊 Predictions:   {CSV_PATH}")
    print(f"🌐 Gallery HTML:  {HTML_PATH}")

    if not os.path.exists(MODEL_PATH):
        print(f"❌ Error: Model not found at {MODEL_PATH}")
        sys.exit(1)
    if not os.path.exists(CROPS_DIR):
        print(f"❌ Error: Crops directory not found at {CROPS_DIR}")
        sys.exit(1)

    os.makedirs(REVIEW_DIR, exist_ok=True)
    os.makedirs(ANNOTATED_DIR, exist_ok=True)

    print("\n⏳ Loading YOLO model...")
    model = YOLO(MODEL_PATH)
    print(f"✅ Loaded model. Classes: {model.names}")

    crop_files = sorted(os.listdir(CROPS_DIR))
    print(f"📸 Found {len(crop_files)} motorcycle crops to evaluate.")

    predictions_records = []
    gallery_items = []
    video_class_counts = defaultdict(Counter)

    for idx, fname in enumerate(crop_files, start=1):
        if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        crop_full_path = os.path.join(CROPS_DIR, fname)
        video_stem, track_id, frame_idx = parse_metadata(fname)

        img = cv2.imread(crop_full_path)
        if img is None:
            continue
        h, w = img.shape[:2]
        annotated_img = img.copy()

        results = model.predict(img, conf=CONF_THRES, verbose=False)
        r = results[0]
        boxes = r.boxes

        crop_predicted_classes = []

        if len(boxes) == 0:
            # Record crop with no detection
            predictions_records.append({
                "crop_path": os.path.normpath(crop_full_path).replace("\\", "/"),
                "video_stem": video_stem,
                "track_id": track_id,
                "frame_index": frame_idx,
                "predicted_class": "None",
                "confidence": 0.0,
                "box_x1": 0.0,
                "box_y1": 0.0,
                "box_x2": 0.0,
                "box_y2": 0.0,
            })
            video_class_counts[video_stem]["None"] += 1
            crop_predicted_classes.append("None")
        else:
            for b in boxes:
                cls_id = int(b.cls[0])
                raw_name = model.names[cls_id]
                # Normalize name to WithHelmet / WithoutHelmet
                if "without" in raw_name.lower():
                    cls_name = "WithoutHelmet"
                else:
                    cls_name = "WithHelmet"

                conf = float(b.conf[0])
                x1, y1, x2, y2 = b.xyxy[0].tolist()

                predictions_records.append({
                    "crop_path": os.path.normpath(crop_full_path).replace("\\", "/"),
                    "video_stem": video_stem,
                    "track_id": track_id,
                    "frame_index": frame_idx,
                    "predicted_class": cls_name,
                    "confidence": round(conf, 4),
                    "box_x1": round(x1, 1),
                    "box_y1": round(y1, 1),
                    "box_x2": round(x2, 1),
                    "box_y2": round(y2, 1),
                })

                crop_predicted_classes.append(cls_name)
                video_class_counts[video_stem][cls_name] += 1

                # Draw bounding box
                # Red for WithoutHelmet, Green for WithHelmet
                if cls_name == "WithoutHelmet":
                    color = (0, 0, 220)      # BGR Red
                    bg_color = (0, 0, 180)
                else:
                    color = (0, 190, 0)      # BGR Green
                    bg_color = (0, 150, 0)

                ix1, iy1, ix2, iy2 = int(x1), int(y1), int(x2), int(y2)
                cv2.rectangle(annotated_img, (ix1, iy1), (ix2, iy2), color, 3)

                label_text = f"{cls_name} {conf:.2f}"
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = max(0.45, min(0.75, w / 400.0))
                thickness = 2
                (tw, th), baseline = cv2.getTextSize(label_text, font, font_scale, thickness)

                ty1 = max(0, iy1 - th - baseline - 4)
                ty2 = iy1
                cv2.rectangle(annotated_img, (ix1, ty1), (ix1 + tw + 6, ty2), bg_color, -1)
                cv2.putText(annotated_img, label_text, (ix1 + 3, iy1 - baseline - 2), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)

        # Save annotated image
        annotated_filename = f"pred_{fname}"
        annotated_path = os.path.join(ANNOTATED_DIR, annotated_filename)
        cv2.imwrite(annotated_path, annotated_img, [cv2.IMWRITE_JPEG_QUALITY, 93])

        # Gallery item summary
        unique_classes = set(crop_predicted_classes)
        if "WithoutHelmet" in unique_classes and "WithHelmet" in unique_classes:
            tag = "Mixed"
        elif "WithoutHelmet" in unique_classes:
            tag = "WithoutHelmet"
        elif "WithHelmet" in unique_classes:
            tag = "WithHelmet"
        else:
            tag = "None"

        gallery_items.append({
            "filename": fname,
            "annotated_rel": f"annotated_crops/{annotated_filename}",
            "original_rel": f"../output/dataset_helmet/images/{fname}",
            "video_stem": video_stem,
            "track_id": track_id,
            "frame_idx": frame_idx,
            "tag": tag,
            "box_count": len(boxes),
            "classes_str": ", ".join(crop_predicted_classes) if crop_predicted_classes != ["None"] else "No Detections",
        })

        if idx % 200 == 0 or idx == len(crop_files):
            print(f"  Processed {idx}/{len(crop_files)} crops...")

    # Write predictions CSV
    df_preds = pd.DataFrame(predictions_records)
    df_preds.to_csv(CSV_PATH, index=False)
    print(f"\n✅ Wrote {len(df_preds)} prediction rows to {CSV_PATH}")

    # Build Interactive HTML Gallery
    generate_gallery_html(gallery_items, video_class_counts, HTML_PATH)
    print(f"✅ Generated Interactive Gallery at {HTML_PATH}")

    # Print Summary Table
    print("\n" + "=" * 80)
    print("📊 INFERENCE SUMMARY: PER-CLASS COUNTS PER VIDEO")
    print("=" * 80)
    print(f"{'Video Stem':<32} | {'WithoutHelmet':<14} | {'WithHelmet':<12} | {'None / Missed':<14}")
    print("-" * 80)

    tot_wo = 0
    tot_w = 0
    tot_none = 0

    for v in sorted(video_class_counts.keys()):
        wo = video_class_counts[v]["WithoutHelmet"]
        w = video_class_counts[v]["WithHelmet"]
        no = video_class_counts[v]["None"]
        tot_wo += wo
        tot_w += w
        tot_none += no
        print(f"{v:<32} | {wo:<14} | {w:<12} | {no:<14}")

    print("-" * 80)
    print(f"{'TOTAL':<32} | {tot_wo:<14} | {tot_w:<12} | {tot_none:<14}")
    print(f"\nTotal Crops Processed: {len(crop_files)}")
    print(f"Total Detected Occupants: {tot_wo + tot_w} (Without: {tot_wo}, With: {tot_w})")
    print("=" * 80)


def generate_gallery_html(items, video_counts, html_path):
    all_videos = sorted(list(video_counts.keys()))
    items_json = json.dumps(items)

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>Helmet Detection Predictions Gallery</title>
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <style>
    :root {{
      --bg: #0f172a;
      --card-bg: #1e293b;
      --border: #334155;
      --text: #f8fafc;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --danger: #ef4444;
      --success: #22c55e;
      --warning: #f59e0b;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      background: var(--bg);
      color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      padding: 24px;
      line-height: 1.5;
    }}
    header {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 16px;
      margin-bottom: 24px;
      padding-bottom: 20px;
      border-bottom: 1px solid var(--border);
    }}
    h1 {{ font-size: 24px; font-weight: 700; color: #fff; }}
    .subtitle {{ font-size: 14px; color: var(--muted); margin-top: 4px; }}
    .controls {{
      display: flex;
      flex-wrap: wrap;
      gap: 12px;
      background: var(--card-bg);
      padding: 16px;
      border-radius: 12px;
      border: 1px solid var(--border);
      margin-bottom: 24px;
      align-items: center;
    }}
    .filter-group {{
      display: flex;
      align-items: center;
      gap: 8px;
    }}
    label {{ font-size: 13px; font-weight: 600; color: var(--muted); text-transform: uppercase; letter-spacing: 0.5px; }}
    select, input {{
      background: #0f172a;
      color: #fff;
      border: 1px solid var(--border);
      padding: 8px 12px;
      border-radius: 8px;
      font-size: 14px;
      outline: none;
    }}
    select:focus, input:focus {{ border-color: var(--accent); }}
    .btn {{
      background: var(--accent);
      color: #0f172a;
      border: none;
      padding: 8px 16px;
      border-radius: 8px;
      font-weight: 600;
      cursor: pointer;
      font-size: 13px;
    }}
    .counter-badge {{
      background: #334155;
      padding: 4px 10px;
      border-radius: 20px;
      font-size: 13px;
      font-weight: 600;
    }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(280px, 1fr));
      gap: 18px;
    }}
    .card {{
      background: var(--card-bg);
      border-radius: 12px;
      border: 1px solid var(--border);
      overflow: hidden;
      display: flex;
      flex-direction: column;
      transition: transform 0.15s ease, border-color 0.15s ease;
      cursor: pointer;
    }}
    .card:hover {{
      transform: translateY(-3px);
      border-color: var(--accent);
    }}
    .img-wrap {{
      width: 100%;
      height: 240px;
      background: #000;
      display: flex;
      align-items: center;
      justify-content: center;
      overflow: hidden;
      position: relative;
    }}
    .img-wrap img {{
      max-width: 100%;
      max-height: 100%;
      object-fit: contain;
      transition: transform 0.2s;
    }}
    .card-body {{
      padding: 12px 14px;
      font-size: 13px;
      display: flex;
      flex-direction: column;
      gap: 6px;
    }}
    .badge {{
      display: inline-block;
      padding: 2px 8px;
      border-radius: 6px;
      font-size: 12px;
      font-weight: 600;
      width: fit-content;
    }}
    .badge-WithoutHelmet {{ background: rgba(239, 68, 68, 0.2); color: #f87171; border: 1px solid rgba(239, 68, 68, 0.4); }}
    .badge-WithHelmet {{ background: rgba(34, 197, 94, 0.2); color: #4ade80; border: 1px solid rgba(34, 197, 94, 0.4); }}
    .badge-Mixed {{ background: rgba(245, 158, 11, 0.2); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.4); }}
    .badge-None {{ background: rgba(148, 163, 184, 0.2); color: #cbd5e1; border: 1px solid rgba(148, 163, 184, 0.4); }}
    .meta-line {{ display: flex; justify-content: space-between; color: var(--muted); font-size: 12px; }}

    /* Lightbox Modal */
    .modal {{
      display: none;
      position: fixed;
      z-index: 1000;
      top: 0; left: 0; width: 100vw; height: 100vh;
      background: rgba(0, 0, 0, 0.92);
      backdrop-filter: blur(8px);
      align-items: center;
      justify-content: center;
      flex-direction: column;
    }}
    .modal.active {{ display: flex; }}
    .modal-img-container {{
      max-width: 90vw;
      max-height: 80vh;
      position: relative;
      overflow: hidden;
      display: flex;
      align-items: center;
      justify-content: center;
      cursor: zoom-in;
    }}
    .modal-img-container.zoomed {{
      cursor: zoom-out;
      overflow: auto;
    }}
    .modal-img {{
      max-width: 100%;
      max-height: 80vh;
      object-fit: contain;
      border-radius: 8px;
      transition: transform 0.2s ease;
    }}
    .modal-img.zoomed-in {{
      max-width: none;
      max-height: none;
      transform: scale(2.2);
    }}
    .modal-caption {{
      margin-top: 16px;
      color: #fff;
      font-size: 14px;
      text-align: center;
      background: var(--card-bg);
      padding: 8px 16px;
      border-radius: 20px;
    }}
    .modal-close {{
      position: absolute;
      top: 24px; right: 32px;
      color: #fff;
      font-size: 32px;
      font-weight: bold;
      cursor: pointer;
    }}
  </style>
</head>
<body>

  <header>
    <div>
      <h1>🏍️ Motorcycle Helmet Prediction Audit Gallery</h1>
      <div class="subtitle">Inspecting 1,203 Motorcycle Crops with Installed Model (Models/helmet.pt) at conf=0.35</div>
    </div>
    <div class="counter-badge" id="visibleCount">Showing 1203 / 1203 crops</div>
  </header>

  <div class="controls">
    <div class="filter-group">
      <label>Prediction</label>
      <select id="classFilter" onchange="applyFilters()">
        <option value="ALL">All Categories</option>
        <option value="WithoutHelmet">Without Helmet</option>
        <option value="WithHelmet">With Helmet</option>
        <option value="Mixed">Mixed (Both With & Without)</option>
        <option value="None">None (No Detections)</option>
      </select>
    </div>

    <div class="filter-group">
      <label>Video</label>
      <select id="videoFilter" onchange="applyFilters()">
        <option value="ALL">All Videos ({len(all_videos)})</option>
        {''.join(f'<option value="{v}">{v}</option>' for v in all_videos)}
      </select>
    </div>

    <div class="filter-group">
      <label>Search Track / File</label>
      <input type="text" id="searchInput" placeholder="e.g. id0523 or evening" oninput="applyFilters()">
    </div>

    <button class="btn" onclick="resetFilters()">Reset</button>
  </div>

  <div class="grid" id="cropGrid"></div>

  <!-- Lightbox Modal -->
  <div class="modal" id="modal" onclick="closeModal(event)">
    <span class="modal-close" onclick="closeModal(event)">&times;</span>
    <div class="modal-img-container" id="modalImgContainer" onclick="toggleZoom(event)">
      <img class="modal-img" id="modalImg" src="">
    </div>
    <div class="modal-caption" id="modalCaption"></div>
  </div>

  <script>
    const items = {items_json};
    const grid = document.getElementById('cropGrid');
    const visibleCount = document.getElementById('visibleCount');

    function renderGrid(filtered) {{
      grid.innerHTML = '';
      visibleCount.innerText = `Showing ${{filtered.length}} / ${{items.length}} crops`;

      filtered.forEach(it => {{
        const card = document.createElement('div');
        card.className = 'card';
        card.onclick = () => openModal(it);

        card.innerHTML = `
          <div class="img-wrap">
            <img src="${{it.annotated_rel}}" alt="${{it.filename}}" loading="lazy">
          </div>
          <div class="card-body">
            <span class="badge badge-${{it.tag}}">${{it.tag}} (${{it.box_count}} box)</span>
            <div style="font-weight: 600; font-size: 13px;">${{it.filename}}</div>
            <div class="meta-line">
              <span>Track ID: <b>#${{it.track_id}}</b></span>
              <span>Frame: <b>${{it.frame_idx}}</b></span>
            </div>
            <div class="meta-line">
              <span>${{it.video_stem}}</span>
            </div>
          </div>
        `;
        grid.appendChild(card);
      }});
    }}

    function applyFilters() {{
      const cls = document.getElementById('classFilter').value;
      const vid = document.getElementById('videoFilter').value;
      const query = document.getElementById('searchInput').value.trim().toLowerCase();

      const filtered = items.filter(it => {{
        if (cls !== 'ALL') {{
          if (cls === 'Mixed' && it.tag !== 'Mixed') return false;
          if (cls !== 'Mixed' && it.tag !== cls) return false;
        }}
        if (vid !== 'ALL' && it.video_stem !== vid) return false;
        if (query) {{
          const str = `${{it.filename}} ${{it.video_stem}} ${{it.track_id}}`.toLowerCase();
          if (!str.includes(query)) return false;
        }}
        return true;
      }});

      renderGrid(filtered);
    }}

    function resetFilters() {{
      document.getElementById('classFilter').value = 'ALL';
      document.getElementById('videoFilter').value = 'ALL';
      document.getElementById('searchInput').value = '';
      applyFilters();
    }}

    // Modal / Zoom Logic
    const modal = document.getElementById('modal');
    const modalImg = document.getElementById('modalImg');
    const modalCaption = document.getElementById('modalCaption');
    const modalContainer = document.getElementById('modalImgContainer');

    function openModal(item) {{
      modalImg.src = item.annotated_rel;
      modalCaption.innerHTML = `<b>${{item.filename}}</b> &bull; Video: ${{item.video_stem}} &bull; Track: #${{item.track_id}} &bull; Predictions: ${{item.classes_str}} (Click image to zoom)`;
      modal.classList.add('active');
      modalImg.classList.remove('zoomed-in');
      modalContainer.classList.remove('zoomed');
    }}

    function closeModal(e) {{
      if (e.target === modal || e.target.classList.contains('modal-close')) {{
        modal.classList.remove('active');
      }}
    }}

    function toggleZoom(e) {{
      e.stopPropagation();
      modalImg.classList.toggle('zoomed-in');
      modalContainer.classList.toggle('zoomed');
    }}

    document.addEventListener('keydown', (e) => {{
      if (e.key === 'Escape') modal.classList.remove('active');
    }});

    // Initial render
    renderGrid(items);
  </script>
</body>
</html>
"""
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html_content)


if __name__ == "__main__":
    main()
