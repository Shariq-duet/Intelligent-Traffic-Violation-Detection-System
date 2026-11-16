"""
High-Precision Seatbelt Dataset Extractor
------------------------------------------
Extracts high-resolution, front-facing car crops for seatbelt violation dataset training.

Key Features & Quality Rules:
1. Video Selection:
   - Scans input/ for videos containing 'dataset' in the filename (customizable via --video-filter or --all-videos).
   - STRICT FRONT-VIEW FILTER: Only processes 'Front' videos (ignores 'Back' videos since seatbelts are invisible from rear).
2. Anti-Garbage & Quality Filters:
   - Eliminates "Too Back Out" (far away in distance): Enforces min width (>=320px) and min height (>=260px in 4K).
   - Eliminates "Too Close Up" (truncated / exiting frame): Discards crops touching frame borders (x1<30, y1<40, y2>H-50)
     or occupying >60% width / >70% height / >35% frame area.
   - Motion Blur Filter: Discards blurry crops with Laplacian variance < 55.0.
   - Aspect Ratio Filter: Enforces standard car proportions (0.65 <= W/H <= 2.2).
   - Adaptive Windshield Framing: Proportionate 8% horizontal and 12% upper vertical padding to guarantee full windshield & roofline view.
   - Spatial Diversity: Max 2 sharpest, non-redundant crops per vehicle track ID (moved >=60px).
3. Deliverables:
   - High-quality JPEG crops in output/dataset_seatbelt/images/
   - Complete metadata catalog in output/dataset_seatbelt/manifest.csv
   - Modern interactive HTML audit visualizer in output/dataset_seatbelt/visualizer.html
"""

import os
import sys
import re
import csv
import json
import time
import argparse
import cv2
import numpy as np
from ultralytics import YOLO

# Fix Windows console encoding for Unicode/emojis
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.normpath(os.path.join(SCRIPT_DIR, ".."))

INPUT_DIR = os.path.join(PROJECT_ROOT, "input")
OUTPUT_BASE = os.path.join(PROJECT_ROOT, "output", "dataset_seatbelt")
IMAGES_DIR = os.path.join(OUTPUT_BASE, "images")
MANIFEST_PATH = os.path.join(OUTPUT_BASE, "manifest.csv")
HTML_PATH = os.path.join(OUTPUT_BASE, "visualizer.html")
MODEL_PATH = os.path.join(PROJECT_ROOT, "Models", "object_detection.pt")

CAR_CLASSES = [1]  # 1 = car in object_detection.pt


def is_dataset_video(filename, pattern):
    """Check if video filename matches the dataset naming filter."""
    if pattern == "all" or not pattern:
        return True
    parts = [p.strip().lower() for p in re.split(r'[,|]', pattern) if p.strip()]
    return any(p in filename.lower() for p in parts)


def is_front_video(filename):
    """Seatbelts are only visible through the front windshield."""
    name_lower = filename.lower()
    return "front" in name_lower and "back" not in name_lower


def compute_sharpness(img_bgr):
    """Compute Laplacian variance to detect motion blur or out-of-focus frames."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def generate_seatbelt_html(records, html_path):
    """Generate modern, interactive audit dashboard for the extracted seatbelt crops."""
    total_crops = len(records)
    unique_vehicles = len(set(f"{r['video_stem']}_{r['track_id']}" for r in records))
    avg_sharpness = round(np.mean([r["sharpness"] for r in records]), 1) if records else 0

    json_data = json.dumps(records)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Seatbelt Frontal Dataset Audit</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap" rel="stylesheet">
  <style>
    :root {{
      --bg: #090d16;
      --card: rgba(17, 24, 39, 0.85);
      --border: rgba(255, 255, 255, 0.08);
      --accent: #3b82f6;
      --text: #f3f4f6;
      --muted: #9ca3af;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: 'Inter', sans-serif;
      background: radial-gradient(circle at 50% 0%, #1e293b 0%, var(--bg) 75%);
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
      background: linear-gradient(135deg, #2563eb, #38bdf8); width: 56px; height: 56px;
      border-radius: 14px; display: flex; align-items: center; justify-content: center; font-size: 28px;
    }}
    .kpi-grid {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
      gap: 16px; margin-bottom: 24px;
    }}
    .kpi-card {{
      background: var(--card); border: 1px solid var(--border);
      border-radius: 14px; padding: 16px 20px; display: flex; flex-direction: column;
    }}
    .kpi-label {{ font-size: 11px; font-weight: 700; text-transform: uppercase; color: var(--muted); margin-bottom: 6px; }}
    .kpi-val {{ font-size: 26px; font-weight: 800; font-family: 'JetBrains Mono', monospace; color: #fff; }}
    .controls {{
      background: var(--card); border: 1px solid var(--border);
      border-radius: 14px; padding: 14px 20px; margin-bottom: 24px;
      display: flex; justify-content: space-between; align-items: center; gap: 16px;
    }}
    .search-input {{
      background: rgba(0,0,0,0.4); border: 1px solid var(--border);
      border-radius: 8px; padding: 8px 14px; color: #fff; font-size: 13px; outline: none; width: 320px;
    }}
    .grid {{
      display: grid; grid-template-columns: repeat(auto-fill, minmax(340px, 1fr)); gap: 20px;
    }}
    .card {{
      background: var(--card); border: 1px solid var(--border);
      border-radius: 14px; overflow: hidden; display: flex; flex-direction: column;
      transition: transform 0.2s, border-color 0.2s;
    }}
    .card:hover {{ transform: translateY(-3px); border-color: rgba(59, 130, 246, 0.4); }}
    .img-wrap {{ width: 100%; height: 250px; background: #000; overflow: hidden; cursor: zoom-in; }}
    .img-wrap img {{ width: 100%; height: 100%; object-fit: contain; }}
    .card-body {{ padding: 14px 16px; display: flex; flex-direction: column; gap: 8px; }}
    .card-meta {{ display: flex; justify-content: space-between; font-size: 13px; font-weight: 600; }}
    .tags {{ display: flex; gap: 6px; flex-wrap: wrap; }}
    .tag {{
      font-size: 11px; font-family: 'JetBrains Mono', monospace; padding: 2px 7px;
      border-radius: 4px; background: rgba(255,255,255,0.06); border: 1px solid rgba(255,255,255,0.08); color: var(--muted);
    }}
    .tag.highlight {{ color: #38bdf8; border-color: rgba(56, 189, 248, 0.3); }}
    .modal {{
      display: none; position: fixed; inset: 0; background: rgba(0,0,0,0.9);
      backdrop-filter: blur(8px); z-index: 9999; justify-content: center; align-items: center; padding: 24px;
    }}
    .modal.active {{ display: flex; }}
    .modal-img {{ max-width: 90vw; max-height: 85vh; border-radius: 10px; }}
  </style>
</head>
<body>
  <header class="header">
    <div class="header-title">
      <div class="badge">🚗</div>
      <div>
        <h1>Seatbelt Frontal Dataset Viewer</h1>
        <p>Zero-garbage frontal windshield crops extracted with strict size, sharpness, and trajectory filters</p>
      </div>
    </div>
  </header>

  <section class="kpi-grid">
    <div class="kpi-card">
      <span class="kpi-label">Total Clean Crops</span>
      <span class="kpi-val">{total_crops}</span>
    </div>
    <div class="kpi-card">
      <span class="kpi-label">Unique Frontal Cars</span>
      <span class="kpi-val">{unique_vehicles}</span>
    </div>
    <div class="kpi-card">
      <span class="kpi-label">Avg Laplacian Sharpness</span>
      <span class="kpi-val">{avg_sharpness}</span>
    </div>
  </section>

  <div class="controls">
    <input type="text" class="search-input" id="searchBox" placeholder="Search Vehicle ID or Video..." oninput="render()">
    <span style="font-size: 13px; color: var(--muted);">Click any image to enlarge</span>
  </div>

  <main class="grid" id="grid"></main>

  <div class="modal" id="modal" onclick="closeModal()">
    <img id="modalImg" class="modal-img" src="" alt="Enlarged crop">
  </div>

  <script>
    const DATA = {json_data};

    function render() {{
      const q = document.getElementById('searchBox').value.toLowerCase().trim();
      const grid = document.getElementById('grid');
      const filtered = DATA.filter(d => !q || d.video_stem.toLowerCase().includes(q) || d.track_id.toString().includes(q) || d.filename.toLowerCase().includes(q));

      grid.innerHTML = filtered.map(d => `
        <div class="card">
          <div class="img-wrap" onclick="openModal('${{d.rel_url}}')">
            <img src="${{d.rel_url}}" loading="lazy" alt="Car #${{d.track_id}}">
          </div>
          <div class="card-body">
            <div class="card-meta">
              <span>Car #${{d.track_id}}</span>
              <span style="color: var(--muted); font-size: 11px;">${{d.video_stem}}</span>
            </div>
            <div class="tags">
              <span class="tag highlight">${{d.crop_w}}x${{d.crop_h}}px</span>
              <span class="tag">Sharpness: ${{Math.round(d.sharpness)}}</span>
              <span class="tag">Frame ${{d.frame_idx}}</span>
            </div>
          </div>
        </div>
      `).join('');
    }}

    function openModal(src) {{
      document.getElementById('modalImg').src = src;
      document.getElementById('modal').classList.add('active');
    }}
    function closeModal() {{
      document.getElementById('modal').classList.remove('active');
    }}
    document.addEventListener('keydown', e => {{ if (e.key === 'Escape') closeModal(); }});
    render();
  </script>
</body>
</html>
"""
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)


def extract_seatbelt_dataset(video_filter="dataset", min_sharpness=55.0, frame_step=4, max_crops_per_car=2, max_frames=None):
    print("=" * 70, flush=True)
    print("🚗 HIGH-PRECISION SEATBELT FRONT-CAR DATASET EXTRACTOR", flush=True)
    print("=" * 70, flush=True)
    print(f"Input Directory    : {INPUT_DIR}", flush=True)
    print(f"Output Directory   : {IMAGES_DIR}", flush=True)
    print(f"Video Filter       : '{video_filter}' (Front views only)", flush=True)
    print(f"Sharpness Thresh   : >= {min_sharpness}", flush=True)
    print(f"Max Crops / Car    : {max_crops_per_car}", flush=True)
    print("=" * 70, flush=True)

    os.makedirs(IMAGES_DIR, exist_ok=True)

    # 1. Discover videos in input directory
    all_videos = sorted([
        f for f in os.listdir(INPUT_DIR)
        if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv"))
    ])

    if not all_videos:
        print(f"❌ No video files found in {INPUT_DIR}", flush=True)
        return

    # 2. Filter videos: Must match video_filter AND must be a FRONT video
    target_videos = []
    skipped_orientation = []
    skipped_filter = []

    for v in all_videos:
        if not is_dataset_video(v, video_filter):
            skipped_filter.append(v)
            continue
        if not is_front_video(v):
            skipped_orientation.append(v)
            continue
        target_videos.append(v)

    if skipped_filter:
        print(f"ℹ️ Skipped {len(skipped_filter)} video(s) not matching filter '{video_filter}'.", flush=True)
    if skipped_orientation:
        print(f"ℹ️ Skipped {len(skipped_orientation)} video(s) without 'Front' in filename (seatbelts invisible from rear):", flush=True)
        for s in skipped_orientation:
            print(f"   - {s}", flush=True)

    if not target_videos:
        print(f"\n⚠️ No matching 'Front' videos found for filter '{video_filter}'!", flush=True)
        print("Tip: If you want to process all available Front videos right now, run with --all-videos or --video-filter all", flush=True)
        return

    print(f"\n🎯 Found {len(target_videos)} candidate Front video(s) to process:", flush=True)
    for v in target_videos:
        print(f"   ▶ {v}", flush=True)

    # Load YOLO detection model
    print(f"\nLoading object detection model ({MODEL_PATH})...", flush=True)
    model = YOLO(MODEL_PATH)

    manifest_records = []
    html_records = []
    total_saved = 0

    for v_idx, video_name in enumerate(target_videos, 1):
        video_path = os.path.join(INPUT_DIR, video_name)
        video_stem = os.path.splitext(video_name)[0]
        clean_stem = re.sub(r'[^\w\-]', '_', video_stem)

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"❌ Could not open {video_path}", flush=True)
            continue

        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if max_frames and max_frames < total_frames:
            total_frames = max_frames
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

        print(f"\n[{v_idx}/{len(target_videos)}] Processing: {video_name} ({orig_w}x{orig_h}, {fps:.1f} fps, {total_frames} frames)", flush=True)

        saved_per_id = {}
        last_positions = {}

        # Optimized Downsampling for High-Speed Inference
        scale = 0.40
        small_w = int(orig_w * scale)
        small_h = int(orig_h * scale)
        inv_scale = 1.0 / scale

        frame_idx = 0
        video_saved = 0
        t0 = time.time()

        while True:
            ret = cap.grab()
            if not ret:
                break
            frame_idx += 1
            if max_frames and frame_idx > max_frames:
                break

            if frame_idx % frame_step != 0:
                continue

            ret, frame = cap.retrieve()
            if not ret or frame is None:
                continue

            # Downsample for fast tracking
            small = cv2.resize(frame, (small_w, small_h))
            results = model.track(
                small,
                tracker="botsort.yaml",
                persist=True,
                conf=0.25,
                classes=CAR_CLASSES,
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
                if saved_per_id.get(tid, 0) >= max_crops_per_car:
                    continue

                x1 = int(box[0] * inv_scale)
                y1 = int(box[1] * inv_scale)
                x2 = int(box[2] * inv_scale)
                y2 = int(box[3] * inv_scale)
                bw = x2 - x1
                bh = y2 - y1

                # 1. Edge cutoff guard: reject truncated vehicles entering or exiting
                if x1 < 30 or x2 > (orig_w - 30) or y1 < 40 or y2 > (orig_h - 50):
                    continue

                # 2. Size guard: Reject "too back out" (tiny) and "too close up" (screen-filling)
                # In 4K: min width 320px, min height 260px; max width 2200px, max height 1500px
                if bw < 320 or bh < 260:
                    continue
                if bw > 2200 or bh > 1500:
                    continue

                # Frame occupancy ratio: between 2.5% and 35% of total frame area
                box_area = bw * bh
                frame_area = orig_w * orig_h
                if (box_area / frame_area) < 0.025 or (box_area / frame_area) > 0.35:
                    continue

                # 3. Aspect Ratio Filter for Cars (0.65 to 2.2)
                aspect_ratio = bw / max(1, bh)
                if aspect_ratio < 0.65 or aspect_ratio > 2.2:
                    continue

                # 4. Movement distance check: must have moved >= 60px from previous crop of same ID
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                if tid in last_positions:
                    prev_cx, prev_cy = last_positions[tid]
                    if np.hypot(cx - prev_cx, cy - prev_cy) < 60:
                        continue

                # 5. Adaptive Front-Cabin Padding:
                # 8% width padding, 12% top padding (ensures windshield & roofline are intact), 4% bottom
                pad_x = min(60, max(20, int(bw * 0.08)))
                pad_y_top = min(75, max(25, int(bh * 0.12)))
                pad_y_bottom = min(30, max(10, int(bh * 0.04)))

                x1p = max(0, x1 - pad_x)
                x2p = min(orig_w, x2 + pad_x)
                y1p = max(0, y1 - pad_y_top)
                y2p = min(orig_h, y2 + pad_y_bottom)

                crop = frame[y1p:y2p, x1p:x2p]
                if crop.size == 0:
                    continue

                # 6. Sharpness Filter (Motion Blur Suppression)
                sharpness = compute_sharpness(crop)
                if sharpness < min_sharpness:
                    continue

                crop_h, crop_w = crop.shape[:2]
                filename = f"{clean_stem}_car_id{tid:04d}_f{frame_idx:06d}.jpg"
                crop_path = os.path.join(IMAGES_DIR, filename)

                cv2.imwrite(crop_path, crop, [cv2.IMWRITE_JPEG_QUALITY, 96])

                saved_per_id[tid] = saved_per_id.get(tid, 0) + 1
                last_positions[tid] = (cx, cy)
                video_saved += 1
                total_saved += 1

                rel_url = f"images/{filename}".replace("\\", "/")
                record = {
                    "filename": str(filename),
                    "video_stem": str(clean_stem),
                    "track_id": int(tid),
                    "frame_idx": int(frame_idx),
                    "crop_w": int(crop_w),
                    "crop_h": int(crop_h),
                    "sharpness": float(round(sharpness, 2)),
                    "aspect_ratio": float(round(aspect_ratio, 2)),
                    "rel_url": str(rel_url),
                    "crop_path": str(crop_path)
                }
                manifest_records.append(record)
                html_records.append(record)

            if frame_idx % 300 == 0:
                elapsed = time.time() - t0
                fps_proc = frame_idx / max(0.1, elapsed)
                print(f"   Frame {frame_idx}/{total_frames} ({fps_proc:.1f} fps) | Clean Crops: {video_saved}", flush=True)

        cap.release()
        print(f"   ✅ Saved {video_saved} pristine frontal car crops from {video_name}", flush=True)

    # Merge with existing manifest records if available so we append rather than overwrite
    all_manifest_records = []
    seen_filenames = set()
    if os.path.isfile(MANIFEST_PATH):
        try:
            with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    row["track_id"] = int(row["track_id"])
                    row["frame_idx"] = int(row["frame_idx"])
                    row["crop_w"] = int(row["crop_w"])
                    row["crop_h"] = int(row["crop_h"])
                    row["sharpness"] = float(row["sharpness"])
                    row["aspect_ratio"] = float(row["aspect_ratio"])
                    all_manifest_records.append(row)
                    seen_filenames.add(row.get("filename"))
        except Exception as e:
            print(f"⚠️ Could not read existing manifest: {e}")

    for r in manifest_records:
        if r["filename"] not in seen_filenames:
            all_manifest_records.append(r)
            seen_filenames.add(r["filename"])

    if all_manifest_records:
        with open(MANIFEST_PATH, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=[
                "filename", "video_stem", "track_id", "frame_idx",
                "crop_w", "crop_h", "sharpness", "aspect_ratio", "rel_url", "crop_path"
            ])
            writer.writeheader()
            writer.writerows(all_manifest_records)

        # Generate HTML Dashboard
        generate_seatbelt_html(all_manifest_records, HTML_PATH)

        print("\n" + "=" * 70, flush=True)
        print(f"🎉 SEATBELT DATASET EXTRACTION COMPLETE!", flush=True)
        print(f"Newly Saved Crops    : {total_saved}", flush=True)
        print(f"Total Combined Crops : {len(all_manifest_records)}", flush=True)
        print(f"Images Directory     : {IMAGES_DIR}", flush=True)
        print(f"Manifest CSV         : {MANIFEST_PATH}", flush=True)
        print(f"HTML Visualizer      : {HTML_PATH}", flush=True)
        print("=" * 70, flush=True)
    else:
        print("\n⚠️ No crops saved. Check your filter and sharpness threshold.", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Extract clean frontal car dataset for Seatbelt training")
    parser.add_argument("--video-filter", type=str, default="dataset",
                        help="Filter input videos by name (default: 'dataset'). Use 'all' for all Front videos.")
    parser.add_argument("--all-videos", action="store_true",
                        help="Process all available Front videos regardless of name.")
    parser.add_argument("--min-sharpness", type=float, default=55.0,
                        help="Minimum Laplacian variance for blur suppression (default: 55.0)")
    parser.add_argument("--max-crops", type=int, default=2,
                        help="Maximum crops per vehicle track ID (default: 2)")
    parser.add_argument("--frame-step", type=int, default=4,
                        help="Frame sampling step (default: 4)")
    parser.add_argument("--max-frames", type=int, default=None,
                        help="Optional limit on frames per video (useful for quick testing)")
    args = parser.parse_args()

    v_filter = "all" if args.all_videos else args.video_filter
    extract_seatbelt_dataset(
        video_filter=v_filter,
        min_sharpness=args.min_sharpness,
        frame_step=args.frame_step,
        max_crops_per_car=args.max_crops,
        max_frames=args.max_frames
    )


if __name__ == "__main__":
    main()
