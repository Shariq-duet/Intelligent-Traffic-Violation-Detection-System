"""
Build Clean Raw Rickshaw Visualizer (No Annotations / Overlays)
==============================================================
Creates output/rickshaw_raw_visualizer.html displaying 100% unmodified
original crops of all 179 rickshaws across all videos, with:
- Front Camera vs Back Camera filter pills
- Video source filter dropdown
- Smooth wheel zoom & pan in Focus Mode
- Responsive Grid Mode
- Quick tag / count shortcut keys (1..5) & remarks
- CSV export of any inspection notes
"""

import os
import sys
import re
import json
import cv2
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.normpath(os.path.join(SCRIPT_DIR, ".."))
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")
IMAGES_DIR = os.path.join(OUTPUT_DIR, "dataset_rickshaws", "clean_crops")
if not os.path.exists(IMAGES_DIR) or len(os.listdir(IMAGES_DIR)) == 0:
    IMAGES_DIR = os.path.join(OUTPUT_DIR, "dataset_rickshaws", "images")
HTML_OUT = os.path.join(OUTPUT_DIR, "rickshaw_raw_visualizer.html")

image_files = sorted([f for f in os.listdir(IMAGES_DIR) if f.lower().endswith((".jpg", ".png", ".jpeg"))])
print(f"Total raw rickshaw images: {len(image_files)} from {IMAGES_DIR}")

records = []
for fname in image_files:
    img_path = os.path.join(IMAGES_DIR, fname)
    img = cv2.imread(img_path)
    if img is not None:
        h, w = img.shape[:2]
    else:
        h, w = 0, 0

    m = re.match(r"^rickshaw_(.*?)_id(\d+)(?:_v(\d+))?_f(\d+)\.jpg$", fname)
    if m:
        video_stem = m.group(1)
        track_id = int(m.group(2))
        view_idx = int(m.group(3)) if m.group(3) else 1
        frame_idx = int(m.group(4))
    else:
        video_stem = "unknown"
        track_id = -1
        view_idx = 1
        frame_idx = -1

    camera_view = "BACK" if "back" in video_stem.lower() else "FRONT"
    dir_name = os.path.basename(IMAGES_DIR)

    records.append({
        "filename": fname,
        "video_stem": video_stem,
        "track_id": track_id,
        "view_idx": view_idx,
        "frame_idx": frame_idx,
        "camera_view": camera_view,
        "width": w,
        "height": h,
        "rel_path": f"dataset_rickshaws/{dir_name}/{fname}"
    })

n_total = len(records)
n_front = sum(1 for r in records if r["camera_view"] == "FRONT")
n_back = sum(1 for r in records if r["camera_view"] == "BACK")

videos = sorted(list(set(r["video_stem"] for r in records)))
json_str = json.dumps(records)

html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Auto-Rickshaw Raw Crops Inspection Gallery</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;700&display=swap" rel="stylesheet">
  <style>
    :root {{
      --bg: #0b0f19;
      --card: rgba(18, 25, 41, 0.95);
      --card-border: rgba(255, 255, 255, 0.08);
      --border: rgba(255, 255, 255, 0.08);
      --accent: #10b981;
      --front: #3b82f6;
      --back: #f59e0b;
      --text: #f3f4f6;
      --muted: #94a3b8;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: 'Inter', sans-serif;
      background: var(--bg);
      color: var(--text);
      height: 100vh;
      display: flex;
      flex-direction: column;
      overflow: hidden;
    }}

    header {{
      background: var(--card);
      border-bottom: 1px solid var(--border);
      padding: 10px 20px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
      z-index: 50;
    }}
    .header-left {{ display: flex; align-items: center; gap: 12px; }}
    .badge {{ font-size: 26px; }}
    .header-title h1 {{ font-size: 16px; font-weight: 800; color: #fff; letter-spacing: -0.3px; }}
    .header-title p {{ font-size: 11px; color: var(--muted); }}

    .view-toggle {{
      display: flex; background: rgba(0,0,0,0.4); border: 1px solid var(--border);
      border-radius: 8px; padding: 3px; gap: 4px;
    }}
    .btn-view {{
      background: transparent; border: none; color: var(--muted); padding: 5px 12px;
      border-radius: 6px; font-size: 12px; font-weight: 600; cursor: pointer; transition: all 0.2s;
    }}
    .btn-view.active {{ background: var(--accent); color: #fff; }}

    .header-right {{ display: flex; align-items: center; gap: 10px; }}
    .stat-pill {{
      display: inline-flex; align-items: center; gap: 4px; font-size: 11px; font-weight: 700;
      padding: 4px 10px; border-radius: 20px; border: 1px solid var(--border);
    }}
    .stat-pill.front {{ background: rgba(59, 130, 246, 0.15); color: var(--front); border-color: rgba(59, 130, 246, 0.4); }}
    .stat-pill.back {{ background: rgba(245, 158, 11, 0.15); color: var(--back); border-color: rgba(245, 158, 11, 0.4); }}

    .btn-export {{
      background: rgba(16, 185, 129, 0.15); border: 1px solid rgba(16, 185, 129, 0.4);
      color: var(--accent); font-weight: 700; font-size: 12px; padding: 6px 14px;
      border-radius: 8px; cursor: pointer; transition: all 0.2s;
    }}
    .btn-export:hover {{ background: var(--accent); color: #fff; }}

    .view-container {{ flex: 1; display: none; overflow: hidden; }}
    .view-container.active {{ display: flex; }}

    /* Focus Mode */
    .focus-layout {{ display: flex; width: 100%; height: 100%; }}
    .focus-viewport {{
      flex: 1; display: flex; flex-direction: column; background: #000;
      position: relative; overflow: hidden;
    }}
    .focus-meta-banner {{
      background: rgba(11, 15, 25, 0.85); backdrop-filter: blur(8px);
      padding: 10px 20px; border-bottom: 1px solid var(--border);
      display: flex; justify-content: space-between; align-items: center;
      position: absolute; top: 0; left: 0; right: 0; z-index: 20;
    }}
    .meta-group {{ display: flex; align-items: center; gap: 14px; }}
    .meta-item {{ font-size: 12px; color: var(--muted); }}
    .meta-item strong {{ color: #fff; font-family: 'JetBrains Mono', monospace; }}
    .meta-badge {{
      padding: 4px 10px; border-radius: 6px; font-size: 11px; font-weight: 800; letter-spacing: 0.5px;
    }}
    .meta-badge.front {{ background: rgba(59, 130, 246, 0.2); color: var(--front); border: 1px solid rgba(59, 130, 246, 0.4); }}
    .meta-badge.back {{ background: rgba(245, 158, 11, 0.2); color: var(--back); border: 1px solid rgba(245, 158, 11, 0.4); }}

    .image-viewport {{
      flex: 1; display: flex; align-items: center; justify-content: center;
      cursor: grab; overflow: hidden; position: relative;
    }}
    .image-viewport:active {{ cursor: grabbing; }}
    .focus-img {{
      max-width: 90%; max-height: 85%; object-fit: contain;
      user-select: none; transition: transform 0.05s ease-out;
      border-radius: 8px; box-shadow: 0 10px 40px rgba(0,0,0,0.8);
    }}
    .viewport-hint {{
      position: absolute; bottom: 12px; left: 50%; transform: translateX(-50%);
      background: rgba(0,0,0,0.7); backdrop-filter: blur(4px); padding: 5px 14px;
      border-radius: 20px; font-size: 11px; color: var(--muted); pointer-events: none;
    }}

    /* Sidebar */
    .focus-sidebar {{
      width: 320px; background: var(--card); border-left: 1px solid var(--border);
      display: flex; flex-direction: column; padding: 18px; gap: 14px; overflow-y: auto;
    }}
    .nav-bar {{ display: flex; gap: 8px; align-items: center; }}
    .btn-nav {{
      flex: 1; background: rgba(255,255,255,0.05); border: 1px solid var(--border);
      color: #fff; padding: 10px; border-radius: 8px; font-weight: 700; cursor: pointer;
      display: flex; align-items: center; justify-content: center; gap: 6px; transition: all 0.2s;
    }}
    .btn-nav:hover {{ background: rgba(255,255,255,0.1); border-color: rgba(255,255,255,0.2); }}
    .counter {{ font-family: 'JetBrains Mono', monospace; font-size: 12px; color: var(--muted); }}

    .section-title {{
      font-size: 11px; text-transform: uppercase; letter-spacing: 0.8px; color: var(--muted); font-weight: 700;
    }}
    .tag-buttons {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 6px; }}
    .btn-tag {{
      background: rgba(255,255,255,0.03); border: 1px solid var(--border);
      color: var(--text); padding: 8px 10px; border-radius: 8px; font-size: 11px; font-weight: 600;
      cursor: pointer; display: flex; justify-content: space-between; align-items: center; transition: all 0.15s;
    }}
    .btn-tag:hover {{ background: rgba(255,255,255,0.08); }}
    .btn-tag.active {{ background: var(--accent); color: #fff; border-color: var(--accent); }}
    .kbd {{
      background: rgba(0,0,0,0.4); border: 1px solid rgba(255,255,255,0.2);
      border-radius: 4px; padding: 1px 5px; font-family: 'JetBrains Mono', monospace; font-size: 10px;
    }}

    .remarks-box textarea {{
      width: 100%; height: 70px; background: rgba(0,0,0,0.3); border: 1px solid var(--border);
      border-radius: 8px; color: #fff; font-family: inherit; font-size: 12px; padding: 8px; resize: none;
    }}
    .remarks-box textarea:focus {{ outline: none; border-color: var(--accent); }}

    /* Grid Mode */
    .grid-layout {{ flex: 1; display: flex; flex-direction: column; overflow: hidden; }}
    .grid-filter-bar {{
      padding: 12px 24px; background: var(--card); border-bottom: 1px solid var(--border);
      display: flex; gap: 8px; align-items: center; flex-wrap: wrap;
    }}
    .pill-filter {{
      background: rgba(255,255,255,0.05); border: 1px solid var(--border); color: var(--muted);
      padding: 5px 12px; border-radius: 20px; font-size: 11px; font-weight: 700; cursor: pointer; transition: all 0.2s;
    }}
    .pill-filter:hover {{ color: #fff; border-color: rgba(255,255,255,0.2); }}
    .pill-filter.active {{ background: var(--accent); color: #fff; border-color: var(--accent); }}
    .pill-filter.front.active {{ background: var(--front); border-color: var(--front); }}
    .pill-filter.back.active {{ background: var(--back); border-color: var(--back); }}

    .select-video {{
      background: rgba(0,0,0,0.3); border: 1px solid var(--border); border-radius: 8px;
      color: #fff; padding: 5px 10px; font-size: 11px; font-family: inherit; cursor: pointer;
    }}
    .select-video:focus {{ outline: none; border-color: var(--accent); }}

    .search-input {{
      background: rgba(0,0,0,0.3); border: 1px solid var(--border); border-radius: 20px;
      color: #fff; padding: 5px 14px; font-size: 12px; width: 180px; margin-left: auto;
    }}
    .search-input:focus {{ outline: none; border-color: var(--accent); }}

    .cards-scroll {{
      flex: 1; overflow-y: auto; padding: 20px;
      display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr)); gap: 14px;
    }}
    .grid-card {{
      background: var(--card); border: 1px solid var(--border); border-radius: 10px;
      overflow: hidden; cursor: pointer; transition: all 0.2s; display: flex; flex-direction: column;
    }}
    .grid-card:hover {{ transform: translateY(-2px); border-color: var(--accent); box-shadow: 0 8px 24px rgba(0,0,0,0.5); }}
    .grid-card-img {{ width: 100%; height: 160px; object-fit: contain; background: #000; }}
    .grid-card-body {{ padding: 10px 12px; display: flex; flex-direction: column; gap: 4px; }}
    .card-meta {{ display: flex; justify-content: space-between; font-size: 11px; color: var(--muted); }}
    .card-badge {{
      font-size: 10px; font-weight: 800; padding: 2px 6px; border-radius: 4px; width: fit-content;
    }}
    .card-badge.front {{ background: rgba(59, 130, 246, 0.2); color: var(--front); }}
    .card-badge.back {{ background: rgba(245, 158, 11, 0.2); color: var(--back); }}
  </style>
</head>
<body>

  <!-- Header -->
  <header>
    <div class="header-left">
      <span class="badge">🛺</span>
      <div class="header-title">
        <h1>Auto-Rickshaw Raw Crops Inspection Gallery</h1>
        <p>100% Original Unmodified Crops ({n_total} Total Rickshaws)</p>
      </div>
    </div>

    <div class="view-toggle">
      <button class="btn-view active" id="btnViewFocus" onclick="switchView('focus')">🔍 Focus Mode</button>
      <button class="btn-view" id="btnViewGrid" onclick="switchView('grid')">▦ Grid Overview</button>
    </div>

    <div class="header-right">
      <span class="stat-pill front">🚗 Front View: <strong>{n_front}</strong></span>
      <span class="stat-pill back">🚙 Back View: <strong>{n_back}</strong></span>
      <button class="btn-export" onclick="exportNotesCSV()">💾 Export Notes</button>
    </div>
  </header>

  <!-- View 1: Focus Mode -->
  <div class="view-container active" id="viewFocus">
    <div class="focus-layout">
      <div class="focus-viewport">
        <div class="focus-meta-banner">
          <div class="meta-group">
            <span class="meta-badge" id="metaBadge">FRONT</span>
            <div class="meta-item"><span>Video:</span> <strong id="metaVideo">-</strong></div>
            <div class="meta-item"><span>Track:</span> <strong id="metaTrack">-</strong></div>
            <div class="meta-item"><span>Frame:</span> <strong id="metaFrame">-</strong></div>
            <div class="meta-item"><span>Size:</span> <strong id="metaDim">-</strong></div>
          </div>
        </div>

        <div class="image-viewport" id="imageViewport"
             onwheel="handleWheel(event)"
             onmousedown="startPan(event)"
             ondblclick="toggleZoom(event)">
          <img class="focus-img" id="focusImg" src="" alt="Rickshaw Crop" draggable="false">
        </div>

        <div class="viewport-hint">
          Wheel: Zoom • Drag: Pan • Double-click: 2.5x • Arrow keys: Prev/Next
        </div>
      </div>

      <!-- Sidebar -->
      <div class="focus-sidebar">
        <div class="nav-bar">
          <button class="btn-nav" onclick="prevItem()">◀ Prev (←)</button>
          <span class="counter" id="navCounter">1 / {n_total}</span>
          <button class="btn-nav" onclick="nextItem()">Next (→) ▶</button>
        </div>

        <div class="section-title">Quick Inspection Tags</div>
        <div class="tag-buttons">
          <button class="btn-tag" data-tag="DRIVER_ONLY" onclick="setTag('DRIVER_ONLY')">
            <span>👤 Driver Only</span> <span class="kbd">1</span>
          </button>
          <button class="btn-tag" data-tag="NORMAL_PASSENGERS" onclick="setTag('NORMAL_PASSENGERS')">
            <span>👥 Normal (1-3)</span> <span class="kbd">2</span>
          </button>
          <button class="btn-tag" data-tag="OVERLOADED" onclick="setTag('OVERLOADED')">
            <span>🚨 Overloaded (4+)</span> <span class="kbd">3</span>
          </button>
          <button class="btn-tag" data-tag="FRONT_SEAT_RIDER" onclick="setTag('FRONT_SEAT_RIDER')">
            <span>🪑 Front-Seat Pass.</span> <span class="kbd">4</span>
          </button>
          <button class="btn-tag" data-tag="PROTRUSION" onclick="setTag('PROTRUSION')">
            <span>⚠️ Body Protrusion</span> <span class="kbd">5</span>
          </button>
          <button class="btn-tag" data-tag="OBSCURED_CABIN" onclick="setTag('OBSCURED_CABIN')">
            <span>🌑 Dark/Obscured</span> <span class="kbd">6</span>
          </button>
        </div>

        <div class="section-title">Inspection Remarks / Notes</div>
        <div class="remarks-box">
          <textarea id="remarksInput" placeholder="Add custom notes about cabin visibility, front seat seating, etc..." oninput="updateRemarks()"></textarea>
        </div>
      </div>
    </div>
  </div>

  <!-- View 2: Grid Mode -->
  <div class="view-container" id="viewGrid">
    <div class="grid-layout">
      <div class="grid-filter-bar">
        <button class="pill-filter active" onclick="setFilter('all', this)">All ({n_total})</button>
        <button class="pill-filter front" onclick="setFilter('front', this)">🚗 Front View Only ({n_front})</button>
        <button class="pill-filter back" onclick="setFilter('back', this)">🚙 Back View Only ({n_back})</button>

        <select class="select-video" id="videoSelect" onchange="renderGrid()">
          <option value="all">All Videos ({len(videos)})</option>
          {''.join(f'<option value="{v}">{v}</option>' for v in videos)}
        </select>

        <input type="text" class="search-input" id="searchBox" placeholder="Search track, frame..." oninput="renderGrid()">
      </div>

      <div class="cards-scroll" id="cardGrid"></div>
    </div>
  </div>

  <script>
    const DATA = {json_str};
    let userNotes = {{}}; // {{ filename: {{ tag: '', remarks: '' }} }}
    let currentIndex = 0;
    let currentFilter = 'all';

    // LocalStorage
    try {{
      const saved = localStorage.getItem('trafficguard_raw_rickshaws_notes');
      if (saved) userNotes = JSON.parse(saved);
    }} catch(e) {{}}

    function saveNotes() {{
      try {{
        localStorage.setItem('trafficguard_raw_rickshaws_notes', JSON.stringify(userNotes));
      }} catch(e) {{}}
    }}

    // Zoom & Pan
    let zoomScale = 1.0;
    let panX = 0;
    let panY = 0;
    let isPanning = false;
    let startX = 0;
    let startY = 0;

    function switchView(viewName) {{
      document.getElementById('viewFocus').classList.toggle('active', viewName === 'focus');
      document.getElementById('viewGrid').classList.toggle('active', viewName === 'grid');
      document.getElementById('btnViewFocus').classList.toggle('active', viewName === 'focus');
      document.getElementById('btnViewGrid').classList.toggle('active', viewName === 'grid');
      if (viewName === 'focus') {{
        showCurrentItem();
      }} else {{
        renderGrid();
      }}
    }}

    function showCurrentItem() {{
      if (currentIndex < 0 || currentIndex >= DATA.length) return;
      const d = DATA[currentIndex];
      const note = userNotes[d.filename] || {{ tag: '', remarks: '' }};

      document.getElementById('metaTrack').textContent = d.track_id;
      document.getElementById('metaFrame').textContent = d.frame_idx;
      document.getElementById('metaVideo').textContent = d.video_stem;
      document.getElementById('metaDim').textContent = `${{d.width}}x${{d.height}}`;

      const badge = document.getElementById('metaBadge');
      badge.textContent = `${{d.camera_view}} VIEW`;
      badge.className = `meta-badge ${{d.camera_view.toLowerCase()}}`;

      const img = document.getElementById('focusImg');
      img.src = d.rel_path;
      resetZoom();

      document.getElementById('navCounter').textContent = `${{currentIndex + 1}} / ${{DATA.length}}`;
      document.getElementById('remarksInput').value = note.remarks || '';

      document.querySelectorAll('.btn-tag').forEach(b => {{
        b.classList.toggle('active', b.dataset.tag === note.tag);
      }});
    }}

    function setTag(tag) {{
      const d = DATA[currentIndex];
      if (!userNotes[d.filename]) userNotes[d.filename] = {{ tag: '', remarks: '' }};
      userNotes[d.filename].tag = (userNotes[d.filename].tag === tag) ? '' : tag;
      saveNotes();
      showCurrentItem();
    }}

    function updateRemarks() {{
      const d = DATA[currentIndex];
      const val = document.getElementById('remarksInput').value;
      if (!userNotes[d.filename]) userNotes[d.filename] = {{ tag: '', remarks: '' }};
      userNotes[d.filename].remarks = val;
      saveNotes();
    }}

    function prevItem() {{
      if (currentIndex > 0) {{
        currentIndex--;
        showCurrentItem();
      }}
    }}

    function nextItem() {{
      if (currentIndex < DATA.length - 1) {{
        currentIndex++;
        showCurrentItem();
      }}
    }}

    function setFilter(filt, btn) {{
      currentFilter = filt;
      document.querySelectorAll('.pill-filter').forEach(b => b.classList.remove('active'));
      if (btn) btn.classList.add('active');
      renderGrid();
    }}

    function renderGrid() {{
      const q = (document.getElementById('searchBox').value || '').toLowerCase().trim();
      const vidFilter = document.getElementById('videoSelect').value;
      const grid = document.getElementById('cardGrid');
      grid.innerHTML = '';

      const filtered = DATA.filter(d => {{
        if (currentFilter === 'front' && d.camera_view !== 'FRONT') return false;
        if (currentFilter === 'back' && d.camera_view !== 'BACK') return false;
        if (vidFilter !== 'all' && d.video_stem !== vidFilter) return false;
        if (q && !d.filename.toLowerCase().includes(q) && !d.video_stem.toLowerCase().includes(q) && !String(d.track_id).includes(q)) return false;
        return true;
      }});

      filtered.forEach(d => {{
        const note = userNotes[d.filename] || {{ tag: '', remarks: '' }};
        const card = document.createElement('div');
        card.className = 'grid-card';
        card.onclick = () => {{
          const realIdx = DATA.findIndex(x => x.filename === d.filename);
          if (realIdx !== -1) {{
            currentIndex = realIdx;
            switchView('focus');
          }}
        }};

        card.innerHTML = `
          <img class="grid-card-img" src="${{d.rel_path}}" loading="lazy" alt="Rickshaw">
          <div class="grid-card-body">
            <div class="card-meta">
              <span class="card-badge ${{d.camera_view.toLowerCase()}}">${{d.camera_view}}</span>
              <span>Track #${{d.track_id}} • f#${{d.frame_idx}}</span>
            </div>
            <div style="font-size:11px; color:#fff; font-weight:600; text-overflow:ellipsis; overflow:hidden; white-space:nowrap;">
              ${{d.video_stem}}
            </div>
            ${{note.tag ? `<div style="font-size:10px; color:var(--accent); font-weight:700;">🏷️ ${{note.tag}}</div>` : ''}}
          </div>
        `;
        grid.appendChild(card);
      }});
    }}

    function exportNotesCSV() {{
      let csv = "Filename,Video_Source,Camera_View,Track_ID,Frame_Idx,Inspection_Tag,Inspection_Remarks\\n";
      DATA.forEach(d => {{
        const note = userNotes[d.filename] || {{ tag: '', remarks: '' }};
        const remarks = (note.remarks || '').replace(/"/g, '""');
        csv += `"${{d.filename}}","${{d.video_stem}}","${{d.camera_view}}",${{d.track_id}},${{d.frame_idx}},"${{note.tag}}","${{remarks}}"\\n`;
      }});

      const blob = new Blob([csv], {{ type: 'text/csv;charset=utf-8;' }});
      const link = document.createElement("a");
      link.href = URL.createObjectURL(blob);
      link.setAttribute("download", `rickshaw_raw_inspection_notes_${{new Date().toISOString().slice(0,10)}}.csv`);
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
    }}

    // Zoom & Pan
    function applyTransform() {{
      const img = document.getElementById('focusImg');
      img.style.transform = `translate(${{panX}}px, ${{panY}}px) scale(${{zoomScale}})`;
    }}

    function resetZoom() {{
      zoomScale = 1.0;
      panX = 0;
      panY = 0;
      applyTransform();
    }}

    function toggleZoom(e) {{
      if (zoomScale > 1.2) {{
        resetZoom();
      }} else {{
        zoomScale = 2.5;
        applyTransform();
      }}
    }}

    function handleWheel(e) {{
      e.preventDefault();
      const delta = e.deltaY > 0 ? -0.2 : 0.2;
      zoomScale = Math.min(Math.max(0.6, zoomScale + delta), 5.0);
      applyTransform();
    }}

    function startPan(e) {{
      if (zoomScale <= 1.0) return;
      isPanning = true;
      startX = e.clientX - panX;
      startY = e.clientY - panY;
      window.addEventListener('mousemove', doPan);
      window.addEventListener('mouseup', endPan);
    }}

    function doPan(e) {{
      if (!isPanning) return;
      panX = e.clientX - startX;
      panY = e.clientY - startY;
      applyTransform();
    }}

    function endPan() {{
      isPanning = false;
      window.removeEventListener('mousemove', doPan);
      window.removeEventListener('mouseup', endPan);
    }}

    // Keyboard Shortcuts
    window.addEventListener('keydown', e => {{
      if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return;
      if (e.key === 'ArrowLeft' || e.key.toLowerCase() === 'a') prevItem();
      else if (e.key === 'ArrowRight' || e.key.toLowerCase() === 'd') nextItem();
      else if (e.key === '1') setTag('DRIVER_ONLY');
      else if (e.key === '2') setTag('NORMAL_PASSENGERS');
      else if (e.key === '3') setTag('OVERLOADED');
      else if (e.key === '4') setTag('FRONT_SEAT_RIDER');
      else if (e.key === '5') setTag('PROTRUSION');
      else if (e.key === '6') setTag('OBSCURED_CABIN');
      else if (e.key.toLowerCase() === 'z') toggleZoom();
    }});

    // Initialize
    showCurrentItem();
  </script>
</body>
</html>
"""

with open(HTML_OUT, "w", encoding="utf-8") as f:
    f.write(html_content)

print(f"🎉 Generated Raw Rickshaw Visualizer: {HTML_OUT}")
