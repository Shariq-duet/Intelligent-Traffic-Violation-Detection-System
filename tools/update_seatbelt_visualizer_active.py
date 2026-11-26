"""
Update Seatbelt Visualizer with Active Remaining Videos Filter
==============================================================
Reads the pre-computed seatbelt_gated_predictions.csv and generates
an upgraded visualizer that defaults to the 171 crops from the active
remaining videos (normalfront, test3_Front, Shutter_front), with:
- Active Dataset Mode (171 crops: 74.3% Clear, 12.9% Glare, 17 Violations)
- Option to toggle All 6 Historical Videos (577 crops)
- Focus Mode navigation bounded to active crops when Active Mode is ON
- Interactive Grid filters for Active Clear, Active Gated, Active Violations
- Export CSV supporting active-only or full dataset
"""

import os
import sys
import json
import re
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.normpath(os.path.join(SCRIPT_DIR, ".."))
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")
SEATBELT_DIR = os.path.join(OUTPUT_DIR, "dataset_seatbelt")
CSV_PATH = os.path.join(SEATBELT_DIR, "seatbelt_gated_predictions.csv")
HTML_OUT = os.path.join(SEATBELT_DIR, "visualizer.html")
HUB_HTML = os.path.join(OUTPUT_DIR, "model_review_hub.html")

ACTIVE_VIDEOS = ["normalfront", "test3_Front", "Shutter_front"]

df = pd.read_csv(CSV_PATH)
print(f"Loaded {len(df)} total rows from {CSV_PATH}")

records = []
for _, row in df.iterrows():
    fname = str(row["filename"])
    vstem = str(row["video_stem"])
    tid = int(row["track_id"]) if not pd.isna(row.get("track_id")) else -1
    fidx = int(row["frame_idx"]) if not pd.isna(row.get("frame_idx")) else 0
    ws_state = str(row["windscreen_state"])
    glare_pct = round(float(row.get("glare_fraction", 0.0)) * 100, 1)
    is_gated = bool(row["is_gated_by_protection"])
    no_seatbelt_count = int(row["no_seatbelt_detections"])
    seatbelt_count = int(row["seatbelt_detections"])
    is_viol = int(row["is_seatbelt_violation"])
    status = str(row["status"])
    is_active = vstem in ACTIVE_VIDEOS

    if is_gated:
        info = f"Windscreen: {ws_state} ({glare_pct}% Glare) | Model Skipped by Protection Gate"
    else:
        info = f"Windscreen: CLEAR ({glare_pct}% Glare) | Seatbelt: {seatbelt_count}, NoSeatbelt: {no_seatbelt_count}"

    records.append({
        "filename": fname,
        "video_stem": vstem,
        "track_id": tid,
        "frame_idx": fidx,
        "info": info,
        "status": status,
        "is_violation": is_viol,
        "windscreen_state": ws_state,
        "glare_pct": glare_pct,
        "is_gated": is_gated,
        "is_active": is_active,
        "no_seatbelt_count": no_seatbelt_count,
        "seatbelt_count": seatbelt_count,
        "annotated_rel_path": f"annotated/annotated_{fname}"
    })

# Metrics calculation
n_total = len(records)
n_active = sum(1 for r in records if r["is_active"])
n_active_clear = sum(1 for r in records if r["is_active"] and r["windscreen_state"] == "CLEAR")
n_active_glare = sum(1 for r in records if r["is_active"] and r["windscreen_state"] == "GLARE")
n_active_gated = sum(1 for r in records if r["is_active"] and r["is_gated"])
n_active_viol = sum(1 for r in records if r["is_active"] and r["is_violation"] == 1)
n_active_comp = sum(1 for r in records if r["is_active"] and not r["is_gated"] and r["seatbelt_count"] > 0 and r["is_violation"] == 0)

n_all_clear = sum(1 for r in records if r["windscreen_state"] == "CLEAR")
n_all_gated = sum(1 for r in records if r["is_gated"])
n_all_viol = sum(1 for r in records if r["is_violation"] == 1)

print(f"Active Videos: {n_active} crops | Clear: {n_active_clear} ({n_active_clear/n_active*100:.1f}%) | Glare: {n_active_glare} ({n_active_glare/n_active*100:.1f}%) | Violations: {n_active_viol}")

json_str = json.dumps(records)

html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Seatbelt Compliance & Glare Protection Layer Audit</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;700&display=swap" rel="stylesheet">
  <style>
    :root {{
      --bg: #0b0f19;
      --card: rgba(18, 25, 41, 0.95);
      --card-border: rgba(255, 255, 255, 0.08);
      --border: rgba(255, 255, 255, 0.08);
      --accent: #3b82f6;
      --danger: #ef4444;
      --warning: #f59e0b;
      --success: #10b981;
      --purple: #a855f7;
      --cyan: #06b6d4;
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
    .badge {{ font-size: 24px; }}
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
    .stat-badge {{
      display: inline-flex; align-items: center; gap: 4px; font-size: 11px;
      padding: 3px 8px; border-radius: 6px; background: rgba(255,255,255,0.05);
    }}
    .btn-export {{
      background: rgba(16, 185, 129, 0.15); border: 1px solid rgba(16, 185, 129, 0.4);
      color: var(--success); font-weight: 700; font-size: 12px; padding: 6px 14px;
      border-radius: 8px; cursor: pointer; transition: all 0.2s;
    }}
    .btn-export:hover {{ background: var(--success); color: #fff; }}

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
    .meta-tag {{
      padding: 4px 10px; border-radius: 6px; font-size: 11px; font-weight: 800; letter-spacing: 0.5px;
    }}
    .meta-tag.danger {{ background: rgba(239, 68, 68, 0.2); color: var(--danger); border: 1px solid rgba(239, 68, 68, 0.4); }}
    .meta-tag.success {{ background: rgba(16, 185, 129, 0.2); color: var(--success); border: 1px solid rgba(16, 185, 129, 0.4); }}
    .meta-tag.warning {{ background: rgba(245, 158, 11, 0.2); color: var(--warning); border: 1px solid rgba(245, 158, 11, 0.4); }}
    .meta-tag.gated {{ background: rgba(6, 182, 212, 0.2); color: var(--cyan); border: 1px solid rgba(6, 182, 212, 0.4); }}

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
      width: 360px; background: var(--card); border-left: 1px solid var(--border);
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

    .mode-toggle-card {{
      background: rgba(59, 130, 246, 0.1); border: 1px solid rgba(59, 130, 246, 0.3);
      padding: 10px; border-radius: 8px; display: flex; flex-direction: column; gap: 6px;
    }}
    .mode-toggle-btn {{
      background: var(--accent); color: #fff; border: none; padding: 6px 10px;
      border-radius: 6px; font-size: 11px; font-weight: 700; cursor: pointer;
    }}

    .section-title {{
      font-size: 11px; text-transform: uppercase; letter-spacing: 0.8px; color: var(--muted); font-weight: 700;
    }}
    .shortcuts-grid {{ display: grid; grid-template-columns: 1fr; gap: 6px; }}
    .btn-shortcut {{
      background: rgba(255,255,255,0.03); border: 1px solid var(--border);
      color: var(--text); padding: 9px 12px; border-radius: 8px; font-size: 12px; font-weight: 600;
      cursor: pointer; display: flex; justify-content: space-between; align-items: center; transition: all 0.15s;
    }}
    .btn-shortcut:hover {{ background: rgba(255,255,255,0.08); border-color: rgba(255,255,255,0.2); }}
    .btn-shortcut.active {{
      background: var(--accent); color: #fff; border-color: var(--accent); box-shadow: 0 0 15px rgba(59, 130, 246, 0.4);
    }}
    .kbd {{
      background: rgba(0,0,0,0.4); border: 1px solid rgba(255,255,255,0.2);
      border-radius: 4px; padding: 2px 6px; font-family: 'JetBrains Mono', monospace; font-size: 10px; color: #fff;
    }}

    .remarks-box textarea {{
      width: 100%; height: 60px; background: rgba(0,0,0,0.3); border: 1px solid var(--border);
      border-radius: 8px; color: #fff; font-family: inherit; font-size: 12px; padding: 8px; resize: none;
    }}
    .remarks-box textarea:focus {{ outline: none; border-color: var(--accent); }}

    .toast {{
      background: rgba(16, 185, 129, 0.15); border: 1px solid rgba(16, 185, 129, 0.3);
      color: var(--success); padding: 8px 12px; border-radius: 6px; font-size: 11px; font-weight: 600;
      text-align: center;
    }}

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
    .pill-filter.active-mode {{ border: 1px solid rgba(59, 130, 246, 0.5); }}

    .search-input {{
      background: rgba(0,0,0,0.3); border: 1px solid var(--border); border-radius: 20px;
      color: #fff; padding: 5px 14px; font-size: 12px; width: 200px; margin-left: auto;
    }}
    .search-input:focus {{ outline: none; border-color: var(--accent); }}

    .cards-scroll {{
      flex: 1; overflow-y: auto; padding: 20px;
      display: grid; grid-template-columns: repeat(auto-fill, minmax(250px, 1fr)); gap: 14px;
    }}
    .grid-card {{
      background: var(--card); border: 1px solid var(--border); border-radius: 10px;
      overflow: hidden; cursor: pointer; transition: all 0.2s; display: flex; flex-direction: column;
    }}
    .grid-card:hover {{ transform: translateY(-2px); border-color: var(--accent); box-shadow: 0 8px 24px rgba(0,0,0,0.5); }}
    .grid-card-img {{ width: 100%; height: 160px; object-fit: cover; background: #000; }}
    .grid-card-body {{ padding: 10px 12px; display: flex; flex-direction: column; gap: 4px; }}
    .card-meta {{ display: flex; justify-content: space-between; font-size: 11px; color: var(--muted); }}
    .card-status {{
      font-size: 11px; font-weight: 700; padding: 3px 6px; border-radius: 4px; width: fit-content; margin-top: 4px;
    }}
    .card-status.danger {{ background: rgba(239, 68, 68, 0.2); color: var(--danger); }}
    .card-status.success {{ background: rgba(16, 185, 129, 0.2); color: var(--success); }}
    .card-status.gated {{ background: rgba(6, 182, 212, 0.2); color: var(--cyan); }}
    .card-status.muted {{ background: rgba(255, 255, 255, 0.08); color: var(--muted); }}
  </style>
</head>
<body>

  <!-- Header -->
  <header>
    <div class="header-left">
      <span class="badge">🚗</span>
      <div class="header-title">
        <h1>Seatbelt Compliance & Glare Protection Layer Audit</h1>
        <p>Active Dataset ({n_active} Crops across 3 Remaining Videos) • 74.3% Clear</p>
      </div>
    </div>

    <div class="view-toggle">
      <button class="btn-view active" id="btnViewFocus" onclick="switchView('focus')">🔍 Focus Mode</button>
      <button class="btn-view" id="btnViewGrid" onclick="switchView('grid')">▦ Grid Overview</button>
    </div>

    <div class="header-right">
      <span class="stat-badge" style="color: var(--success);">🟢 Clear: <strong>{n_active_clear}</strong></span>
      <span class="stat-badge" style="color: var(--cyan);">🛡️ Gated: <strong>{n_active_gated}</strong></span>
      <span class="stat-badge" style="color: var(--danger);">🚨 Violations: <strong>{n_active_viol}</strong></span>

      <button class="btn-export" onclick="exportAuditCSV()">
        <span>💾 Export Audit CSV</span>
      </button>
    </div>
  </header>

  <!-- View 1: Focus Mode -->
  <div class="view-container active" id="viewFocus">
    <div class="focus-layout">
      <div class="focus-viewport">
        <div class="focus-meta-banner">
          <div class="meta-group">
            <div class="meta-item"><span>Track:</span> <strong id="metaTrack">-</strong></div>
            <div class="meta-item"><span>Frame:</span> <strong id="metaFrame">-</strong></div>
            <div class="meta-item"><span>Video:</span> <strong id="metaVideo">-</strong></div>
          </div>
          <div class="meta-group">
            <div class="meta-item"><span>Info:</span> <strong id="metaInfo">-</strong></div>
            <span class="meta-tag" id="metaStatusTag">STATUS</span>
          </div>
        </div>

        <div class="image-viewport" id="imageViewport"
             onwheel="handleWheel(event)"
             onmousedown="startPan(event)"
             ondblclick="toggleZoom(event)">
          <img class="focus-img" id="focusImg" src="" alt="Crop" draggable="false">
        </div>

        <div class="viewport-hint">
          Wheel: Zoom • Drag: Pan • Double-click: 2.5x • Arrow keys: Prev/Next
        </div>
      </div>

      <!-- Sidebar -->
      <div class="focus-sidebar">
        <div class="mode-toggle-card">
          <div style="font-size: 11px; font-weight: 700; color: #fff;">Dataset Scope</div>
          <button class="mode-toggle-btn" id="btnScopeToggle" onclick="toggleScope()">
            Scope: Active Videos ({n_active} Crops)
          </button>
        </div>

        <div class="nav-bar">
          <button class="btn-nav" onclick="prevItem()">◀ Prev (←)</button>
          <span class="counter" id="navCounter">1 / {n_active}</span>
          <button class="btn-nav" onclick="nextItem()">Next (→) ▶</button>
        </div>

        <div class="section-title">Review Verdict</div>
        <div class="shortcuts-grid">
          <button class="btn-shortcut" data-verdict="CORRECT" onclick="submitVerdict('CORRECT')">
            <span>🟢 Correct (Model & Gate Agreed)</span> <span class="kbd">1</span>
          </button>
          <button class="btn-shortcut" data-verdict="FALSE_POSITIVE" onclick="submitVerdict('FALSE_POSITIVE')">
            <span>🔴 False Positive (Wearing Seatbelt)</span> <span class="kbd">2</span>
          </button>
          <button class="btn-shortcut" data-verdict="FALSE_NEGATIVE" onclick="submitVerdict('FALSE_NEGATIVE')">
            <span>🟡 False Negative (Missed Unbelted)</span> <span class="kbd">3</span>
          </button>
          <button class="btn-shortcut" data-verdict="GLARE_MISSED" onclick="submitVerdict('GLARE_MISSED')">
            <span>☀️ Glare Missed (Should Be Gated)</span> <span class="kbd">4</span>
          </button>
          <button class="btn-shortcut" data-verdict="CLEAR_MISSED" onclick="submitVerdict('CLEAR_MISSED')">
            <span>🪟 Clear Missed (Falsely Gated)</span> <span class="kbd">5</span>
          </button>
          <button class="btn-shortcut" data-verdict="CUTOFF_CROP" onclick="submitVerdict('CUTOFF_CROP')">
            <span>✂️ Cutoff / Poor Quality Crop</span> <span class="kbd">6</span>
          </button>
          <button class="btn-shortcut" data-verdict="UNDECIDED" onclick="submitVerdict('UNDECIDED')">
            <span>🟠 Undecided / Ambiguous</span> <span class="kbd">7</span>
          </button>
        </div>

        <div class="section-title">Reviewer Remarks</div>
        <div class="remarks-box">
          <textarea id="remarksInput" placeholder="Add custom remarks or notes..." oninput="updateRemarks()"></textarea>
        </div>

        <div class="toast" id="statusToast">No review verdict recorded yet.</div>
      </div>
    </div>
  </div>

  <!-- View 2: Grid Mode -->
  <div class="view-container" id="viewGrid">
    <div class="grid-layout">
      <div class="grid-filter-bar">
        <button class="pill-filter active" onclick="setGridFilter('active_all', this)">✨ Active Videos ({n_active})</button>
        <button class="pill-filter" onclick="setGridFilter('active_clear', this)">🟢 Active Clear ({n_active_clear})</button>
        <button class="pill-filter" onclick="setGridFilter('active_viol', this)">🚨 Active Violations ({n_active_viol})</button>
        <button class="pill-filter" onclick="setGridFilter('active_gated', this)">🛡️ Active Gated ({n_active_gated})</button>
        <button class="pill-filter" onclick="setGridFilter('all_historical', this)">All 6 Videos ({n_total})</button>
        <button class="pill-filter" onclick="setGridFilter('unreviewed', this)">⏳ Unreviewed</button>

        <input type="text" class="search-input" id="searchBox" placeholder="Filter by video, track ID..." oninput="renderGrid()">
      </div>

      <div class="cards-scroll" id="cardGrid"></div>
    </div>
  </div>

  <script>
    const STORAGE_KEY = 'trafficguard_seatbelt_gated_audit_v2';
    const DATA = {json_str};
    let userAudits = {{}};
    let activeOnly = true;
    let currentGridFilter = 'active_all';

    // Build active indices list
    function getActiveIndices() {{
      if (activeOnly) {{
        return DATA.map((d, i) => d.is_active ? i : -1).filter(i => i !== -1);
      }}
      return DATA.map((_, i) => i);
    }}

    let activeList = getActiveIndices();
    let currentActivePos = 0;
    let currentIndex = activeList[0] || 0;

    // Zoom & Pan
    let zoomScale = 1.0;
    let panX = 0;
    let panY = 0;
    let isPanning = false;
    let startX = 0;
    let startY = 0;

    try {{
      const saved = localStorage.getItem(STORAGE_KEY);
      if (saved) userAudits = JSON.parse(saved);
    }} catch(e) {{}}

    function saveAudits() {{
      try {{
        localStorage.setItem(STORAGE_KEY, JSON.stringify(userAudits));
      }} catch(e) {{}}
    }}

    function toggleScope() {{
      activeOnly = !activeOnly;
      activeList = getActiveIndices();
      currentActivePos = 0;
      currentIndex = activeList[0] || 0;
      document.getElementById('btnScopeToggle').textContent = activeOnly
        ? 'Scope: Active Videos ({n_active} Crops)'
        : 'Scope: All Videos ({n_total} Crops)';
      showCurrentItem();
      renderGrid();
    }}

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
      const audit = userAudits[d.filename] || {{ verdict: '', remarks: '' }};

      document.getElementById('metaTrack').textContent = d.track_id;
      document.getElementById('metaFrame').textContent = d.frame_idx;
      document.getElementById('metaVideo').textContent = d.video_stem + (d.is_active ? ' (ACTIVE)' : ' (DELETED)');
      document.getElementById('metaInfo').textContent = d.info;

      const tag = document.getElementById('metaStatusTag');
      tag.textContent = d.status;
      if (d.is_gated) {{
        tag.className = 'meta-tag gated';
      }} else if (d.is_violation) {{
        tag.className = 'meta-tag danger';
      }} else if (d.seatbelt_count > 0) {{
        tag.className = 'meta-tag success';
      }} else {{
        tag.className = 'meta-tag warning';
      }}

      const img = document.getElementById('focusImg');
      img.src = d.annotated_rel_path;
      resetZoom();

      document.getElementById('navCounter').textContent = `${{currentActivePos + 1}} / ${{activeList.length}}`;
      document.getElementById('remarksInput').value = audit.remarks || '';

      document.querySelectorAll('.btn-shortcut').forEach(b => {{
        b.classList.toggle('active', b.dataset.verdict === audit.verdict);
      }});

      const toast = document.getElementById('statusToast');
      if (audit.verdict) {{
        toast.innerHTML = `Saved: <strong>${{audit.verdict}}</strong>`;
      }} else {{
        toast.innerHTML = 'No review verdict recorded yet.';
      }}
    }}

    function submitVerdict(verdict) {{
      const d = DATA[currentIndex];
      const existing = userAudits[d.filename] || {{}};
      existing.verdict = verdict;
      existing.labelled_at = new Date().toISOString();
      userAudits[d.filename] = existing;
      saveAudits();
      showCurrentItem();
      setTimeout(nextItem, 160);
    }}

    function updateRemarks() {{
      const d = DATA[currentIndex];
      const val = document.getElementById('remarksInput').value;
      if (!userAudits[d.filename]) {{
        userAudits[d.filename] = {{ verdict: '', remarks: '' }};
      }}
      userAudits[d.filename].remarks = val;
      saveAudits();
    }}

    function prevItem() {{
      if (currentActivePos > 0) {{
        currentActivePos--;
        currentIndex = activeList[currentActivePos];
        showCurrentItem();
      }}
    }}

    function nextItem() {{
      if (currentActivePos < activeList.length - 1) {{
        currentActivePos++;
        currentIndex = activeList[currentActivePos];
        showCurrentItem();
      }}
    }}

    function setGridFilter(filterName, btn) {{
      currentGridFilter = filterName;
      document.querySelectorAll('.pill-filter').forEach(b => b.classList.remove('active'));
      if (btn) btn.classList.add('active');
      renderGrid();
    }}

    function renderGrid() {{
      const q = (document.getElementById('searchBox').value || '').toLowerCase().trim();
      const grid = document.getElementById('cardGrid');
      grid.innerHTML = '';

      const filtered = DATA.filter(d => {{
        const audit = userAudits[d.filename] || {{ verdict: '' }};
        if (currentGridFilter === 'active_all' && !d.is_active) return false;
        if (currentGridFilter === 'active_clear' && (!d.is_active || d.is_gated)) return false;
        if (currentGridFilter === 'active_viol' && (!d.is_active || !d.is_violation || d.is_gated)) return false;
        if (currentGridFilter === 'active_gated' && (!d.is_active || !d.is_gated)) return false;
        if (currentGridFilter === 'unreviewed' && audit.verdict) return false;
        if (q && !d.filename.toLowerCase().includes(q) && !d.video_stem.toLowerCase().includes(q) && !String(d.track_id).includes(q)) return false;
        return true;
      }});

      filtered.forEach(d => {{
        const audit = userAudits[d.filename] || {{ verdict: '' }};
        const card = document.createElement('div');
        card.className = 'grid-card';
        card.onclick = () => {{
          const realIdx = DATA.findIndex(x => x.filename === d.filename);
          if (realIdx !== -1) {{
            currentIndex = realIdx;
            currentActivePos = activeList.indexOf(realIdx);
            if (currentActivePos === -1) {{
              activeOnly = false;
              activeList = getActiveIndices();
              currentActivePos = activeList.indexOf(realIdx);
            }}
            switchView('focus');
          }}
        }};

        let statusClass = 'muted';
        if (d.is_gated) statusClass = 'gated';
        else if (d.is_violation) statusClass = 'danger';
        else if (d.seatbelt_count > 0) statusClass = 'success';

        card.innerHTML = `
          <img class="grid-card-img" src="${{d.annotated_rel_path}}" loading="lazy" alt="Crop">
          <div class="grid-card-body">
            <div class="card-meta">
              <span>Track #${{d.track_id}}</span>
              <span>Frame #${{d.frame_idx}}</span>
            </div>
            <div style="font-size:11px; color:#fff; font-weight:600; text-overflow:ellipsis; overflow:hidden; white-space:nowrap;">
              ${{d.video_stem}} ${{d.is_active ? '<span style=\"color:var(--success); font-size:10px;\">[ACTIVE]</span>' : ''}}
            </div>
            <div class="card-status ${{statusClass}}">${{d.status}}</div>
            ${{audit.verdict ? `<div style=\"font-size:10px; color:var(--success); font-weight:700;\">✓ ${{audit.verdict}}</div>` : ''}}
          </div>
        `;
        grid.appendChild(card);
      }});
    }}

    function exportAuditCSV() {{
      let csv = "Filename,Video_Source,Is_Active_Video,Track_ID,Frame_Idx,Windscreen_State,Glare_Pct,Is_Gated_Out,Model_Status,Is_Violation,User_Verdict,User_Remarks\\n";
      DATA.forEach(d => {{
        if (activeOnly && !d.is_active) return;
        const audit = userAudits[d.filename] || {{ verdict: 'UNREVIEWED', remarks: '' }};
        const remarks = (audit.remarks || '').replace(/"/g, '""');
        csv += `"${{d.filename}}","${{d.video_stem}}",${{d.is_active ? 1 : 0}},${{d.track_id}},${{d.frame_idx}},"${{d.windscreen_state}}",${{d.glare_pct}},${{d.is_gated ? 1 : 0}},"${{d.status}}",${{d.is_violation}},"${{audit.verdict || 'UNREVIEWED'}}","${{remarks}}"\\n`;
      }});

      const blob = new Blob([csv], {{ type: 'text/csv;charset=utf-8;' }});
      const link = document.createElement("a");
      link.href = URL.createObjectURL(blob);
      link.setAttribute("download", `seatbelt_manual_review_audit_${{new Date().toISOString().slice(0,10)}}.csv`);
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
      if (e.key === 'ArrowLeft') prevItem();
      else if (e.key === 'ArrowRight') nextItem();
      else if (e.key === '1') submitVerdict('CORRECT');
      else if (e.key === '2') submitVerdict('FALSE_POSITIVE');
      else if (e.key === '3') submitVerdict('FALSE_NEGATIVE');
      else if (e.key === '4') submitVerdict('GLARE_MISSED');
      else if (e.key === '5') submitVerdict('CLEAR_MISSED');
      else if (e.key === '6') submitVerdict('CUTOFF_CROP');
      else if (e.key === '7') submitVerdict('UNDECIDED');
    }});

    // Initialize
    showCurrentItem();
  </script>
</body>
</html>
"""

with open(HTML_OUT, "w", encoding="utf-8") as f:
    f.write(html_content)

print(f"🎉 Generated Upgraded Seatbelt Visualizer: {HTML_OUT}")

# Update Model Review Hub Card
if os.path.exists(HUB_HTML):
    with open(HUB_HTML, "r", encoding="utf-8") as f:
        hub_text = f.read()

    hub_text = re.sub(
        r'<div class="hub-card" onclick="switchViewer\(\'seatbelt\', this\)">.*?</div>\s*</div>\s*</div>',
        f'''<div class="hub-card" onclick="switchViewer('seatbelt', this)">
      <div class="card-top">
        <span class="card-icon">🚗</span>
        <span class="status-tag danger">{n_active_viol} Violations</span>
      </div>
      <div class="card-title">Car Seatbelt Compliance</div>
      <div class="card-desc">Active dataset of 3 clean videos with optical glare protection layer.</div>
      <div class="card-metrics">
        <div class="metric-item"><span>Active Crops</span><span>{n_active}</span></div>
        <div class="metric-item"><span>Clear Evaluated</span><strong style="color: var(--success);">{n_active_clear} ({n_active_clear/n_active*100:.1f}%)</strong></div>
        <div class="metric-item"><span>Gated Out (Glare/Tint)</span><strong style="color: var(--cyan);">{n_active_gated} ({n_active_gated/n_active*100:.1f}%)</strong></div>
        <div class="metric-item"><span>Violations</span><strong style="color: var(--danger);">{n_active_viol}</strong></div>
        <div class="metric-item"><span>Compliant</span><strong style="color: var(--success);">{n_active_comp}</strong></div>
      </div>
    </div>''',
        hub_text,
        flags=re.DOTALL
    )

    with open(HUB_HTML, "w", encoding="utf-8") as f:
        f.write(hub_text)
    print("Updated model_review_hub.html Seatbelt card metrics.")
