"""
Build Full Interactive Audit Visualizers for All 4 Traffic Violations
---------------------------------------------------------------------
Generates rich, keyboard-driven audit interfaces for:
1. Motorcycle Helmet Non-Compliance (1,197 crops with bounding boxes)
2. Car Seatbelt Non-Compliance (573 crops with bounding boxes)
3. Motorcycle Triple Riding (1,197 crops with rider boxes & head points)
4. Rickshaw Overloading & Protrusions (179 rickshaws with passenger detections)

Key Features:
- 🎯 Focus / Labeller Mode (Default, Windscreen Labeller style):
    * Single enlarged crop in viewport with mouse-wheel zoom & drag-to-pan
    * Floating metadata banner (Track ID, Frame, Video, Model Status)
    * Instant keyboard shortcuts:
        - Standard (Helmet / Seatbelt): 1 Correct, 2 False Positive, 3 False Negative, 4 Undecided, 5 Glare/Blur
        - Occupancy (Triple Riding / Rickshaw): 1 Correct, 2 Over-count, 3 Under-count, 4 FP, 5 FN, 6 Cutoff Crop, 7 Undecided, 8 Obscured/Dark
    * True Count Stepper [0, 1, 2, 3, 4, 5+]
    * Arrow keys (← / →) for instant navigation
    * ⚡ Next Unreviewed (Space / U)
    * ⚡ Optional Auto-Advance upon tagging for lightning-fast auditing
    * Notes / Remarks box with auto-save
- ▦ Grid View Mode:
    * Switchable overview of all crops with filtering and search
    * Click any card to inspect in Focus Mode
- Live KPI Counters & Audited Accuracy
- LocalStorage persistence (audits stay saved permanently across browser sessions)
- One-click CSV Export for thesis evidence and confusion matrix calculation
"""

import os
import sys
import json
import re
import pandas as pd
from collections import defaultdict

# Fix Windows console encoding
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.normpath(os.path.join(SCRIPT_DIR, ".."))
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")


def generate_interactive_audit_html(
    title,
    badge_emoji,
    storage_key,
    export_prefix,
    records,
    html_output_path,
    accent_color="#f59e0b",
    status_label="Detection Status",
    is_occupancy_audit=False
):
    json_str = json.dumps(records)
    total = len(records)
    viol_count = sum(1 for r in records if r["is_violation"])
    comp_count = total - viol_count

    # Extract unique videos for progress pills
    videos = sorted(list(set(r.get("video_stem", "default") for r in records)))

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>{title} — Model Audit & Verification</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;700&display=swap" rel="stylesheet">
  <style>
    :root {{
      --bg: #0b0f19;
      --card: rgba(18, 25, 41, 0.95);
      --card-border: rgba(255, 255, 255, 0.08);
      --border: rgba(255, 255, 255, 0.08);
      --accent: {accent_color};
      --danger: #ef4444;
      --warning: #f59e0b;
      --success: #10b981;
      --purple: #a855f7;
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

    /* Header */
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

    .progress-bar-container {{
      display: flex; align-items: center; gap: 10px; background: rgba(0,0,0,0.4);
      padding: 5px 12px; border-radius: 999px; border: 1px solid var(--border); font-size: 12px;
    }}
    .progress-track {{
      width: 120px; height: 7px; background: #334155; border-radius: 4px; overflow: hidden;
    }}
    .progress-fill {{ height: 100%; background: var(--accent); width: 0%; transition: width 0.3s; }}

    .btn-export {{
      background: linear-gradient(135deg, #10b981, #059669); color: #fff; border: none;
      padding: 7px 14px; border-radius: 8px; font-size: 12px; font-weight: 700;
      cursor: pointer; transition: all 0.2s; display: flex; align-items: center; gap: 6px;
    }}
    .btn-export:hover {{ transform: translateY(-1px); box-shadow: 0 4px 12px rgba(16, 185, 129, 0.4); }}

    /* Layout Containers */
    .view-container {{ flex: 1; display: none; height: calc(100vh - 60px); overflow: hidden; }}
    .view-container.active {{ display: flex; }}

    /* ==========================================================================
       FOCUS / LABELLER VIEW
       ========================================================================== */
    .focus-layout {{
      flex: 1; display: grid; grid-template-columns: 1fr 390px; height: 100%; overflow: hidden;
    }}
    .focus-viewport {{
      display: flex; flex-direction: column; align-items: center; justify-content: center;
      padding: 16px; position: relative; background: #060911; overflow: hidden;
    }}
    .focus-meta-banner {{
      position: absolute; top: 14px; left: 16px; right: 16px;
      display: flex; justify-content: space-between; align-items: center;
      background: rgba(15, 23, 42, 0.88); backdrop-filter: blur(10px);
      padding: 8px 16px; border-radius: 10px; border: 1px solid var(--border);
      font-size: 12px; z-index: 10;
    }}
    .meta-group {{ display: flex; align-items: center; gap: 14px; }}
    .meta-item span {{ color: var(--muted); margin-right: 4px; }}
    .meta-item strong {{ color: #fff; font-family: 'JetBrains Mono', monospace; }}
    .meta-tag {{
      padding: 3px 8px; border-radius: 6px; font-size: 11px; font-weight: 700; text-transform: uppercase;
    }}
    .meta-tag.danger {{ background: rgba(239, 68, 68, 0.2); color: #fca5a5; border: 1px solid rgba(239, 68, 68, 0.4); }}
    .meta-tag.success {{ background: rgba(16, 185, 129, 0.2); color: #6ee7b7; border: 1px solid rgba(16, 185, 129, 0.4); }}

    .image-viewport {{
      width: 100%; height: 100%; display: flex; align-items: center; justify-content: center;
      position: relative; overflow: hidden; cursor: grab; user-select: none;
    }}
    .image-viewport.panning {{ cursor: grabbing; }}
    .focus-img {{
      max-width: 95%; max-height: 85%; object-fit: contain; transform-origin: center center;
      transition: transform 0.05s ease-out; border-radius: 8px; box-shadow: 0 10px 40px rgba(0,0,0,0.8);
    }}
    .viewport-hint {{
      position: absolute; bottom: 12px; left: 50%; transform: translateX(-50%);
      background: rgba(0,0,0,0.75); padding: 5px 14px; border-radius: 20px; font-size: 11px;
      color: var(--muted); border: 1px solid var(--border); pointer-events: none;
    }}

    /* Sidebar Dock */
    .focus-sidebar {{
      background: var(--card); border-left: 1px solid var(--border);
      padding: 16px 20px; display: flex; flex-direction: column; gap: 14px;
      overflow-y: auto; height: 100%;
    }}
    .nav-bar {{ display: flex; align-items: center; justify-content: space-between; gap: 8px; }}
    .btn-nav {{
      background: rgba(255,255,255,0.06); color: #fff; border: 1px solid var(--border);
      padding: 7px 12px; border-radius: 6px; cursor: pointer; font-weight: 600; font-size: 12px;
    }}
    .btn-nav:hover {{ background: rgba(255,255,255,0.12); }}
    .counter-badge {{ font-size: 12px; font-weight: 700; font-family: 'JetBrains Mono', monospace; color: var(--accent); }}

    .btn-unreviewed {{
      background: linear-gradient(135deg, #6366f1, #4f46e5); color: white; border: none;
      padding: 9px 14px; border-radius: 8px; cursor: pointer; font-weight: 700; font-size: 12px;
      display: flex; align-items: center; justify-content: center; gap: 6px;
    }}
    .btn-unreviewed:hover {{ background: #4338ca; }}

    .auto-advance-toggle {{
      display: flex; align-items: center; gap: 8px; font-size: 12px; color: var(--muted);
      background: rgba(0,0,0,0.25); padding: 8px 12px; border-radius: 6px; border: 1px solid var(--border);
    }}

    .section-title {{
      font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em;
      color: var(--muted); font-weight: 700; margin-bottom: 6px;
    }}

    .shortcut-buttons {{ display: flex; flex-direction: column; gap: 7px; }}
    .btn-shortcut {{
      display: flex; align-items: center; justify-content: space-between; padding: 8px 12px;
      border-radius: 8px; border: 1px solid var(--border); background: rgba(255,255,255,0.04);
      color: #fff; font-size: 13px; font-weight: 600; cursor: pointer; transition: all 0.15s;
    }}
    .btn-shortcut:hover {{ background: rgba(255,255,255,0.09); }}
    .btn-shortcut .key {{
      background: rgba(0,0,0,0.4); padding: 2px 7px; border-radius: 4px;
      font-size: 11px; font-family: 'JetBrains Mono', monospace; color: #cbd5e1;
    }}
    .btn-shortcut.active {{ border-color: var(--accent); background: rgba(99, 102, 241, 0.2); color: #fff; }}

    .btn-shortcut[data-verdict="CORRECT"].active {{ border-color: #10b981; background: rgba(16, 185, 129, 0.25); color: #6ee7b7; }}
    .btn-shortcut[data-verdict="OVER_COUNTING"].active {{ border-color: #f97316; background: rgba(249, 115, 22, 0.25); color: #fdba74; }}
    .btn-shortcut[data-verdict="UNDER_COUNTING"].active {{ border-color: #3b82f6; background: rgba(59, 130, 246, 0.25); color: #93c5fd; }}
    .btn-shortcut[data-verdict="FALSE_POSITIVE"].active {{ border-color: #ef4444; background: rgba(239, 68, 68, 0.25); color: #fca5a5; }}
    .btn-shortcut[data-verdict="FALSE_NEGATIVE"].active {{ border-color: #f59e0b; background: rgba(245, 158, 11, 0.25); color: #fde68a; }}
    .btn-shortcut[data-verdict="CUTOFF_CROP"].active {{ border-color: #ec4899; background: rgba(236, 72, 153, 0.25); color: #f472b6; }}
    .btn-shortcut[data-verdict="UNDECIDED"].active {{ border-color: #f59e0b; background: rgba(245, 158, 11, 0.25); color: #fbbf24; }}
    .btn-shortcut[data-verdict="CROP_ISSUE"].active,
    .btn-shortcut[data-verdict="OCCLUDED_OBSCURED"].active {{ border-color: #a855f7; background: rgba(168, 85, 247, 0.25); color: #d8b4fe; }}

    .gt-row {{ display: flex; align-items: center; gap: 5px; margin-top: 4px; }}
    .gt-btn {{
      flex: 1; padding: 5px 0; text-align: center; border-radius: 6px;
      border: 1px solid var(--border); background: rgba(255,255,255,0.05); color: #ccc;
      font-size: 11px; font-weight: 700; cursor: pointer;
    }}
    .gt-btn.active {{ background: #6366f1; border-color: #818cf8; color: #fff; }}

    .remarks-box {{
      width: 100%; height: 50px; background: rgba(0,0,0,0.3); border: 1px solid var(--border);
      color: #fff; border-radius: 6px; padding: 6px 10px; font-size: 12px; resize: vertical; outline: none;
    }}
    .remarks-box:focus {{ border-color: var(--accent); }}

    .status-toast {{
      padding: 8px 12px; border-radius: 6px; background: rgba(0,0,0,0.3);
      border: 1px solid var(--border); font-size: 11px; color: var(--muted); text-align: center;
    }}
    .status-toast strong {{ color: #fff; }}

    .kpi-mini-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; font-size: 11px; }}
    .kpi-mini-card {{ background: rgba(0,0,0,0.3); border: 1px solid var(--border); padding: 6px 10px; border-radius: 6px; }}
    .kpi-mini-card span {{ color: var(--muted); font-size: 10px; display: block; }}
    .kpi-mini-card strong {{ color: #fff; font-family: 'JetBrains Mono', monospace; font-size: 13px; }}

    /* ==========================================================================
       GRID VIEW (OVERVIEW MODE)
       ========================================================================== */
    .grid-layout {{
      flex: 1; display: flex; flex-direction: column; padding: 16px 24px; gap: 14px;
      overflow-y: auto; height: 100%;
    }}
    .grid-controls {{
      display: flex; justify-content: space-between; align-items: center; gap: 14px; flex-wrap: wrap;
    }}
    .grid-filter-group {{ display: flex; gap: 6px; flex-wrap: wrap; }}
    .filter-btn {{
      background: rgba(255,255,255,0.05); border: 1px solid var(--border); color: var(--muted);
      padding: 6px 12px; border-radius: 6px; font-size: 12px; font-weight: 600; cursor: pointer;
    }}
    .filter-btn.active {{ background: var(--accent); color: #fff; }}
    .search-input {{
      background: rgba(0,0,0,0.3); border: 1px solid var(--border); border-radius: 6px;
      padding: 6px 12px; color: #fff; font-size: 12px; width: 220px; outline: none;
    }}

    .cards-grid {{
      display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: 16px;
    }}
    .grid-card {{
      background: var(--card); border: 1px solid var(--border); border-radius: 10px;
      overflow: hidden; display: flex; flex-direction: column; cursor: pointer; transition: all 0.2s;
    }}
    .grid-card:hover {{ transform: translateY(-3px); box-shadow: 0 8px 24px rgba(0,0,0,0.6); border-color: var(--accent); }}
    .grid-card-img {{ width: 100%; aspect-ratio: 4/3; background: #000; object-fit: contain; display: block; }}
    .grid-card-body {{ padding: 10px 12px; display: flex; flex-direction: column; gap: 6px; }}
    .grid-card-header {{ display: flex; justify-content: space-between; align-items: center; font-size: 12px; }}
  </style>
</head>
<body>

  <!-- Top Header -->
  <header>
    <div class="header-left">
      <div class="badge">{badge_emoji}</div>
      <div class="header-title">
        <h1>{title}</h1>
        <p>Model Verification Audit • Keyboard-Driven Evaluation</p>
      </div>
      <div class="view-toggle">
        <button class="btn-view active" id="btnViewFocus" onclick="switchView('focus')">🎯 Focus View (Shortcuts)</button>
        <button class="btn-view" id="btnViewGrid" onclick="switchView('grid')">▦ Grid Overview</button>
      </div>
    </div>

    <div style="display:flex; align-items:center; gap:16px;">
      <div class="progress-bar-container">
        <span id="headerProgressText">0 / {total} (0%)</span>
        <div class="progress-track"><div class="progress-fill" id="headerProgressFill"></div></div>
      </div>
      <button class="btn-export" onclick="exportAuditCSV()">
        <span>💾 Export CSV</span>
      </button>
    </div>
  </header>

  <!-- Main Content: View 1 (Focus Mode) -->
  <div class="view-container active" id="viewFocus">
    <div class="focus-layout">
      <!-- Left Viewport -->
      <div class="focus-viewport">
        <div class="focus-meta-banner">
          <div class="meta-group">
            <div class="meta-item"><span>Track:</span><strong id="metaTrack">-</strong></div>
            <div class="meta-item"><span>Frame:</span><strong id="metaFrame">-</strong></div>
            <div class="meta-item"><span>Video:</span><strong id="metaVideo">-</strong></div>
          </div>
          <div class="meta-group">
            <div class="meta-item"><span>Info:</span><strong id="metaInfo">-</strong></div>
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

      <!-- Right Sidebar Dock -->
      <div class="focus-sidebar">
        <!-- Navigation -->
        <div class="nav-bar">
          <button class="btn-nav" id="btnPrev" onclick="prevItem()">← Prev [←]</button>
          <span class="counter-badge" id="navCounter">1 / {total}</span>
          <button class="btn-nav" id="btnNext" onclick="nextItem()">Next [→] →</button>
        </div>

        <button class="btn-unreviewed" onclick="nextUnreviewed()">
          ⚡ Next Unreviewed [Space / U]
        </button>

        <label class="auto-advance-toggle">
          <input type="checkbox" id="autoAdvanceCheck" checked>
          <span>Auto-advance on key press</span>
        </label>

        <!-- KPI Mini Summary -->
        <div class="kpi-mini-grid">
          <div class="kpi-mini-card">
            <span>AUDITED ACCURACY</span>
            <strong id="kpiAccuracy" style="color:#10b981;">---</strong>
          </div>
          <div class="kpi-mini-card">
            <span>REVIEW PROGRESS</span>
            <strong id="kpiProgressMini">0%</strong>
          </div>
        </div>

        <!-- Shortcuts section -->
        <div>
          <div class="section-title">VERDICT SHORTCUTS (TAP TO TAG)</div>
          <div class="shortcut-buttons" id="shortcutContainer">
            <!-- Dynamically populated or rendered based on is_occupancy_audit -->
          </div>
        </div>

        <!-- True Count section (occupancy only) -->
        <div id="trueCountSection" style="display: {'block' if is_occupancy_audit else 'none'};">
          <div class="section-title">TRUE OCCUPANCY COUNT (OPTIONAL)</div>
          <div class="gt-row">
            <button class="gt-btn" data-gt="1" onclick="setGTCount(1)">1</button>
            <button class="gt-btn" data-gt="2" onclick="setGTCount(2)">2</button>
            <button class="gt-btn" data-gt="3" onclick="setGTCount(3)">3</button>
            <button class="gt-btn" data-gt="4" onclick="setGTCount(4)">4</button>
            <button class="gt-btn" data-gt="5" onclick="setGTCount(5)">5+</button>
            <button class="gt-btn" data-gt="0" onclick="setGTCount(0)">0</button>
          </div>
        </div>

        <!-- Remarks -->
        <div>
          <div class="section-title">REMARKS / NOTES (OPTIONAL)</div>
          <textarea class="remarks-box" id="remarksInput" placeholder="Add audit notes here..."></textarea>
        </div>

        <!-- Status Toast -->
        <div class="status-toast" id="statusToast">Ready</div>
      </div>
    </div>
  </div>

  <!-- Main Content: View 2 (Grid Overview Mode) -->
  <div class="view-container" id="viewGrid">
    <div class="grid-layout">
      <div class="grid-controls">
        <div class="grid-filter-group" id="filterButtonGroup">
          <button class="filter-btn active" data-filter="all" onclick="setGridFilter('all')">All ({total})</button>
          <button class="filter-btn" data-filter="unreviewed" onclick="setGridFilter('unreviewed')">⏳ Unreviewed</button>
          <button class="filter-btn" data-filter="viol" onclick="setGridFilter('viol')">🚨 Violations ({viol_count})</button>
          <button class="filter-btn" data-filter="comp" onclick="setGridFilter('comp')">✅ Compliant ({comp_count})</button>
          <button class="filter-btn" data-filter="correct" onclick="setGridFilter('correct')">🟢 Correct</button>
        </div>
        <input type="text" class="search-input" id="searchBox" placeholder="Filter by Track / Video..." oninput="renderGrid()">
      </div>
      <div class="cards-grid" id="cardGrid"></div>
    </div>
  </div>

  <script>
    const STORAGE_KEY = '{storage_key}';
    const IS_OCCUPANCY = {json.dumps(is_occupancy_audit)};
    const DATA = {json_str};
    let userAudits = {{}}; // {{ filename: {{ verdict: '', remarks: '', gt_count: null, labelled_at: '' }} }}
    let currentIndex = 0;
    let currentGridFilter = 'all';

    // Zoom & Pan State
    let zoomScale = 1.0;
    let panX = 0;
    let panY = 0;
    let isPanning = false;
    let startX = 0;
    let startY = 0;

    // Load Audits from LocalStorage
    try {{
      const saved = localStorage.getItem(STORAGE_KEY);
      if (saved) userAudits = JSON.parse(saved);
    }} catch(e) {{
      console.warn("Could not load stored audits:", e);
    }}

    // Pre-seed from audited records if this storage key has no prior local edits
    if (Object.keys(userAudits).length === 0) {{
      DATA.forEach(d => {{
        if (d.pre_verdict) {{
          userAudits[d.filename] = {{
            verdict: d.pre_verdict,
            remarks: d.pre_remarks || '',
            gt_count: d.pre_gt !== undefined && d.pre_gt !== null ? d.pre_gt : null,
            labelled_at: new Date().toISOString()
          }};
        }}
      }});
      if (Object.keys(userAudits).length > 0) {{
        try {{
          localStorage.setItem(STORAGE_KEY, JSON.stringify(userAudits));
        }} catch(e) {{}}
      }}
    }}

    function saveAudits() {{
      try {{
        localStorage.setItem(STORAGE_KEY, JSON.stringify(userAudits));
      }} catch(e) {{
        console.warn("Could not save to localStorage:", e);
      }}
      updateAuditStats();
    }}

    // Switch between Focus Mode and Grid Mode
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

    // Build Shortcut Buttons in Sidebar
    function buildShortcutButtons() {{
      const container = document.getElementById('shortcutContainer');
      let buttons = [];

      if (IS_OCCUPANCY) {{
        buttons = [
          {{ key: '1', verdict: 'CORRECT', label: '🟢 Correct' }},
          {{ key: '2', verdict: 'OVER_COUNTING', label: '🔺 Over-counting' }},
          {{ key: '3', verdict: 'UNDER_COUNTING', label: '🔻 Under-counting' }},
          {{ key: '4', verdict: 'FALSE_POSITIVE', label: '🔴 False Positive' }},
          {{ key: '5', verdict: 'FALSE_NEGATIVE', label: '🟡 False Negative' }},
          {{ key: '6', verdict: 'CUTOFF_CROP', label: '✂️ Cutoff Crop' }},
          {{ key: '7', verdict: 'UNDECIDED', label: '🟠 Undecided' }},
          {{ key: '8', verdict: 'OCCLUDED_OBSCURED', label: '🟣 Obscured / Dark' }},
        ];
      }} else {{
        buttons = [
          {{ key: '1', verdict: 'CORRECT', label: '🟢 Correct' }},
          {{ key: '2', verdict: 'FALSE_POSITIVE', label: '🔴 False Positive' }},
          {{ key: '3', verdict: 'FALSE_NEGATIVE', label: '🟡 False Negative' }},
          {{ key: '4', verdict: 'UNDECIDED', label: '🟠 Undecided' }},
          {{ key: '5', verdict: 'CROP_ISSUE', label: '🟣 Glare / Blur / Occluded' }},
        ];
      }}

      container.innerHTML = buttons.map(b => `
        <button class="btn-shortcut" data-verdict="${{b.verdict}}" onclick="submitVerdict('${{b.verdict}}')">
          <span>${{b.label}}</span>
          <span class="key">${{b.key}}</span>
        </button>
      `).join('');
    }}

    function showCurrentItem() {{
      if (currentIndex < 0 || currentIndex >= DATA.length) return;
      const d = DATA[currentIndex];
      const audit = userAudits[d.filename] || {{ verdict: '', remarks: '', gt_count: null }};

      document.getElementById('metaTrack').textContent = d.track_id;
      document.getElementById('metaFrame').textContent = d.frame_idx;
      document.getElementById('metaVideo').textContent = d.video_stem;
      document.getElementById('metaInfo').textContent = d.info;

      const tag = document.getElementById('metaStatusTag');
      tag.textContent = d.status;
      tag.className = `meta-tag ${{d.is_violation ? 'danger' : 'success'}}`;

      const img = document.getElementById('focusImg');
      img.src = d.annotated_rel_path;
      resetZoom();

      document.getElementById('navCounter').textContent = `${{currentIndex + 1}} / ${{DATA.length}}`;
      document.getElementById('remarksInput').value = audit.remarks || '';

      // Update button active states
      document.querySelectorAll('.btn-shortcut').forEach(b => {{
        b.classList.toggle('active', b.dataset.verdict === audit.verdict);
      }});

      // Update GT buttons
      document.querySelectorAll('.gt-btn').forEach(b => {{
        b.classList.toggle('active', String(audit.gt_count) === b.dataset.gt);
      }});

      // Update toast
      const toast = document.getElementById('statusToast');
      if (audit.verdict) {{
        toast.innerHTML = `Saved: <strong>${{audit.verdict}}</strong><br><small style="color:#64748b;">${{audit.labelled_at || ''}}</small>`;
      }} else {{
        toast.innerHTML = `<span style="color:#f59e0b; font-weight:600;">⏳ Unreviewed</span>`;
      }}
    }}

    function submitVerdict(verdict) {{
      const d = DATA[currentIndex];
      if (!d) return;

      if (!userAudits[d.filename]) {{
        userAudits[d.filename] = {{ verdict: '', remarks: '', gt_count: null, labelled_at: '' }};
      }}

      if (userAudits[d.filename].verdict === verdict) {{
        userAudits[d.filename].verdict = ''; // Toggle off
      }} else {{
        userAudits[d.filename].verdict = verdict;
        userAudits[d.filename].labelled_at = new Date().toLocaleTimeString();
      }}

      saveAudits();
      showCurrentItem();

      // Auto-advance if checked
      const autoAdv = document.getElementById('autoAdvanceCheck').checked;
      if (autoAdv && userAudits[d.filename].verdict && currentIndex < DATA.length - 1) {{
        setTimeout(nextItem, 150);
      }}
    }}

    function setGTCount(count) {{
      const d = DATA[currentIndex];
      if (!d) return;

      if (!userAudits[d.filename]) {{
        userAudits[d.filename] = {{ verdict: '', remarks: '', gt_count: null, labelled_at: '' }};
      }}

      if (userAudits[d.filename].gt_count === count) {{
        userAudits[d.filename].gt_count = null;
      }} else {{
        userAudits[d.filename].gt_count = count;
      }}
      saveAudits();
      showCurrentItem();
    }}

    document.getElementById('remarksInput').addEventListener('change', (e) => {{
      const d = DATA[currentIndex];
      if (!d) return;
      if (!userAudits[d.filename]) userAudits[d.filename] = {{ verdict: '', remarks: '', gt_count: null }};
      userAudits[d.filename].remarks = e.target.value.trim();
      saveAudits();
    }});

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

    function nextUnreviewed() {{
      for (let i = currentIndex + 1; i < DATA.length; i++) {{
        if (!userAudits[DATA[i].filename] || !userAudits[DATA[i].filename].verdict) {{
          currentIndex = i;
          showCurrentItem();
          return;
        }}
      }}
      for (let i = 0; i < currentIndex; i++) {{
        if (!userAudits[DATA[i].filename] || !userAudits[DATA[i].filename].verdict) {{
          currentIndex = i;
          showCurrentItem();
          return;
        }}
      }}
      alert('All items in this visualizer have been reviewed!');
    }}

    function updateAuditStats() {{
      const reviewed = Object.values(userAudits).filter(a => a.verdict);
      const revCount = reviewed.length;
      const pct = Math.round((revCount / DATA.length) * 100);

      document.getElementById('headerProgressText').textContent = `${{revCount}} / ${{DATA.length}} (${{pct}}%)`;
      document.getElementById('headerProgressFill').style.width = `${{pct}}%`;
      document.getElementById('kpiProgressMini').textContent = `${{pct}}%`;

      const correctCount = reviewed.filter(a => a.verdict === 'CORRECT').length;
      const overCount = reviewed.filter(a => a.verdict === 'OVER_COUNTING').length;
      const underCount = reviewed.filter(a => a.verdict === 'UNDER_COUNTING').length;
      const fpCount = reviewed.filter(a => a.verdict === 'FALSE_POSITIVE').length;
      const fnCount = reviewed.filter(a => a.verdict === 'FALSE_NEGATIVE').length;
      const decisiveErrors = overCount + underCount + fpCount + fnCount;
      const decisiveCount = correctCount + decisiveErrors;

      if (decisiveCount > 0) {{
        const acc = Math.round((correctCount / decisiveCount) * 100);
        document.getElementById('kpiAccuracy').textContent = `${{acc}}% (${{decisiveCount}} decided)`;
      }} else {{
        document.getElementById('kpiAccuracy').textContent = '---';
      }}
    }}

    // ==========================================================================
    // Grid View Functions
    // ==========================================================================
    function setGridFilter(f) {{
      currentGridFilter = f;
      document.querySelectorAll('.filter-btn').forEach(b => {{
        b.classList.toggle('active', b.dataset.filter === f);
      }});
      renderGrid();
    }}

    function renderGrid() {{
      const q = (document.getElementById('searchBox').value || '').toLowerCase().trim();
      const grid = document.getElementById('cardGrid');
      grid.innerHTML = '';

      const filtered = DATA.filter(d => {{
        const audit = userAudits[d.filename] || {{ verdict: '' }};
        if (currentGridFilter === 'viol' && !d.is_violation) return false;
        if (currentGridFilter === 'comp' && d.is_violation) return false;
        if (currentGridFilter === 'unreviewed' && audit.verdict) return false;
        if (currentGridFilter === 'correct' && audit.verdict !== 'CORRECT') return false;
        if (q && !d.filename.toLowerCase().includes(q) && !d.video_stem.toLowerCase().includes(q) && !String(d.track_id).includes(q)) return false;
        return true;
      }});

      filtered.forEach((d, idx) => {{
        const audit = userAudits[d.filename] || {{ verdict: '' }};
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
          <img class="grid-card-img" src="${{d.annotated_rel_path}}" loading="lazy" alt="Crop">
          <div class="grid-card-body">
            <div class="grid-card-header">
              <strong style="color:#fff;">Track #${{d.track_id}}</strong>
              <span class="meta-tag ${{d.is_violation ? 'danger' : 'success'}}" style="font-size:10px;">${{d.status}}</span>
            </div>
            <div style="font-size:11px; color:#94a3b8; display:flex; justify-content:space-between;">
              <span>${{d.video_stem}}</span>
              <span style="color:#10b981; font-weight:700;">${{audit.verdict || '⏳ Unreviewed'}}</span>
            </div>
          </div>
        `;
        grid.appendChild(card);
      }});
    }}

    // Export CSV
    function exportAuditCSV() {{
      let csv = "Filename,Video_Source,Track_ID,Frame_Idx,Model_Status,Is_Violation,User_Verdict,True_Occupancy_Count,User_Remarks\\n";
      DATA.forEach(d => {{
        const audit = userAudits[d.filename] || {{ verdict: 'UNREVIEWED', remarks: '', gt_count: '' }};
        const remarks = (audit.remarks || '').replace(/"/g, '""');
        const gt = audit.gt_count !== undefined && audit.gt_count !== null ? audit.gt_count : '';
        csv += `"${{d.filename}}","${{d.video_stem}}",${{d.track_id}},${{d.frame_idx}},"${{d.status}}",${{d.is_violation}},"${{audit.verdict || 'UNREVIEWED'}}","${{gt}}","${{remarks}}"\\n`;
      }});

      const blob = new Blob([csv], {{ type: 'text/csv;charset=utf-8;' }});
      const link = document.createElement("a");
      link.href = URL.createObjectURL(blob);
      link.setAttribute("download", `{export_prefix}_manual_review_audit_${{new Date().toISOString().slice(0,10)}}.csv`);
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
    }}

    // Zoom & Pan for Focus View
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
      const zoomFactor = e.deltaY < 0 ? 1.15 : 0.87;
      zoomScale = Math.min(8.0, Math.max(0.6, zoomScale * zoomFactor));
      applyTransform();
    }}

    function startPan(e) {{
      isPanning = true;
      startX = e.clientX - panX;
      startY = e.clientY - panY;
      const vp = document.getElementById('imageViewport');
      vp.classList.add('panning');

      window.addEventListener('mousemove', onPan);
      window.addEventListener('mouseup', endPan);
    }}

    function onPan(e) {{
      if (!isPanning) return;
      panX = e.clientX - startX;
      panY = e.clientY - startY;
      applyTransform();
    }}

    function endPan() {{
      isPanning = false;
      const vp = document.getElementById('imageViewport');
      if (vp) vp.classList.remove('panning');
      window.removeEventListener('mousemove', onPan);
      window.removeEventListener('mouseup', endPan);
    }}

    // Global Keyboard Shortcuts
    window.addEventListener('keydown', (e) => {{
      const tag = document.activeElement ? document.activeElement.tagName.toLowerCase() : '';
      if (tag === 'textarea' || tag === 'input') {{
        if (e.key === 'Escape') document.activeElement.blur();
        return;
      }}

      if (e.key === 'ArrowLeft') prevItem();
      else if (e.key === 'ArrowRight') nextItem();
      else if (e.key === ' ' || e.key === 'u' || e.key === 'U') {{
        e.preventDefault();
        nextUnreviewed();
      }} else if (e.key === 'g' || e.key === 'G') {{
        const isFocus = document.getElementById('viewFocus').classList.contains('active');
        switchView(isFocus ? 'grid' : 'focus');
      }} else if (e.key === '1') submitVerdict('CORRECT');
      else if (e.key === '2') submitVerdict(IS_OCCUPANCY ? 'OVER_COUNTING' : 'FALSE_POSITIVE');
      else if (e.key === '3') submitVerdict(IS_OCCUPANCY ? 'UNDER_COUNTING' : 'FALSE_NEGATIVE');
      else if (e.key === '4') submitVerdict(IS_OCCUPANCY ? 'FALSE_POSITIVE' : 'UNDECIDED');
      else if (e.key === '5') submitVerdict(IS_OCCUPANCY ? 'FALSE_NEGATIVE' : 'CROP_ISSUE');
      else if (e.key === '6' && IS_OCCUPANCY) submitVerdict('CUTOFF_CROP');
      else if (e.key === '7' && IS_OCCUPANCY) submitVerdict('UNDECIDED');
      else if (e.key === '8' && IS_OCCUPANCY) submitVerdict('OCCLUDED_OBSCURED');
      else if (IS_OCCUPANCY && e.shiftKey && ['0','1','2','3','4','5'].includes(e.key)) {{
        setGTCount(parseInt(e.key));
      }}
    }});

    // Initialize
    buildShortcutButtons();
    updateAuditStats();

    // Find first unreviewed item
    const firstUnrev = DATA.findIndex(d => !userAudits[d.filename] || !userAudits[d.filename].verdict);
    currentIndex = firstUnrev !== -1 ? firstUnrev : 0;
    showCurrentItem();
  </script>
</body>
</html>
"""
    with open(html_output_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"🎉 Generated Labeller-Style Visualizer: {html_output_path} ({total} items)")


def build_helmet_records():
    preds_csv = os.path.join(PROJECT_ROOT, "review", "helmet_predictions.csv")
    images_dir = os.path.join(OUTPUT_DIR, "dataset_helmet", "images")

    preds_by_file = defaultdict(list)
    if os.path.exists(preds_csv):
        df_preds = pd.read_csv(preds_csv)
        for _, row in df_preds.iterrows():
            fn = os.path.basename(str(row["crop_path"]))
            preds_by_file[fn].append(row)

    records = []
    all_files = sorted(os.listdir(images_dir)) if os.path.exists(images_dir) else []

    for fname in all_files:
        if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        prows = preds_by_file.get(fname, [])
        count_viol = sum(1 for r in prows if r.get("predicted_class") == "WithoutHelmet")
        count_comp = sum(1 for r in prows if r.get("predicted_class") == "WithHelmet")

        confs = []
        for r in prows:
            pcls = str(r.get("predicted_class")).strip()
            conf = float(r.get("confidence", 0.0))
            if pcls == "WithoutHelmet":
                confs.append(f"NoHelmet: {conf:.2f}")
            elif pcls == "WithHelmet":
                confs.append(f"Helmet: {conf:.2f}")

        # Metadata parsing
        video_stem = "unknown"
        track_id = -1
        frame_idx = 0
        m = re.match(r"^(.*?)_bike_id0*(\d+)_f0*(\d+)", fname)
        if m:
            video_stem = m.group(1)
            track_id = int(m.group(2))
            frame_idx = int(m.group(3))
        else:
            m2 = re.match(r"^(.*?)_id0*(\d+)_f0*(\d+)", fname)
            if m2:
                video_stem = m2.group(1)
                track_id = int(m2.group(2))
                frame_idx = int(m2.group(3))

        if count_viol > 0:
            status = f"Without Helmet ({count_viol})"
            is_viol = 1
        elif count_comp > 0:
            status = f"With Helmet ({count_comp})"
            is_viol = 0
        else:
            status = "No Detections"
            is_viol = 0

        conf_str = " | ".join(confs) if confs else "No Detections"

        records.append({
            "filename": fname,
            "video_stem": video_stem,
            "track_id": track_id,
            "frame_idx": frame_idx,
            "info": f"Model Detections: {conf_str}",
            "status": status,
            "is_violation": is_viol,
            "annotated_rel_path": f"annotated/annotated_{fname}"
        })
    return records


def build_seatbelt_records():
    base_dir = os.path.join(OUTPUT_DIR, "dataset_seatbelt")
    manifest_path = os.path.join(base_dir, "manifest.csv")
    labels_dir = os.path.join(base_dir, "labels")

    df = pd.read_csv(manifest_path)
    records = []
    for _, row in df.iterrows():
        fname = row["filename"]
        base_stem = os.path.splitext(fname)[0]
        lbl_file = os.path.join(labels_dir, f"{base_stem}.txt")

        count_viol = 0
        count_comp = 0

        if os.path.exists(lbl_file):
            with open(lbl_file, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        cls_id = int(parts[0])
                        if cls_id == 0: count_viol += 1
                        elif cls_id == 1: count_comp += 1

        if count_viol > 0:
            status = f"No Seatbelt ({count_viol})"
            is_viol = 1
        elif count_comp > 0:
            status = f"Seatbelt ({count_comp})"
            is_viol = 0
        else:
            status = "Unlabeled"
            is_viol = 0

        records.append({
            "filename": fname,
            "video_stem": str(row.get("video_stem", "unknown")),
            "track_id": int(row.get("track_id", -1)),
            "frame_idx": int(row.get("frame_idx", 0)),
            "info": f"Sharpness: {round(float(row.get('sharpness', 0.0)), 1)}",
            "status": status,
            "is_violation": is_viol,
            "annotated_rel_path": f"annotated/annotated_{fname}"
        })
    return records


def build_triple_records():
    comparison_csv = os.path.join(PROJECT_ROOT, "results", "overloading", "helmet_head_vs_ground_truth_comparison.csv")
    if os.path.exists(comparison_csv):
        df = pd.read_csv(comparison_csv)
        records = []
        for _, row in df.iterrows():
            fname = str(row["Filename"])
            vstem = str(row["Video_Source"])
            track_id = int(row["Track_ID"]) if not pd.isna(row.get("Track_ID")) else -1
            frame_idx = int(row["Frame_Idx"]) if not pd.isna(row.get("Frame_Idx")) else 0
            heads = int(row["new_pred_heads"])
            h_on = int(row["helmet_on"])
            h_off = int(row["helmet_off"])
            is_viol = int(heads >= 3)

            if heads >= 3:
                status = f"Triple+ Riding ({heads} Heads)"
            elif heads == 2:
                status = "Double Riding (2 Heads)"
            elif heads == 1:
                status = "Solo Rider (1 Head)"
            else:
                status = "No Head Detected (0)"

            gt = row.get("ground_truth")
            gt_val = int(gt) if not pd.isna(gt) else None
            user_v = str(row.get("User_Verdict", ""))

            info_parts = [f"Heads: {heads} ({h_on} Helmet On, {h_off} Helmet Off)"]
            if gt_val is not None:
                match_str = "MATCH" if gt_val == heads else f"Diff (GT: {gt_val})"
                info_parts.append(f"Audited GT: {gt_val} [{match_str}]")
            info = " | ".join(info_parts)

            pre_verdict = ""
            pre_gt = None
            pre_remarks = ""

            if user_v == "CUTOFF_CROP":
                pre_verdict = "CUTOFF_CROP"
                pre_remarks = "Audited: Cutoff Crop"
            elif gt_val is not None:
                pre_gt = gt_val
                if heads == gt_val:
                    pre_verdict = "CORRECT"
                    pre_remarks = f"Audited Match ({gt_val} persons)"
                elif heads < gt_val:
                    pre_verdict = "UNDER_COUNTING"
                    pre_remarks = f"Audited GT was {gt_val} persons"
                elif heads > gt_val:
                    pre_verdict = "OVER_COUNTING"
                    pre_remarks = f"Audited GT was {gt_val} persons"

            records.append({
                "filename": fname,
                "video_stem": vstem,
                "track_id": track_id,
                "frame_idx": frame_idx,
                "info": info,
                "status": status,
                "is_violation": is_viol,
                "annotated_rel_path": f"dataset_helmet/annotated/annotated_{fname}",
                "pre_verdict": pre_verdict,
                "pre_gt": pre_gt,
                "pre_remarks": pre_remarks
            })
        return records

    # Fallback to legacy csv if comparison csv does not exist
    csv_path = os.path.join(OUTPUT_DIR, "triple_riding_results.csv")
    df = pd.read_csv(csv_path)
    records = []
    for _, row in df.iterrows():
        pcount = int(row.get("person_count", 0))
        raw_count = int(row.get("raw_person_count", pcount))
        is_viol = int(pcount >= 3)

        if pcount >= 3:
            status = f"Triple+ Riding ({pcount} Persons)"
        elif pcount == 2:
            status = "Double Riding (2 Persons)"
        elif pcount == 1:
            status = "Solo Rider (1 Person)"
        else:
            status = "No Rider Detected"

        records.append({
            "filename": str(row["filename"]),
            "video_stem": str(row.get("video_stem", "unknown")),
            "track_id": int(row.get("track_id", -1)),
            "frame_idx": int(row.get("frame_idx", 0)),
            "info": f"Riders: {pcount} (Raw: {raw_count})",
            "status": status,
            "is_violation": is_viol,
            "annotated_rel_path": str(row.get("annotated_rel_path"))
        })
    return records


def build_rickshaw_records():
    csv_path = os.path.join(OUTPUT_DIR, "rickshaw_overloading_batch_results.csv")
    df = pd.read_csv(csv_path)
    records = []
    for _, row in df.iterrows():
        is_overloaded = int(row.get("is_overloaded", 0))
        has_protrusion = int(row.get("has_protrusion", 0))
        is_viol = int(is_overloaded or has_protrusion)
        pcount = int(row.get("person_count", 0))

        if is_overloaded:
            status = f"Overloaded ({pcount} Pass. ≥ 4)"
        elif has_protrusion:
            status = "Spatial Protrusion (Violation)"
        elif pcount > 0:
            status = f"Normal Occupancy ({pcount} Pass.)"
        else:
            status = "Obscured / Dark Cabin"

        records.append({
            "filename": str(row["filename"]),
            "video_stem": str(row.get("video_stem", "unknown")),
            "track_id": int(row.get("track_id", -1)),
            "frame_idx": int(row.get("frame_idx", 0)),
            "info": f"Occupancy: {pcount} | Protrusion: {'YES' if has_protrusion else 'No'}",
            "status": status,
            "is_violation": is_viol,
            "annotated_rel_path": str(row.get("annotated_rel_path"))
        })
    return records


def main():
    print("=" * 70)
    print("🚀 GENERATING KEYBOARD-DRIVEN LABELLER VISUALIZERS FOR ALL 4 VIOLATIONS")
    print("=" * 70)

    # 1. Helmet Audit Visualizer (1,203 crops with new model predictions)
    h_records = build_helmet_records()
    generate_interactive_audit_html(
        title="Motorcycle Helmet Compliance & Violation Audit (New Model)",
        badge_emoji="🪖",
        storage_key="trafficguard_helmet_audit_v2",
        export_prefix="helmet_new_model",
        records=h_records,
        html_output_path=os.path.join(OUTPUT_DIR, "dataset_helmet", "visualizer.html"),
        accent_color="#f59e0b",
        status_label="Helmet Compliance",
        is_occupancy_audit=False
    )

    # 2. Seatbelt Audit Visualizer (573 crops)
    s_records = build_seatbelt_records()
    generate_interactive_audit_html(
        title="Car Seatbelt Compliance & Violation Audit",
        badge_emoji="🚗",
        storage_key="trafficguard_seatbelt_audit_v1",
        export_prefix="seatbelt",
        records=s_records,
        html_output_path=os.path.join(OUTPUT_DIR, "dataset_seatbelt", "visualizer.html"),
        accent_color="#3b82f6",
        status_label="Seatbelt Compliance",
        is_occupancy_audit=False
    )

    # 3. Motorcycle Triple Riding Visualizer (1,197 crops - Head Counting Method)
    t_records = build_triple_records()
    generate_interactive_audit_html(
        title="Motorcycle Triple Riding & Occupancy Audit (Head Counting Method)",
        badge_emoji="🏍️",
        storage_key="trafficguard_triple_audit_v2",
        export_prefix="triple_riding_head_method",
        records=t_records,
        html_output_path=os.path.join(OUTPUT_DIR, "triple_riding_visualizer.html"),
        accent_color="#ef4444",
        status_label="Head-Based Riding Occupancy",
        is_occupancy_audit=True
    )

    # 4. Rickshaw Overloading & Protrusions Visualizer (179 rickshaws)
    r_records = build_rickshaw_records()
    generate_interactive_audit_html(
        title="Rickshaw Overloading & Spatial Protrusion Audit",
        badge_emoji="🛺",
        storage_key="trafficguard_rickshaw_audit_v1",
        export_prefix="rickshaw_overloading",
        records=r_records,
        html_output_path=os.path.join(OUTPUT_DIR, "rickshaw_overloading_batch_visualizer.html"),
        accent_color="#10b981",
        status_label="Rickshaw Occupancy",
        is_occupancy_audit=True
    )

    print("=" * 70)
    print("✅ All 4 visualizers upgraded with Windscreen-Labeller-Style keyboard shortcuts!")
    print("=" * 70)


if __name__ == "__main__":
    main()
