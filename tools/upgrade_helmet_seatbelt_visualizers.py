"""
Upgrade Helmet and Seatbelt Visualizers with Label & Violation Filtering
------------------------------------------------------------------------
Parses output/dataset_helmet/labels and output/dataset_seatbelt/labels,
incorporates class labels into the visualizer data, and adds interactive
filter buttons (Violations vs. Compliant vs. All), KPIs, and violation badges.
"""

import os
import sys
import json
import pandas as pd

# Fix Windows console encoding
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.normpath(os.path.join(SCRIPT_DIR, ".."))
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")


def upgrade_helmet_visualizer():
    base_dir = os.path.join(OUTPUT_DIR, "dataset_helmet")
    manifest_path = os.path.join(base_dir, "manifest.csv")
    labels_dir = os.path.join(base_dir, "labels")
    html_path = os.path.join(base_dir, "visualizer.html")

    if not os.path.exists(manifest_path):
        print(f"❌ Helmet manifest not found: {manifest_path}")
        return

    df = pd.read_csv(manifest_path)
    records = []

    for _, row in df.iterrows():
        fname = row["filename"]
        base_stem = os.path.splitext(fname)[0]
        lbl_file = os.path.join(labels_dir, f"{base_stem}.txt")

        has_helmet = False
        no_helmet = False
        box_count = 0

        if os.path.exists(lbl_file):
            with open(lbl_file, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        cls_id = int(parts[0])
                        box_count += 1
                        if cls_id == 0:
                            has_helmet = True
                        elif cls_id == 1:
                            no_helmet = True

        status = "Unlabeled"
        if no_helmet:
            status = "Without Helmet"
        elif has_helmet:
            status = "With Helmet"

        records.append({
            "filename": fname,
            "video_stem": str(row.get("video_stem", "unknown")),
            "track_id": int(row.get("track_id", -1)),
            "frame_idx": int(row.get("frame_idx", 0)),
            "crop_w": int(row.get("crop_w", 0)),
            "crop_h": int(row.get("crop_h", 0)),
            "sharpness": round(float(row.get("sharpness", 0.0)), 1),
            "status": status,
            "is_violation": int(no_helmet),
            "box_count": box_count,
            "rel_url": f"images/{fname}"
        })

    total = len(records)
    viol_count = sum(1 for r in records if r["status"] == "Without Helmet")
    comp_count = sum(1 for r in records if r["status"] == "With Helmet")
    unlab_count = sum(1 for r in records if r["status"] == "Unlabeled")

    json_str = json.dumps(records)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Motorcycle Helmet Compliance & Violation Audit</title>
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
      display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 20px;
    }}
    .card {{
      background: var(--card); border: 1px solid var(--border);
      border-radius: 14px; overflow: hidden; display: flex; flex-direction: column;
      transition: transform 0.2s, border-color 0.2s;
    }}
    .card:hover {{ transform: translateY(-3px); border-color: rgba(245, 158, 11, 0.4); }}
    .card.violation {{ border-color: rgba(239, 68, 68, 0.6); box-shadow: 0 0 15px rgba(239, 68, 68, 0.2); }}
    .img-wrap {{ width: 100%; height: 300px; background: #000; overflow: hidden; cursor: zoom-in; }}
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
      <div class="badge">🪖</div>
      <div>
        <h1>Motorcycle & Helmet Compliance Audit Visualizer</h1>
        <p>Complete dataset audit verifying helmet compliance, non-compliance violations, and edge sharpness</p>
      </div>
    </div>
  </header>

  <section class="kpi-grid">
    <div class="kpi-card">
      <span class="kpi-label">Total Motorcycle Crops</span>
      <span class="kpi-val">{total}</span>
    </div>
    <div class="kpi-card">
      <span class="kpi-label">Without Helmet (Violations)</span>
      <span class="kpi-val danger">{viol_count}</span>
    </div>
    <div class="kpi-card">
      <span class="kpi-label">With Helmet (Compliant)</span>
      <span class="kpi-val success">{comp_count}</span>
    </div>
    <div class="kpi-card">
      <span class="kpi-label">Unlabeled / Under Review</span>
      <span class="kpi-val">{unlab_count}</span>
    </div>
  </section>

  <div class="controls">
    <div class="filter-group">
      <button class="btn active" onclick="setFilter('all')">All Crops ({total})</button>
      <button class="btn btn-danger" onclick="setFilter('no_helmet')">🚨 Without Helmet ({viol_count})</button>
      <button class="btn btn-success" onclick="setFilter('with_helmet')">✅ With Helmet ({comp_count})</button>
      <button class="btn" onclick="setFilter('unlabeled')">⚪ Unlabeled ({unlab_count})</button>
    </div>
    <input type="text" class="search-input" id="searchBox" placeholder="Filter by Bike ID or Video..." oninput="render()">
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
        if (currentFilter === 'no_helmet' && d.status !== 'Without Helmet') return false;
        if (currentFilter === 'with_helmet' && d.status !== 'With Helmet') return false;
        if (currentFilter === 'unlabeled' && d.status !== 'Unlabeled') return false;
        if (q && !d.filename.toLowerCase().includes(q) && !d.video_stem.toLowerCase().includes(q) && !String(d.track_id).includes(q)) return false;
        return true;
      }});

      filtered.forEach(d => {{
        const isViol = d.status === 'Without Helmet';
        const card = document.createElement('div');
        card.className = 'card' + (isViol ? ' violation' : '');
        card.innerHTML = `
          <div class="img-wrap" onclick="openModal('${{d.rel_url}}')">
            <img src="${{d.rel_url}}" loading="lazy" alt="Motorcycle Crop">
          </div>
          <div class="card-body">
            <div class="card-meta">
              <span>Bike #${{d.track_id}}</span>
              <span class="tag ${{isViol ? 'danger' : (d.status === 'With Helmet' ? 'success' : '')}}">
                ${{d.status === 'Without Helmet' ? '🚨 NO HELMET' : (d.status === 'With Helmet' ? '✅ WITH HELMET' : '⚪ REVIEW')}}
              </span>
            </div>
            <div class="tags">
              <span class="tag">${{d.video_stem}}</span>
              <span class="tag">Frame #${{d.frame_idx}}</span>
              <span class="tag highlight">Sharpness: ${{Math.round(d.sharpness)}}</span>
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
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"✅ Upgraded Helmet Visualizer: {html_path} ({viol_count} violations, {comp_count} compliant)")


def upgrade_seatbelt_visualizer():
    base_dir = os.path.join(OUTPUT_DIR, "dataset_seatbelt")
    manifest_path = os.path.join(base_dir, "manifest.csv")
    labels_dir = os.path.join(base_dir, "labels")
    html_path = os.path.join(base_dir, "visualizer.html")

    if not os.path.exists(manifest_path):
        print(f"❌ Seatbelt manifest not found: {manifest_path}")
        return

    df = pd.read_csv(manifest_path)
    records = []

    for _, row in df.iterrows():
        fname = row["filename"]
        base_stem = os.path.splitext(fname)[0]
        lbl_file = os.path.join(labels_dir, f"{base_stem}.txt")

        has_belt = False
        no_belt = False
        box_count = 0

        if os.path.exists(lbl_file):
            with open(lbl_file, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        cls_id = int(parts[0])
                        box_count += 1
                        if cls_id == 0:
                            no_belt = True
                        elif cls_id == 1:
                            has_belt = True

        status = "Unlabeled"
        if no_belt:
            status = "No Seatbelt"
        elif has_belt:
            status = "Seatbelt"

        records.append({
            "filename": fname,
            "video_stem": str(row.get("video_stem", "unknown")),
            "track_id": int(row.get("track_id", -1)),
            "frame_idx": int(row.get("frame_idx", 0)),
            "crop_w": int(row.get("crop_w", 0)),
            "crop_h": int(row.get("crop_h", 0)),
            "sharpness": round(float(row.get("sharpness", 0.0)), 1),
            "status": status,
            "is_violation": int(no_belt),
            "box_count": box_count,
            "rel_url": f"images/{fname}"
        })

    total = len(records)
    viol_count = sum(1 for r in records if r["status"] == "No Seatbelt")
    comp_count = sum(1 for r in records if r["status"] == "Seatbelt")
    unlab_count = sum(1 for r in records if r["status"] == "Unlabeled")

    json_str = json.dumps(records)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Seatbelt Compliance & Violation Audit Visualizer</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap" rel="stylesheet">
  <style>
    :root {{
      --bg: #0b0f19;
      --card: rgba(18, 25, 41, 0.85);
      --border: rgba(255, 255, 255, 0.08);
      --accent: #3b82f6;
      --danger: #ef4444;
      --success: #10b981;
      --text: #f3f4f6;
      --muted: #9ca3af;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: 'Inter', sans-serif;
      background: radial-gradient(circle at 50% 0%, #172554 0%, var(--bg) 75%);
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
      background: linear-gradient(135deg, #3b82f6, #ef4444); width: 56px; height: 56px;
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
    .btn.active.btn-danger {{ background: var(--danger); border-color: var(--danger); color: #fff; }}
    .btn.active.btn-success {{ background: var(--success); border-color: var(--success); color: #fff; }}
    .search-input {{
      background: rgba(0,0,0,0.4); border: 1px solid var(--border);
      border-radius: 8px; padding: 8px 14px; color: #fff; font-size: 13px; outline: none; width: 300px;
    }}
    .grid {{
      display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 20px;
    }}
    .card {{
      background: var(--card); border: 1px solid var(--border);
      border-radius: 14px; overflow: hidden; display: flex; flex-direction: column;
      transition: transform 0.2s, border-color 0.2s;
    }}
    .card:hover {{ transform: translateY(-3px); border-color: rgba(59, 130, 246, 0.4); }}
    .card.violation {{ border-color: rgba(239, 68, 68, 0.6); box-shadow: 0 0 15px rgba(239, 68, 68, 0.2); }}
    .img-wrap {{ width: 100%; height: 300px; background: #000; overflow: hidden; cursor: zoom-in; }}
    .img-wrap img {{ width: 100%; height: 100%; object-fit: contain; }}
    .card-body {{ padding: 14px 16px; display: flex; flex-direction: column; gap: 8px; }}
    .card-meta {{ display: flex; justify-content: space-between; font-size: 13px; font-weight: 600; }}
    .tags {{ display: flex; gap: 6px; flex-wrap: wrap; }}
    .tag {{
      font-size: 11px; font-family: 'JetBrains Mono', monospace; padding: 2px 7px;
      border-radius: 4px; background: rgba(255,255,255,0.06); border: 1px solid rgba(255,255,255,0.08); color: var(--muted);
    }}
    .tag.highlight {{ color: #60a5fa; border-color: rgba(96, 165, 250, 0.3); }}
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
      <div class="badge">🚗</div>
      <div>
        <h1>Seatbelt Compliance & Violation Audit Visualizer</h1>
        <p>Complete dataset audit verifying driver/passenger seatbelt compliance through car windshields</p>
      </div>
    </div>
  </header>

  <section class="kpi-grid">
    <div class="kpi-card">
      <span class="kpi-label">Total Windshield Crops</span>
      <span class="kpi-val">{total}</span>
    </div>
    <div class="kpi-card">
      <span class="kpi-label">No Seatbelt (Violations)</span>
      <span class="kpi-val danger">{viol_count}</span>
    </div>
    <div class="kpi-card">
      <span class="kpi-label">Seatbelt Compliant</span>
      <span class="kpi-val success">{comp_count}</span>
    </div>
    <div class="kpi-card">
      <span class="kpi-label">Unlabeled / Under Review</span>
      <span class="kpi-val">{unlab_count}</span>
    </div>
  </section>

  <div class="controls">
    <div class="filter-group">
      <button class="btn active" onclick="setFilter('all')">All Windshields ({total})</button>
      <button class="btn btn-danger" onclick="setFilter('no_seatbelt')">🚨 No Seatbelt ({viol_count})</button>
      <button class="btn btn-success" onclick="setFilter('seatbelt')">✅ Compliant ({comp_count})</button>
      <button class="btn" onclick="setFilter('unlabeled')">⚪ Unlabeled ({unlab_count})</button>
    </div>
    <input type="text" class="search-input" id="searchBox" placeholder="Filter by Car ID or Video..." oninput="render()">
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
        if (currentFilter === 'no_seatbelt' && d.status !== 'No Seatbelt') return false;
        if (currentFilter === 'seatbelt' && d.status !== 'Seatbelt') return false;
        if (currentFilter === 'unlabeled' && d.status !== 'Unlabeled') return false;
        if (q && !d.filename.toLowerCase().includes(q) && !d.video_stem.toLowerCase().includes(q) && !String(d.track_id).includes(q)) return false;
        return true;
      }});

      filtered.forEach(d => {{
        const isViol = d.status === 'No Seatbelt';
        const card = document.createElement('div');
        card.className = 'card' + (isViol ? ' violation' : '');
        card.innerHTML = `
          <div class="img-wrap" onclick="openModal('${{d.rel_url}}')">
            <img src="${{d.rel_url}}" loading="lazy" alt="Windshield Crop">
          </div>
          <div class="card-body">
            <div class="card-meta">
              <span>Car #${{d.track_id}}</span>
              <span class="tag ${{isViol ? 'danger' : (d.status === 'Seatbelt' ? 'success' : '')}}">
                ${{d.status === 'No Seatbelt' ? '🚨 NO SEATBELT' : (d.status === 'Seatbelt' ? '✅ COMPLIANT' : '⚪ REVIEW')}}
              </span>
            </div>
            <div class="tags">
              <span class="tag">${{d.video_stem}}</span>
              <span class="tag">Frame #${{d.frame_idx}}</span>
              <span class="tag highlight">Sharpness: ${{Math.round(d.sharpness)}}</span>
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
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"✅ Upgraded Seatbelt Visualizer: {html_path} ({viol_count} violations, {comp_count} compliant)")


if __name__ == "__main__":
    upgrade_helmet_visualizer()
    upgrade_seatbelt_visualizer()
