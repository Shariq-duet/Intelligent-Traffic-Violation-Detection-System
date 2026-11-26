import os
import sys
import csv
import json
import webbrowser
from collections import defaultdict

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.normpath(os.path.join(TOOLS_DIR, ".."))

CSV_PATH = os.path.join(PROJECT_ROOT, "output", "overloading_results.csv")
HTML_PATH = os.path.join(PROJECT_ROOT, "output", "overloading_visualizer.html")
OUTPUT_BASE = os.path.join(PROJECT_ROOT, "output")

AUTO_OPEN_BROWSER = True


def extract_video_label(vehicle_id):
    """Extracts readable video prefix from folder names like 'id_Shutter_front_012'."""
    parts = vehicle_id.split("_")
    if len(parts) >= 3 and parts[0] == "id":
        return "_".join(parts[1:-1])
    return "default_video"


def main():
    if not os.path.exists(CSV_PATH):
        print(f"Error: {CSV_PATH} not found. Run scripts/overloading_detection.py first.")
        sys.exit(1)

    with open(CSV_PATH, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        print("No records found in overloading_results.csv.")
        sys.exit(0)

    # Group all frame rows by (video, vehicle_id) -> already uniquely encoded in vehicle_id
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["vehicle_id"]].append(r)

    vehicles = []
    for idx, (vid, v_rows) in enumerate(sorted(grouped.items()), start=1):
        v_rows_sorted = sorted(v_rows, key=lambda x: x["filename"])
        track_confirmed = any(
            str(x.get("track_confirmed_violation", "")).strip().lower() == "true"
            for x in v_rows_sorted
        )

        frames = []
        for f_idx, r in enumerate(v_rows_sorted):
            rider_count = int(r["rider_count"])
            bleed_cnt = int(r.get("filtered_bleed_count", 0))
            mean_conf = float(r.get("mean_conf", 0.0))
            ann_rel = os.path.relpath(r["annotated_path"], OUTPUT_BASE).replace("\\", "/")

            confs = [c for c in r.get("confidences", "").split(";") if c]
            lbls = [l for l in r.get("labels", "").split(";") if l]
            pills = [f"{lbl}: {float(cf)*100:.0f}%" for lbl, cf in zip(lbls, confs)]

            frames.append({
                "f_idx": f_idx,
                "filename": r["filename"],
                "rider_count": rider_count,
                "frame_status": r["frame_status"],
                "bleed_filtered": bleed_cnt,
                "mean_conf": mean_conf,
                "annotated_url": ann_rel,
                "pills": pills,
            })

        # Pick hero frame: prioritize highest rider_count, then highest mean_conf
        hero_frame = max(frames, key=lambda fr: (fr["rider_count"], fr["mean_conf"]))
        max_riders = max(fr["rider_count"] for fr in frames)
        viol_frame_count = sum(1 for fr in frames if fr["rider_count"] >= 3)
        total_bleed_filtered = sum(fr["bleed_filtered"] for fr in frames)

        if track_confirmed:
            group_status = "confirmed"
        elif viol_frame_count > 0:
            group_status = "fluke"
        elif max_riders == 2:
            group_status = "double"
        elif max_riders == 1:
            group_status = "solo"
        else:
            group_status = "zero"

        vehicles.append({
            "idx": idx,
            "vehicle_id": vid,
            "video_name": extract_video_label(vid),
            "group_status": group_status,
            "track_confirmed": track_confirmed,
            "max_riders": max_riders,
            "viol_frames": viol_frame_count,
            "total_frames": len(frames),
            "bleed_filtered": total_bleed_filtered,
            "hero_idx": hero_frame["f_idx"],
            "frames": frames,
        })

    total_vehicles = len(vehicles)
    total_crops = sum(v["total_frames"] for v in vehicles)
    confirmed_cnt = sum(1 for v in vehicles if v["group_status"] == "confirmed")
    fluke_cnt = sum(1 for v in vehicles if v["group_status"] == "fluke")
    bleed_veh_cnt = sum(1 for v in vehicles if v["bleed_filtered"] > 0)
    double_cnt = sum(1 for v in vehicles if v["group_status"] == "double")
    solo_cnt = sum(1 for v in vehicles if v["group_status"] == "solo")

    safe_json = json.dumps(vehicles).replace("</", "<\\/")

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Vehicle-Grouped Overloading Dev Audit</title>
  <style>
    :root {{
      --bg: #0b1120;
      --panel: #162032;
      --panel-alt: #1e293b;
      --border: #334155;
      --text: #f1f5f9;
      --muted: #94a3b8;
      --red: #ef4444;
      --amber: #f59e0b;
      --green: #10b981;
      --blue: #3b82f6;
      --cyan: #06b6d4;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      padding: 20px 28px 60px;
    }}
    .header {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 18px 22px;
      margin-bottom: 18px;
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 14px;
    }}
    .header h1 {{ font-size: 1.3rem; font-weight: 700; }}
    .header p {{ color: var(--muted); font-size: 0.85rem; margin-top: 4px; }}
    .actions {{ display: flex; gap: 10px; flex-wrap: wrap; }}
    .btn {{
      background: var(--panel-alt);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 8px 14px;
      font-size: 0.84rem;
      font-weight: 600;
      cursor: pointer;
    }}
    .btn:hover {{ border-color: var(--cyan); }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
      gap: 12px;
      margin-bottom: 18px;
    }}
    .kpi {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px 16px;
    }}
    .kpi-label {{ font-size: 0.74rem; color: var(--muted); text-transform: uppercase; }}
    .kpi-val {{ font-size: 1.45rem; font-weight: 800; margin-top: 4px; }}
    .controls {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 14px 16px;
      margin-bottom: 20px;
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      gap: 12px;
      align-items: center;
    }}
    .tabs {{ display: flex; flex-wrap: wrap; gap: 6px; }}
    .tab {{
      background: var(--panel-alt);
      color: var(--muted);
      border: 1px solid var(--border);
      border-radius: 7px;
      padding: 7px 12px;
      font-size: 0.82rem;
      font-weight: 600;
      cursor: pointer;
    }}
    .tab.active {{ background: var(--cyan); color: #0b1120; border-color: var(--cyan); }}
    .tab.active.danger {{ background: var(--red); color: #fff; border-color: var(--red); }}
    .inputs {{ display: flex; gap: 8px; flex-wrap: wrap; }}
    select, input[type="text"] {{
      background: #0b1120;
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 7px;
      padding: 7px 11px;
      font-size: 0.83rem;
    }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(390px, 1fr));
      gap: 20px;
    }}
    .card {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      overflow: hidden;
      display: flex;
      flex-direction: column;
    }}
    .card.confirmed {{ border-left: 4px solid var(--red); }}
    .card.fluke {{ border-left: 4px solid var(--amber); }}
    .hero-box {{
      position: relative;
      height: 280px;
      background: #050811;
      cursor: zoom-in;
    }}
    .hero-box img {{
      width: 100%;
      height: 100%;
      object-fit: contain;
    }}
    .badge {{
      position: absolute;
      top: 10px;
      right: 10px;
      padding: 4px 9px;
      border-radius: 6px;
      font-size: 0.74rem;
      font-weight: 700;
      background: rgba(15, 23, 42, 0.92);
      border: 1px solid var(--border);
    }}
    .badge-red {{ background: rgba(239,68,68,0.92); color: #fff; border-color: #fca5a5; }}
    .badge-amber {{ background: rgba(245,158,11,0.92); color: #0b1120; }}
    .badge-blue {{ background: rgba(59,130,246,0.9); color: #fff; }}
    .badge-green {{ background: rgba(16,185,129,0.9); color: #fff; }}
    .filmstrip {{
      display: flex;
      gap: 6px;
      padding: 8px 12px;
      background: #0b1120;
      border-top: 1px solid var(--border);
      border-bottom: 1px solid var(--border);
      overflow-x: auto;
    }}
    .thumb {{
      position: relative;
      width: 64px;
      height: 54px;
      flex-shrink: 0;
      border-radius: 5px;
      overflow: hidden;
      border: 2px solid transparent;
      cursor: pointer;
      background: #050811;
    }}
    .thumb.active {{ border-color: var(--cyan); }}
    .thumb.viol {{ border-bottom: 2px solid var(--red); }}
    .thumb img {{ width: 100%; height: 100%; object-fit: cover; }}
    .thumb-tag {{
      position: absolute;
      bottom: 1px;
      right: 2px;
      background: rgba(0,0,0,0.78);
      color: #fff;
      font-size: 0.65rem;
      padding: 0 4px;
      border-radius: 3px;
      font-weight: 700;
    }}
    .body {{ padding: 14px; display: flex; flex-direction: column; gap: 10px; flex: 1; }}
    .meta {{ display: flex; justify-content: space-between; font-size: 0.8rem; color: var(--muted); }}
    .meta strong {{ color: var(--text); font-size: 0.9rem; }}
    .pills {{ display: flex; flex-wrap: wrap; gap: 5px; }}
    .pill {{
      font-size: 0.72rem;
      padding: 2px 7px;
      border-radius: 4px;
      background: var(--panel-alt);
      border: 1px solid var(--border);
      color: #cbd5e1;
    }}
    .review {{
      margin-top: auto;
      background: #0b1120;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px;
      display: flex;
      flex-direction: column;
      gap: 8px;
    }}
    .rate-row {{ display: flex; flex-wrap: wrap; gap: 5px; }}
    .rate-btn {{
      font-size: 0.72rem;
      padding: 4px 8px;
      border-radius: 5px;
      background: var(--panel);
      color: var(--muted);
      border: 1px solid var(--border);
      cursor: pointer;
    }}
    .rate-btn.sel-Accurate {{ background: rgba(16,185,129,0.2); border-color: var(--green); color: #34d399; }}
    .rate-btn.sel-Over-count {{ background: rgba(245,158,11,0.2); border-color: var(--amber); color: #fbbf24; }}
    .rate-btn.sel-Under-count {{ background: rgba(239,68,68,0.2); border-color: var(--red); color: #f87171; }}
    .rate-btn.sel-Neighbor-Bleed {{ background: rgba(6,182,212,0.2); border-color: var(--cyan); color: #67e8f9; }}
    .rate-btn.sel-Ambiguous {{ background: rgba(148,163,184,0.2); border-color: #94a3b8; color: #e2e8f0; }}
    .remark {{ width: 100%; }}
    .modal {{
      display: none;
      position: fixed;
      inset: 0;
      background: rgba(0,0,0,0.88);
      z-index: 100;
      align-items: center;
      justify-content: center;
      padding: 20px;
      cursor: zoom-out;
    }}
    .modal.active {{ display: flex; }}
    .modal img {{ max-width: 94vw; max-height: 90vh; border-radius: 8px; }}
  </style>
</head>
<body>
  <div class="header">
    <div>
      <h1>Grouped Vehicle Overloading Audit (1 Card = 1 Unique Bike per Video)</h1>
      <p>Collapsed {total_crops} evaluated crops into {total_vehicles} unique motorcycle tracks — click thumbnails in any card to inspect all frames</p>
    </div>
    <div class="actions">
      <button class="btn" onclick="exportCSV()">Export Vehicle Audit CSV</button>
      <button class="btn" onclick="exportJSON()">Export Vehicle Audit JSON</button>
    </div>
  </div>

  <div class="kpi-grid">
    <div class="kpi"><div class="kpi-label">Unique Bikes (Cards)</div><div class="kpi-val">{total_vehicles}</div></div>
    <div class="kpi"><div class="kpi-label">Total Crops Evaluated</div><div class="kpi-val">{total_crops}</div></div>
    <div class="kpi"><div class="kpi-label">Confirmed Challans</div><div class="kpi-val" style="color:var(--red)">{confirmed_cnt}</div></div>
    <div class="kpi"><div class="kpi-label">Single-Frame Flukes Blocked</div><div class="kpi-val" style="color:var(--amber)">{fluke_cnt}</div></div>
    <div class="kpi"><div class="kpi-label">Bikes With Bleed Filtered</div><div class="kpi-val" style="color:var(--cyan)">{bleed_veh_cnt}</div></div>
  </div>

  <div class="controls">
    <div class="tabs">
      <button class="tab active" onclick="setTab('all', this)">All Bikes ({total_vehicles})</button>
      <button class="tab danger" onclick="setTab('confirmed', this)">Confirmed Challans ({confirmed_cnt})</button>
      <button class="tab" onclick="setTab('fluke', this)">Single-Frame Flukes ({fluke_cnt})</button>
      <button class="tab" onclick="setTab('bleed', this)">Bleed Filtered ({bleed_veh_cnt})</button>
      <button class="tab" onclick="setTab('double', this)">Double ({double_cnt})</button>
      <button class="tab" onclick="setTab('solo', this)">Solo ({solo_cnt})</button>
    </div>
    <div class="inputs">
      <select id="reviewSel" onchange="render()">
        <option value="all">All Review Statuses</option>
        <option value="unreviewed">Unreviewed</option>
        <option value="Accurate">Accurate</option>
        <option value="Over-count">Over-count</option>
        <option value="Under-count">Under-count</option>
        <option value="Neighbor-Bleed">Neighbor Bleed</option>
        <option value="Ambiguous">Ambiguous</option>
      </select>
      <input type="text" id="searchBox" placeholder="Search video or vehicle_id..." oninput="render()" />
    </div>
  </div>

  <div class="grid" id="grid"></div>

  <div class="modal" id="modal" onclick="this.classList.remove('active')">
    <img id="modalImg" src="" alt="Zoomed crop" />
  </div>

<script>
const VEHICLES = {safe_json};
const STORE_KEY = "GROUPED_OVERLOADING_AUDIT_V1";
let ratings = JSON.parse(localStorage.getItem(STORE_KEY) || "{{}}");
let selectedFrameMap = {{}};
let currentTab = "all";

function saveStore() {{
  localStorage.setItem(STORE_KEY, JSON.stringify(ratings));
}}

function setRate(vid, val) {{
  if (!ratings[vid]) ratings[vid] = {{}};
  ratings[vid].rating = val;
  saveStore();
  render();
}}

function setRemark(vid, val) {{
  if (!ratings[vid]) ratings[vid] = {{}};
  ratings[vid].remark = val;
  saveStore();
}}

function selectFrame(vid, fIdx) {{
  selectedFrameMap[vid] = fIdx;
  render();
}}

function setTab(t, btn) {{
  currentTab = t;
  document.querySelectorAll(".tab").forEach(b => b.classList.remove("active"));
  btn.classList.add("active");
  render();
}}

function zoomImg(src) {{
  document.getElementById("modalImg").src = src;
  document.getElementById("modal").classList.add("active");
}}

function render() {{
  const q = document.getElementById("searchBox").value.trim().toLowerCase();
  const rev = document.getElementById("reviewSel").value;

  const filtered = VEHICLES.filter(v => {{
    if (currentTab === "confirmed" && v.group_status !== "confirmed") return false;
    if (currentTab === "fluke" && v.group_status !== "fluke") return false;
    if (currentTab === "bleed" && v.bleed_filtered <= 0) return false;
    if (currentTab === "double" && v.group_status !== "double") return false;
    if (currentTab === "solo" && v.group_status !== "solo") return false;
    if (q && !(v.vehicle_id.toLowerCase().includes(q) || v.video_name.toLowerCase().includes(q))) return false;

    const r = ratings[v.vehicle_id] || {{}};
    if (rev === "unreviewed" && r.rating) return false;
    if (rev !== "all" && rev !== "unreviewed" && r.rating !== rev) return false;
    return true;
  }});

  document.getElementById("grid").innerHTML = filtered.map(v => {{
    const activeIdx = selectedFrameMap[v.vehicle_id] !== undefined ? selectedFrameMap[v.vehicle_id] : v.hero_idx;
    const activeFrame = v.frames[activeIdx] || v.frames[0];
    const r = ratings[v.vehicle_id] || {{}};
    const curRate = r.rating || "";
    const curRem = r.remark || "";

    let badgeCls = "badge";
    let badgeTxt = `Max ${{v.max_riders}} Riders`;
    if (v.group_status === "confirmed") {{
      badgeCls = "badge badge-red";
      badgeTxt = `CHALLAN (${{v.viol_frames}}/${{v.total_frames}} frames)`;
    }} else if (v.group_status === "fluke") {{
      badgeCls = "badge badge-amber";
      badgeTxt = `FLUKE (${{v.viol_frames}}/${{v.total_frames}} frames)`;
    }} else if (v.group_status === "double") {{
      badgeCls = "badge badge-blue";
      badgeTxt = `2 Riders (${{v.total_frames}} crops)`;
    }} else if (v.group_status === "solo") {{
      badgeCls = "badge badge-green";
      badgeTxt = `1 Rider (${{v.total_frames}} crops)`;
    }}

    const cardCls = v.group_status === "confirmed" ? "card confirmed"
                  : v.group_status === "fluke" ? "card fluke" : "card";

    const thumbsHtml = v.frames.map(fr => {{
      const act = fr.f_idx === activeIdx ? "active" : "";
      const viol = fr.rider_count >= 3 ? "viol" : "";
      return `
        <div class="thumb ${{act}} ${{viol}}" title="${{fr.filename}} (${{fr.rider_count}} riders)"
             onclick="selectFrame('${{v.vehicle_id}}', ${{fr.f_idx}})">
          <img src="${{fr.annotated_url}}" loading="lazy" alt="${{fr.filename}}" />
          <span class="thumb-tag">${{fr.rider_count}}p</span>
        </div>
      `;
    }}).join("");

    const opts = ["Accurate", "Over-count", "Under-count", "Neighbor-Bleed", "Ambiguous"];
    const btns = opts.map(o => {{
      const sel = curRate === o ? `sel-${{o}}` : "";
      return `<button class="rate-btn ${{sel}}" onclick="setRate('${{v.vehicle_id}}', '${{o}}')">${{o.replace("-", " ")}}</button>`;
    }}).join("");

    const pills = activeFrame.pills.map(p => `<span class="pill">${{p}}</span>`).join("") || `<span class="pill">No riders in frame</span>`;
    const bleedPill = v.bleed_filtered > 0 ? `<span class="pill" style="color:#67e8f9">Track bleed filtered: ${{v.bleed_filtered}}</span>` : "";

    return `
      <div class="${{cardCls}}">
        <div class="hero-box" onclick="zoomImg('${{activeFrame.annotated_url}}')">
          <img src="${{activeFrame.annotated_url}}" loading="lazy" alt="${{activeFrame.filename}}" />
          <span class="${{badgeCls}}">${{badgeTxt}}</span>
        </div>
        <div class="filmstrip">${{thumbsHtml}}</div>
        <div class="body">
          <div class="meta">
            <strong>${{v.vehicle_id}}</strong>
            <span>Video: ${{v.video_name}}</span>
          </div>
          <div class="meta">
            <span>Viewing crop ${{activeIdx + 1}}/${{v.total_frames}}: ${{activeFrame.filename}}</span>
          </div>
          <div class="pills">${{pills}} ${{bleedPill}}</div>
          <div class="review">
            <div class="rate-row">${{btns}}</div>
            <input type="text" class="remark" placeholder="Add vehicle audit remark..."
                   value="${{curRem.replace(/"/g, '&quot;')}}"
                   onchange="setRemark('${{v.vehicle_id}}', this.value)" />
          </div>
        </div>
      </div>
    `;
  }}).join("");
}}

function exportCSV() {{
  const headers = ["vehicle_id", "video_name", "group_status", "max_riders", "viol_frames", "total_frames", "bleed_filtered", "audit_rating", "audit_remark"];
  const lines = VEHICLES.map(v => {{
    const r = ratings[v.vehicle_id] || {{}};
    return [
      v.vehicle_id, `"${{v.video_name}}"`, v.group_status, v.max_riders, v.viol_frames, v.total_frames, v.bleed_filtered,
      `"${{r.rating || "Unreviewed"}}"`, `"${{(r.remark || "").replace(/"/g, '""')}}"`
    ].join(",");
  }});
  const blob = new Blob([[headers.join(","), ...lines].join("\\n")], {{ type: "text/csv" }});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "grouped_overloading_audit.csv";
  a.click();
}}

function exportJSON() {{
  const out = VEHICLES.map(v => ({{
    ...v,
    audit_rating: (ratings[v.vehicle_id] || {{}}).rating || "Unreviewed",
    audit_remark: (ratings[v.vehicle_id] || {{}}).remark || "",
  }}));
  const blob = new Blob([JSON.stringify(out, null, 2)], {{ type: "application/json" }});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "grouped_overloading_audit.json";
  a.click();
}}

render();
</script>
</body>
</html>
"""

    with open(HTML_PATH, "w", encoding="utf-8") as f:
        f.write(html_content)

    print(f"Generated vehicle-grouped visualizer: {HTML_PATH}")
    if AUTO_OPEN_BROWSER:
        webbrowser.open("file://" + os.path.abspath(HTML_PATH))


if __name__ == "__main__":
    main()