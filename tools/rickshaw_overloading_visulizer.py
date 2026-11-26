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

CSV_PATH = os.path.join(PROJECT_ROOT, "output", "rickshaw_overloading_results.csv")
HTML_PATH = os.path.join(PROJECT_ROOT, "output", "rickshaw_overloading_visualizer.html")
OUTPUT_BASE = os.path.join(PROJECT_ROOT, "output")

AUTO_OPEN_BROWSER = True


def extract_video_label(vehicle_id):
    parts = vehicle_id.split("_")
    if len(parts) >= 3 and parts[0] == "id":
        return "_".join(parts[1:-1])
    return "default_video"


def is_truthy(val):
    return str(val).strip().lower() in ("true", "1", "yes")


def main():
    if not os.path.exists(CSV_PATH):
        print(f"Error: {CSV_PATH} not found. Run scripts/rickshaw_overloading_detection.py first.")
        sys.exit(1)

    with open(CSV_PATH, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        print("No records found in rickshaw_overloading_results.csv.")
        sys.exit(0)

    grouped = defaultdict(list)
    for r in rows:
        grouped[r["vehicle_id"]].append(r)

    vehicles = []
    for idx, (vid, v_rows) in enumerate(sorted(grouped.items()), start=1):
        v_rows_sorted = sorted(v_rows, key=lambda x: x["filename"])
        track_confirmed = any(
            is_truthy(x.get("track_confirmed_violation", ""))
            for x in v_rows_sorted
        )
        view_mode = v_rows_sorted[0].get("view_mode", "front_seat_lateral")
        viol_limit = int(v_rows_sorted[0].get("viol_limit", 2))

        frames = []
        for f_idx, r in enumerate(v_rows_sorted):
            occ_count = int(r.get("occupant_count", 0))
            bleed_cnt = int(r.get("filtered_bleed_count", 0))
            mean_conf = float(r.get("mean_conf", 0.0))
            frame_status = str(r.get("frame_status", "")).strip().lower()

            # Support both explicit frame_violation column and frame_status / count derivation
            if "frame_violation" in r and str(r["frame_violation"]).strip() != "":
                frame_viol = is_truthy(r["frame_violation"])
            else:
                frame_viol = (frame_status == "overloading_frame") or (occ_count >= viol_limit)

            ann_path = r.get("annotated_path", "")
            ann_rel = os.path.relpath(ann_path, OUTPUT_BASE).replace("\\", "/") if ann_path else ""

            confs = [c for c in r.get("confidences", "").split(";") if c]
            cues = [c for c in r.get("cues", "").split(";") if c]
            pills = [f"{cue}: {float(cf)*100:.0f}%" for cue, cf in zip(cues, confs)]

            frames.append({
                "f_idx": f_idx,
                "filename": r["filename"],
                "occupant_count": occ_count,
                "frame_violation": frame_viol,
                "bleed_filtered": bleed_cnt,
                "mean_conf": mean_conf,
                "annotated_url": ann_rel,
                "pills": pills,
            })

        hero_frame = max(frames, key=lambda fr: (fr["frame_violation"], fr["occupant_count"], fr["mean_conf"]))
        max_occ = max(fr["occupant_count"] for fr in frames)
        viol_frame_count = sum(1 for fr in frames if fr["frame_violation"])
        total_bleed = sum(fr["bleed_filtered"] for fr in frames)

        if track_confirmed:
            group_status = "confirmed"
        elif viol_frame_count > 0:
            group_status = "fluke"
        else:
            group_status = "legal"

        vehicles.append({
            "idx": idx,
            "vehicle_id": vid,
            "video_name": extract_video_label(vid),
            "view_mode": view_mode,
            "viol_limit": viol_limit,
            "group_status": group_status,
            "max_occ": max_occ,
            "viol_frames": viol_frame_count,
            "total_frames": len(frames),
            "bleed_filtered": total_bleed,
            "hero_idx": hero_frame["f_idx"],
            "frames": frames,
        })

    total_vehicles = len(vehicles)
    total_crops = sum(v["total_frames"] for v in vehicles)
    confirmed_cnt = sum(1 for v in vehicles if v["group_status"] == "confirmed")
    fluke_cnt = sum(1 for v in vehicles if v["group_status"] == "fluke")
    front_cnt = sum(1 for v in vehicles if v["view_mode"] in ("front_seat_lateral", "front_cockpit"))
    rear_cnt = sum(1 for v in vehicles if v["view_mode"] == "rear_cabin")

    safe_json = json.dumps(vehicles).replace("</", "<\\/")

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Grouped Auto-Rickshaw Overloading Audit</title>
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
    .hero-box img {{ width: 100%; height: 100%; object-fit: contain; }}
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
      background: rgba(0,0,0,0.8);
      color: #fff;
      font-size: 0.62rem;
      padding: 0 3px;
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
    .rate-btn.sel-Pedestrian-Bleed {{ background: rgba(6,182,212,0.2); border-color: var(--cyan); color: #67e8f9; }}
    .rate-btn.sel-Over-count {{ background: rgba(245,158,11,0.2); border-color: var(--amber); color: #fbbf24; }}
    .rate-btn.sel-Under-count {{ background: rgba(239,68,68,0.2); border-color: var(--red); color: #f87171; }}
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
      <h1>Grouped Auto-Rickshaw Overloading Audit (1 Card = 1 Unique Rickshaw)</h1>
      <p>Lateral front-seat wing detection (Left/Right front passengers) + rear cabin fusion across {total_vehicles} rickshaws ({total_crops} crops)</p>
    </div>
    <div class="actions">
      <button class="btn" onclick="exportCSV()">Export Rickshaw Audit CSV</button>
      <button class="btn" onclick="exportJSON()">Export Rickshaw Audit JSON</button>
    </div>
  </div>

  <div class="kpi-grid">
    <div class="kpi"><div class="kpi-label">Unique Rickshaws</div><div class="kpi-val">{total_vehicles}</div></div>
    <div class="kpi"><div class="kpi-label">Confirmed Overloading</div><div class="kpi-val" style="color:var(--red)">{confirmed_cnt}</div></div>
    <div class="kpi"><div class="kpi-label">Single-Frame Flukes</div><div class="kpi-val" style="color:var(--amber)">{fluke_cnt}</div></div>
    <div class="kpi"><div class="kpi-label">Front Lateral Tracks</div><div class="kpi-val">{front_cnt}</div></div>
    <div class="kpi"><div class="kpi-label">Rear Cabin Tracks</div><div class="kpi-val">{rear_cnt}</div></div>
  </div>

  <div class="controls">
    <div class="tabs">
      <button class="tab active" onclick="setTab('all', this)">All ({total_vehicles})</button>
      <button class="tab danger" onclick="setTab('confirmed', this)">Confirmed Challans ({confirmed_cnt})</button>
      <button class="tab" onclick="setTab('fluke', this)">Single-Frame Flukes ({fluke_cnt})</button>
      <button class="tab" onclick="setTab('front_view', this)">Front Lateral ({front_cnt})</button>
      <button class="tab" onclick="setTab('rear_cabin', this)">Rear Cabin ({rear_cnt})</button>
    </div>
    <div class="inputs">
      <select id="reviewSel" onchange="render()">
        <option value="all">All Review Statuses</option>
        <option value="unreviewed">Unreviewed</option>
        <option value="Accurate">Accurate</option>
        <option value="Pedestrian-Bleed">Pedestrian Bleed</option>
        <option value="Over-count">Over-count</option>
        <option value="Under-count">Under-count</option>
        <option value="Ambiguous">Ambiguous</option>
      </select>
      <input type="text" id="searchBox" placeholder="Search video or vehicle_id..." oninput="render()" />
    </div>
  </div>

  <div class="grid" id="grid"></div>

  <div class="modal" id="modal" onclick="this.classList.remove('active')">
    <img id="modalImg" src="" alt="Zoomed rickshaw" />
  </div>

<script>
const VEHICLES = {safe_json};
const STORE_KEY = "RICKSHAW_OVERLOADING_AUDIT_V2";
let ratings = JSON.parse(localStorage.getItem(STORE_KEY) || "{{}}");
let selectedFrameMap = {{}};
let currentTab = "all";

function saveStore() {{ localStorage.setItem(STORE_KEY, JSON.stringify(ratings)); }}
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
    if (currentTab === "front_view" && !(v.view_mode === "front_seat_lateral" || v.view_mode === "front_cockpit")) return false;
    if (currentTab === "rear_cabin" && v.view_mode !== "rear_cabin") return false;
    if (q && !(v.vehicle_id.toLowerCase().includes(q) || v.video_name.toLowerCase().includes(q))) return false;

    const r = ratings[v.vehicle_id] || {{}};
    if (rev === "unreviewed" && r.rating) return false;
    if (rev !== "all" && rev !== "unreviewed" && r.rating !== rev) return false;
    return true;
  }});

  document.getElementById("grid").innerHTML = filtered.map(v => {{
    const activeIdx = selectedFrameMap[v.vehicle_id] !== undefined ? selectedFrameMap[v.vehicle_id] : v.hero_idx;
    const fr = v.frames[activeIdx] || v.frames[0];
    const r = ratings[v.vehicle_id] || {{}};
    const curRate = r.rating || "";
    const curRem = r.remark || "";

    let badgeCls = "badge badge-green";
    let badgeTxt = `LEGAL (Max ${{v.max_occ}}/${{Math.max(1, v.viol_limit - 1)}})`;
    if (v.group_status === "confirmed") {{
      badgeCls = "badge badge-red";
      badgeTxt = `CHALLAN (${{v.viol_frames}}/${{v.total_frames}} frames)`;
    }} else if (v.group_status === "fluke") {{
      badgeCls = "badge badge-amber";
      badgeTxt = `FLUKE (${{v.viol_frames}}/${{v.total_frames}} frames)`;
    }}

    const cardCls = v.group_status === "confirmed" ? "card confirmed"
                  : v.group_status === "fluke" ? "card fluke" : "card";

    const thumbsHtml = v.frames.map(f => {{
      const act = f.f_idx === activeIdx ? "active" : "";
      const viol = f.frame_violation ? "viol" : "";
      return `
        <div class="thumb ${{act}} ${{viol}}" title="${{f.filename}} (${{f.occupant_count}} occupants)"
             onclick="selectFrame('${{v.vehicle_id}}', ${{f.f_idx}})">
          <img src="${{f.annotated_url}}" loading="lazy" alt="${{f.filename}}" />
          <span class="thumb-tag">${{f.occupant_count}}p</span>
        </div>
      `;
    }}).join("");

    const opts = ["Accurate", "Pedestrian-Bleed", "Over-count", "Under-count", "Ambiguous"];
    const btns = opts.map(o => {{
      const sel = curRate === o ? `sel-${{o}}` : "";
      return `<button class="rate-btn ${{sel}}" onclick="setRate('${{v.vehicle_id}}', '${{o}}')">${{o.replace("-", " ")}}</button>`;
    }}).join("");

    const pills = fr.pills.map(p => `<span class="pill">${{p}}</span>`).join("") || `<span class="pill">0 occupants in ROI</span>`;
    const bleedPill = v.bleed_filtered > 0 ? `<span class="pill" style="color:#67e8f9">Filtered bleed: ${{v.bleed_filtered}}</span>` : "";

    return `
      <div class="${{cardCls}}">
        <div class="hero-box" onclick="zoomImg('${{fr.annotated_url}}')">
          <img src="${{fr.annotated_url}}" loading="lazy" alt="${{fr.filename}}" />
          <span class="${{badgeCls}}">${{badgeTxt}}</span>
        </div>
        <div class="filmstrip">${{thumbsHtml}}</div>
        <div class="body">
          <div class="meta">
            <strong>${{v.vehicle_id}}</strong>
            <span>Mode: ${{v.view_mode}}</span>
          </div>
          <div class="meta"><span>Crop ${{activeIdx + 1}}/${{v.total_frames}}: ${{fr.filename}}</span></div>
          <div class="pills">${{pills}} ${{bleedPill}}</div>
          <div class="review">
            <div class="rate-row">${{btns}}</div>
            <input type="text" class="remark" placeholder="Add rickshaw audit remark..."
                   value="${{curRem.replace(/"/g, '&quot;')}}"
                   onchange="setRemark('${{v.vehicle_id}}', this.value)" />
          </div>
        </div>
      </div>
    `;
  }}).join("");
}}

function exportCSV() {{
  const headers = ["vehicle_id", "video_name", "view_mode", "group_status", "max_occ", "viol_frames", "total_frames", "audit_rating", "audit_remark"];
  const lines = VEHICLES.map(v => {{
    const r = ratings[v.vehicle_id] || {{}};
    return [
      v.vehicle_id, `"${{v.video_name}}"`, v.view_mode, v.group_status, v.max_occ, v.viol_frames, v.total_frames,
      `"${{r.rating || "Unreviewed"}}"`, `"${{(r.remark || "").replace(/"/g, '""')}}"`
    ].join(",");
  }});
  const blob = new Blob([[headers.join(","), ...lines].join("\\n")], {{ type: "text/csv" }});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "rickshaw_overloading_audit.csv";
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
  a.download = "rickshaw_overloading_audit.json";
  a.click();
}}

render();
</script>
</body>
</html>
"""

    with open(HTML_PATH, "w", encoding="utf-8") as f:
        f.write(html_content)

    print(f"Generated rickshaw overloading visualizer: {HTML_PATH}")
    if AUTO_OPEN_BROWSER:
        webbrowser.open("file://" + os.path.abspath(HTML_PATH))


if __name__ == "__main__":
    main()