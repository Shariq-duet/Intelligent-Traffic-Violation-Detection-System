import os
import sys
import csv
import json
import webbrowser

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# -------------------------
# PATHS & SETTINGS
# -------------------------
WINDSHIELD_DIR = os.path.normpath(os.path.join(SCRIPT_DIR, "../output/windshield_crops"))
METADATA_CSV_PATH = os.path.join(WINDSHIELD_DIR, "windshield_metadata.csv")
VIS_OUT_DIR = os.path.normpath(os.path.join(SCRIPT_DIR, "../output/windshield_visualizations"))
HTML_REPORT_PATH = os.path.join(VIS_OUT_DIR, "windshield_report.html")

AUTO_OPEN_IN_BROWSER = True  # Opens windshield_report.html automatically once generated


def to_web_relpath(target_path, base_dir):
    if not target_path:
        return ""
    return os.path.relpath(target_path, base_dir).replace("\\", "/")


def main():
    if not os.path.exists(METADATA_CSV_PATH):
        print(f"Error: Metadata CSV not found at {METADATA_CSV_PATH}. Run windshield_cropper.py first.")
        sys.exit(1)

    os.makedirs(VIS_OUT_DIR, exist_ok=True)

    with open(METADATA_CSV_PATH, "r", encoding="utf-8") as f:
        raw_rows = list(csv.DictReader(f))

    if not raw_rows:
        print("No records found in windshield_metadata.csv.")
        sys.exit(0)

    records = []
    for idx, r in enumerate(raw_rows):
        status = r.get("status", "detected")
        img_w = max(1, int(r.get("img_width", 1)))
        img_h = max(1, int(r.get("img_height", 1)))
        ws_x1, ws_y1, ws_x2, ws_y2 = map(int, [r["ws_x1"], r["ws_y1"], r["ws_x2"], r["ws_y2"]])
        pad_x1, pad_y1, pad_x2, pad_y2 = map(int, [r["pad_x1"], r["pad_y1"], r["pad_x2"], r["pad_y2"]])

        records.append({
            "idx": idx + 1,
            "status": status,
            "category": r["category"],
            "vehicle_id": r["vehicle_id"],
            "source_filename": r["source_filename"],
            "src_rel": to_web_relpath(r["source_path"], VIS_OUT_DIR),
            "ws_rel": to_web_relpath(r["windshield_path"], VIS_OUT_DIR) if status == "detected" else "",
            "conf": round(float(r["confidence"]), 4),
            "img_w": img_w,
            "img_h": img_h,
            "ws_w": int(r["ws_width"]),
            "ws_h": int(r["ws_height"]),
            "total_boxes": int(r.get("total_boxes_in_crop", 0)),
            # Precompute percentage coordinates for responsive CSS bounding boxes
            "ws_pct": [
                round(ws_x1 / img_w * 100, 3),
                round(ws_y1 / img_h * 100, 3),
                round((ws_x2 - ws_x1) / img_w * 100, 3),
                round((ws_y2 - ws_y1) / img_h * 100, 3),
            ],
            "pad_pct": [
                round(pad_x1 / img_w * 100, 3),
                round(pad_y1 / img_h * 100, 3),
                round((pad_x2 - pad_x1) / img_w * 100, 3),
                round((pad_y2 - pad_y1) / img_h * 100, 3),
            ],
        })

    # Summary stats
    total_cnt = len(records)
    det_records = [r for r in records if r["status"] == "detected"]
    miss_records = [r for r in records if r["status"] != "detected"]
    low_conf_cnt = sum(1 for r in det_records if r["conf"] < 0.65)
    multi_box_cnt = sum(1 for r in det_records if r["total_boxes"] > 1)
    mean_conf = round(sum(r["conf"] for r in det_records) / len(det_records), 3) if det_records else 0.0
    det_rate = round(len(det_records) / total_cnt * 100, 1) if total_cnt else 0.0

    cars_total = sum(1 for r in records if r["category"] == "Cars")
    cars_det = sum(1 for r in det_records if r["category"] == "Cars")
    rick_total = sum(1 for r in records if r["category"] == "Rickshaws")
    rick_det = sum(1 for r in det_records if r["category"] == "Rickshaws")

    safe_json = json.dumps(records).replace("</", "<\\/")

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Windshield Model Diagnostic Visualizer</title>
<style>
  :root {{
    --bg: #0f172a;
    --panel: #1e293b;
    --panel-alt: #162032;
    --border: #334155;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --green: #22c55e;
    --red: #ef4444;
    --amber: #f59e0b;
    --cyan: #38bdf8;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
  }}
  header {{
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    padding: 18px 24px;
    position: sticky;
    top: 0;
    z-index: 50;
  }}
  .header-top {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    margin-bottom: 14px;
  }}
  h1 {{
    margin: 0;
    font-size: 1.25rem;
    font-weight: 700;
  }}
  .sub {{
    color: var(--muted);
    font-size: 0.85rem;
    margin-top: 3px;
  }}
  .stats-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(155px, 1fr));
    gap: 10px;
    margin-bottom: 14px;
  }}
  .stat-card {{
    background: var(--panel-alt);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
  }}
  .stat-label {{
    font-size: 0.74rem;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }}
  .stat-value {{
    font-size: 1.25rem;
    font-weight: 700;
    margin-top: 3px;
  }}
  .controls {{
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    align-items: center;
  }}
  .btn-group {{
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
  }}
  button, select, input {{
    background: var(--panel-alt);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 7px 11px;
    font-size: 0.84rem;
    cursor: pointer;
  }}
  button:hover, select:hover {{
    border-color: var(--cyan);
  }}
  button.active {{
    background: var(--cyan);
    color: #0f172a;
    font-weight: 600;
    border-color: var(--cyan);
  }}
  input[type="text"] {{
    cursor: text;
    min-width: 210px;
  }}
  main {{
    padding: 20px 24px 60px;
    max-width: 1500px;
    margin: 0 auto;
  }}
  .result-count {{
    color: var(--muted);
    font-size: 0.88rem;
    margin-bottom: 14px;
  }}
  .pair-card {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    margin-bottom: 18px;
    overflow: hidden;
  }}
  .pair-card.missed {{
    border-left: 4px solid var(--red);
  }}
  .pair-card.low-conf {{
    border-left: 4px solid var(--amber);
  }}
  .pair-header {{
    background: var(--panel-alt);
    padding: 10px 16px;
    border-bottom: 1px solid var(--border);
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    font-size: 0.86rem;
  }}
  .badge {{
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
  }}
  .badge-ok {{ background: rgba(34,197,94,0.18); color: var(--green); }}
  .badge-miss {{ background: rgba(239,68,68,0.2); color: var(--red); }}
  .badge-warn {{ background: rgba(245,158,11,0.2); color: var(--amber); }}
  .badge-cat {{ background: rgba(56,189,248,0.16); color: var(--cyan); }}
  .pair-body {{
    display: grid;
    grid-template-columns: 1.25fr 1fr;
    gap: 16px;
    padding: 16px;
    align-items: start;
  }}
  @media (max-width: 860px) {{
    .pair-body {{ grid-template-columns: 1fr; }}
  }}
  .panel-box {{
    background: #0b1120;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px;
  }}
  .panel-title {{
    font-size: 0.78rem;
    color: var(--muted);
    margin-bottom: 8px;
    display: flex;
    justify-content: space-between;
  }}
  .img-wrap {{
    position: relative;
    display: inline-block;
    width: 100%;
    text-align: center;
  }}
  .img-wrap img {{
    max-width: 100%;
    max-height: 440px;
    width: auto;
    height: auto;
    display: block;
    margin: 0 auto;
    border-radius: 4px;
    cursor: zoom-in;
  }}
  .bbox-stage {{
    position: relative;
    display: inline-block;
    max-width: 100%;
  }}
  .box-ws {{
    position: absolute;
    border: 2.5px solid #22c55e;
    box-shadow: 0 0 0 1px rgba(0,0,0,0.6);
    pointer-events: none;
  }}
  .box-pad {{
    position: absolute;
    border: 1.5px dashed #38bdf8;
    pointer-events: none;
  }}
  .hide-boxes .box-ws, .hide-boxes .box-pad {{
    display: none;
  }}
  .miss-placeholder {{
    height: 220px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    color: var(--red);
    text-align: center;
    padding: 20px;
    border: 1px dashed rgba(239,68,68,0.45);
    border-radius: 6px;
    font-size: 0.9rem;
  }}
  .load-more-wrap {{
    text-align: center;
    margin-top: 24px;
  }}
  #lightbox {{
    display: none;
    position: fixed;
    inset: 0;
    background: rgba(0,0,0,0.88);
    z-index: 100;
    align-items: center;
    justify-content: center;
    padding: 24px;
    cursor: zoom-out;
  }}
  #lightbox img {{
    max-width: 95vw;
    max-height: 92vh;
    border-radius: 6px;
    border: 1px solid var(--border);
  }}
</style>
</head>
<body>

<header>
  <div class="header-top">
    <div>
      <h1>Windshield Extraction Diagnostic Report (<code>yolov8s_windshield_best.pt</code>)</h1>
      <div class="sub">Static browser audit — no Python runtime required. Green = raw YOLO detection | Dashed Blue = 5% padded crop.</div>
    </div>
    <button id="toggleBoxesBtn" onclick="toggleBoxes()">Hide Bounding Boxes</button>
  </div>

  <div class="stats-grid">
    <div class="stat-card">
      <div class="stat-label">Total Front Images</div>
      <div class="stat-value">{total_cnt}</div>
    </div>
    <div class="stat-card">
      <div class="stat-label">Windshields Extracted</div>
      <div class="stat-value" style="color:var(--green)">{len(det_records)} ({det_rate}%)</div>
    </div>
    <div class="stat-card">
      <div class="stat-label">Missed (Failures)</div>
      <div class="stat-value" style="color:var(--red)">{len(miss_records)}</div>
    </div>
    <div class="stat-card">
      <div class="stat-label">Low Conf (&lt; 0.65)</div>
      <div class="stat-value" style="color:var(--amber)">{low_conf_cnt}</div>
    </div>
    <div class="stat-card">
      <div class="stat-label">Mean Confidence</div>
      <div class="stat-value">{mean_conf:.3f}</div>
    </div>
    <div class="stat-card">
      <div class="stat-label">Cars vs. Rickshaws</div>
      <div class="stat-value" style="font-size:1.0rem">{cars_det}/{cars_total} Cars &bull; {rick_det}/{rick_total} Rick</div>
    </div>
  </div>

  <div class="controls">
    <div class="btn-group" id="statusFilters">
      <button class="active" data-filter="all" onclick="setFilter('all', this)">All ({total_cnt})</button>
      <button data-filter="detected" onclick="setFilter('detected', this)">Detected ({len(det_records)})</button>
      <button data-filter="missed" onclick="setFilter('missed', this)">Missed Edge Cases ({len(miss_records)})</button>
      <button data-filter="lowconf" onclick="setFilter('lowconf', this)">Low Conf &lt; 0.65 ({low_conf_cnt})</button>
      <button data-filter="multibox" onclick="setFilter('multibox', this)">Multi-Box ({multi_box_cnt})</button>
    </div>

    <select id="categorySelect" onchange="resetAndRender()">
      <option value="all">All Categories</option>
      <option value="Cars">Cars Only</option>
      <option value="Rickshaws">Rickshaws Only</option>
    </select>

    <select id="sortSelect" onchange="resetAndRender()">
      <option value="default">Sort: Folder / Frame Order</option>
      <option value="conf_asc">Sort: Lowest Confidence First (Edge Cases)</option>
      <option value="conf_desc">Sort: Highest Confidence First</option>
    </select>

    <input type="text" id="searchInput" placeholder="Search vehicle_id or filename..." oninput="resetAndRender()" />
  </div>
</header>

<main>
  <div class="result-count" id="resultCount"></div>
  <div id="cardsContainer"></div>
  <div class="load-more-wrap">
    <button id="loadMoreBtn" onclick="loadMore()" style="display:none; padding:10px 22px; font-weight:600;">Load More Images</button>
  </div>
</main>

<div id="lightbox" onclick="this.style.display='none'">
  <img id="lightboxImg" src="" alt="Zoomed preview" />
</div>

<script>
const RECORDS = {safe_json};
let activeFilter = "all";
let visibleLimit = 60;
let boxesHidden = false;

function toggleBoxes() {{
  boxesHidden = !boxesHidden;
  document.body.classList.toggle("hide-boxes", boxesHidden);
  document.getElementById("toggleBoxesBtn").textContent = boxesHidden ? "Show Bounding Boxes" : "Hide Bounding Boxes";
}}

function setFilter(filterName, btn) {{
  activeFilter = filterName;
  document.querySelectorAll("#statusFilters button").forEach(b => b.classList.remove("active"));
  btn.classList.add("active");
  resetAndRender();
}}

function openLightbox(src) {{
  if (!src) return;
  document.getElementById("lightboxImg").src = src;
  document.getElementById("lightbox").style.display = "flex";
}}

function getFilteredRecords() {{
  const cat = document.getElementById("categorySelect").value;
  const sortMode = document.getElementById("sortSelect").value;
  const q = document.getElementById("searchInput").value.trim().toLowerCase();

  let list = RECORDS.filter(r => {{
    if (cat !== "all" && r.category !== cat) return false;
    if (activeFilter === "detected" && r.status !== "detected") return false;
    if (activeFilter === "missed" && r.status !== "missed") return false;
    if (activeFilter === "lowconf" && !(r.status === "detected" && r.conf < 0.65)) return false;
    if (activeFilter === "multibox" && !(r.status === "detected" && r.total_boxes > 1)) return false;
    if (q && !(r.vehicle_id.toLowerCase().includes(q) || r.source_filename.toLowerCase().includes(q))) return false;
    return true;
  }});

  if (sortMode === "conf_asc") {{
    list = [...list].sort((a, b) => a.conf - b.conf);
  }} else if (sortMode === "conf_desc") {{
    list = [...list].sort((a, b) => b.conf - a.conf);
  }}
  return list;
}}

function resetAndRender() {{
  visibleLimit = 60;
  renderCards();
}}

function loadMore() {{
  visibleLimit += 60;
  renderCards();
}}

function renderCards() {{
  const filtered = getFilteredRecords();
  const slice = filtered.slice(0, visibleLimit);
  document.getElementById("resultCount").textContent =
    `Showing ${{slice.length}} of ${{filtered.length}} matching images`;

  const html = slice.map(r => {{
    const isMiss = r.status !== "detected";
    const isLow = !isMiss && r.conf < 0.65;
    const cardCls = isMiss ? "pair-card missed" : (isLow ? "pair-card low-conf" : "pair-card");
    const badgeHtml = isMiss
      ? `<span class="badge badge-miss">MISSED (0 detections)</span>`
      : (isLow
          ? `<span class="badge badge-warn">LOW CONF: ${{r.conf.toFixed(2)}}</span>`
          : `<span class="badge badge-ok">DETECTED: ${{r.conf.toFixed(2)}}</span>`);

    const multiBadge = r.total_boxes > 1
      ? `<span class="badge badge-warn">${{r.total_boxes}} boxes found</span>`
      : "";

    const overlays = isMiss ? "" : `
      <div class="box-pad" style="left:${{r.pad_pct[0]}}%; top:${{r.pad_pct[1]}}%; width:${{r.pad_pct[2]}}%; height:${{r.pad_pct[3]}}%;"></div>
      <div class="box-ws" style="left:${{r.ws_pct[0]}}%; top:${{r.ws_pct[1]}}%; width:${{r.ws_pct[2]}}%; height:${{r.ws_pct[3]}}%;"></div>
    `;

    const rightContent = isMiss
      ? `<div class="miss-placeholder">
           <strong>No Windshield Detected</strong>
           <div style="margin-top:6px; color:#94a3b8;">Confidence fell below threshold or vehicle orientation obscured the windscreen.</div>
         </div>`
      : `<div class="img-wrap">
           <img src="${{r.ws_rel}}" loading="lazy" onclick="openLightbox(this.src)" alt="Extracted windshield" />
         </div>`;

    return `
      <div class="${{cardCls}}">
        <div class="pair-header">
          <div>
            <strong>#${{r.idx}}</strong> &nbsp;
            <span class="badge badge-cat">${{r.category}}</span> &nbsp;
            <code>${{r.vehicle_id}}</code> / <span>${{r.source_filename}}</span>
          </div>
          <div>${{multiBadge}} ${{badgeHtml}}</div>
        </div>
        <div class="pair-body">
          <div class="panel-box">
            <div class="panel-title">
              <span>1. Original Front Vehicle Image</span>
              <span>${{r.img_w}} &times; ${{r.img_h}} px</span>
            </div>
            <div class="img-wrap">
              <div class="bbox-stage">
                <img src="${{r.src_rel}}" loading="lazy" onclick="openLightbox(this.src)" alt="Original vehicle" />
                ${{overlays}}
              </div>
            </div>
          </div>
          <div class="panel-box">
            <div class="panel-title">
              <span>2. Extracted Windshield Crop</span>
              <span>${{isMiss ? "N/A" : r.ws_w + " &times; " + r.ws_h + " px"}}</span>
            </div>
            ${{rightContent}}
          </div>
        </div>
      </div>
    `;
  }}).join("");

  document.getElementById("cardsContainer").innerHTML = html;
  document.getElementById("loadMoreBtn").style.display =
    visibleLimit < filtered.length ? "inline-block" : "none";
}}

renderCards();
</script>
</body>
</html>
"""

    with open(HTML_REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(html_content)

    print(f"Generated standalone HTML browser report: {HTML_REPORT_PATH}")
    if AUTO_OPEN_IN_BROWSER:
        webbrowser.open("file://" + os.path.abspath(HTML_REPORT_PATH))


if __name__ == "__main__":
    main()