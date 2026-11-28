import os
import re
import csv
import json
import shutil
import random
import threading
from datetime import datetime
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs, quote, unquote

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = SCRIPT_DIR if os.path.isdir(os.path.join(SCRIPT_DIR, "output")) else os.path.normpath(os.path.join(SCRIPT_DIR, ".."))
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")
CROPPED_DIR = os.path.join(OUTPUT_DIR, "cropped_photos")
MASTER_CSV = os.path.join(OUTPUT_DIR, "master_violation_log.csv")
GT_CSV = os.path.join(OUTPUT_DIR, "plate_ground_truth.csv")
EXPORT_DIR = os.path.join(OUTPUT_DIR, "paddleocr_dataset")

HOST = "127.0.0.1"
PORT = 8765

STATE_LOCK = threading.Lock()
TRACKS = []               # Ordered list of track dicts indexed once at startup
TRACK_INDEX = {}          # vehicle_id -> index in TRACKS
LABELS = {}               # vehicle_id -> dict record
GT_FIELDNAMES = ["vehicle_id", "category", "plate_text", "status", "two_line", "selected_images", "timestamp"]


def norm_key(val: str) -> str:
    s = str(val).strip().replace("\\", "/")
    if "/" in s:
        parts = [p for p in s.split("/") if p]
        id_parts = [p for p in parts if p.lower().startswith("id_")]
        s = id_parts[-1] if id_parts else parts[-1]
    return s.lower().strip()


def resolve_local_crop_path(raw_path: str) -> str:
    if not raw_path:
        return ""
    p = str(raw_path).strip()
    if not p or p.lower() in ("nan", "none"):
        return ""
    if os.path.isfile(p):
        return os.path.abspath(p)
    cand1 = os.path.normpath(os.path.join(PROJECT_ROOT, p))
    if os.path.isfile(cand1):
        return os.path.abspath(cand1)
    cand2 = os.path.normpath(os.path.join(OUTPUT_DIR, p))
    if os.path.isfile(cand2):
        return os.path.abspath(cand2)
    return ""


def load_master_predictions() -> dict:
    preds = {}
    if not os.path.exists(MASTER_CSV):
        return preds
    with open(MASTER_CSV, "r", newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cat = str(row.get("Category", "")).strip()
            vid = str(row.get("Vehicle_ID", "")).strip()
            plate = str(row.get("Plate_Number", "")).strip()
            conf_raw = str(row.get("Plate_Confidence", "0")).strip()
            img_raw = str(row.get("Plate_Image_Path", "")).strip()
            try:
                conf = float(conf_raw)
            except ValueError:
                conf = 0.0
            if plate.lower() in ("unknown", "none", "nan"):
                plate = ""
            resolved_img = resolve_local_crop_path(img_raw)
            key = (cat.lower(), norm_key(vid))
            if key not in preds or conf > preds[key]["conf"] or (resolved_img and not preds[key]["plate_img"]):
                preds[key] = {"plate": plate, "conf": conf, "plate_img": resolved_img}
    return preds


def load_existing_ground_truth() -> None:
    global GT_FIELDNAMES
    if not os.path.exists(GT_CSV):
        return
    with open(GT_CSV, "r", newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames:
            GT_FIELDNAMES = list(reader.fieldnames)
            if "two_line" not in [c.lower() for c in GT_FIELDNAMES]:
                GT_FIELDNAMES.append("two_line")
        id_col = next((c for c in GT_FIELDNAMES if c.lower() in ("vehicle_id", "track_id", "id")), GT_FIELDNAMES[0])
        cat_col = next((c for c in GT_FIELDNAMES if c.lower() in ("category", "vehicle_type")), None)
        plate_col = next((c for c in GT_FIELDNAMES if c.lower() in ("plate_text", "plate_number", "plate", "label", "ground_truth")), None)
        status_col = next((c for c in GT_FIELDNAMES if c.lower() in ("status", "readability")), None)
        imgs_col = next((c for c in GT_FIELDNAMES if c.lower() in ("selected_images", "images", "crops")), None)
        tl_col = next((c for c in GT_FIELDNAMES if c.lower() == "two_line"), None)

        for row in reader:
            vid = str(row.get(id_col, "")).strip()
            if not vid:
                continue
            plate_val = str(row.get(plate_col, "")).strip() if plate_col else ""
            status_val = str(row.get(status_col, "")).strip().lower() if status_col else ""
            if not status_val:
                status_val = "unreadable" if plate_val.upper() in ("", "UNREADABLE", "NONE", "UNKNOWN") else "readable"
            tl_val = str(row.get(tl_col, "")).strip().lower() in ("1", "true", "yes") if tl_col else False
            LABELS[vid] = {
                "vehicle_id": vid,
                "category": str(row.get(cat_col, "")).strip() if cat_col else "",
                "plate_text": "" if status_val == "unreadable" else plate_val,
                "status": status_val,
                "two_line": tl_val,
                "selected_images": str(row.get(imgs_col, "")).strip() if imgs_col else "",
                "raw_row": dict(row),
            }


def flush_ground_truth_csv() -> None:
    os.makedirs(os.path.dirname(GT_CSV), exist_ok=True)
    id_col = next((c for c in GT_FIELDNAMES if c.lower() in ("vehicle_id", "track_id", "id")), GT_FIELDNAMES[0])
    cat_col = next((c for c in GT_FIELDNAMES if c.lower() in ("category", "vehicle_type")), None)
    plate_col = next((c for c in GT_FIELDNAMES if c.lower() in ("plate_text", "plate_number", "plate", "label", "ground_truth")), None)
    status_col = next((c for c in GT_FIELDNAMES if c.lower() in ("status", "readability")), None)
    imgs_col = next((c for c in GT_FIELDNAMES if c.lower() in ("selected_images", "images", "crops")), None)
    tl_col = next((c for c in GT_FIELDNAMES if c.lower() == "two_line"), None)
    ts_col = next((c for c in GT_FIELDNAMES if c.lower() in ("timestamp", "updated_at")), None)

    tmp_path = GT_CSV + ".tmp"
    with open(tmp_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=GT_FIELDNAMES)
        writer.writeheader()
        for vid, rec in LABELS.items():
            row = dict(rec.get("raw_row") or {})
            row[id_col] = vid
            if cat_col:
                row[cat_col] = rec.get("category", "")
            if plate_col:
                row[plate_col] = "UNREADABLE" if rec["status"] == "unreadable" else rec["plate_text"]
            if status_col:
                row[status_col] = rec["status"]
            if imgs_col:
                row[imgs_col] = rec.get("selected_images", "")
            if tl_col:
                row[tl_col] = "yes" if rec.get("two_line") else "no"
            if ts_col:
                row[ts_col] = datetime.now().isoformat(timespec="seconds")
            for k in GT_FIELDNAMES:
                row.setdefault(k, "")
            writer.writerow({k: row[k] for k in GT_FIELDNAMES})
    os.replace(tmp_path, GT_CSV)


def index_tracks_once() -> None:
    global TRACKS, TRACK_INDEX
    preds = load_master_predictions()
    load_existing_ground_truth()

    if not os.path.isdir(CROPPED_DIR):
        return

    abs_cropped = os.path.abspath(CROPPED_DIR)
    categories = sorted(os.listdir(CROPPED_DIR))
    temp_tracks = []

    for cat in categories:
        cat_path = os.path.join(CROPPED_DIR, cat)
        if not os.path.isdir(cat_path):
            continue
        for folder in sorted(os.listdir(cat_path)):
            folder_path = os.path.join(cat_path, folder)
            if not os.path.isdir(folder_path):
                continue

            files = sorted(os.listdir(folder_path))
            vehicle_img = ""
            plate_cands = []
            seen_names = set()

            for fn in files:
                low = fn.lower()
                if not low.endswith((".jpg", ".jpeg", ".png")):
                    continue
                rel_url = f"/img/{quote(cat)}/{quote(folder)}/{quote(fn)}"
                if "plate" in low:
                    plate_cands.append({"name": fn, "url": rel_url})
                    seen_names.add(fn)
                elif fn == "BEST.jpg" or not vehicle_img:
                    vehicle_img = rel_url

            pred_info = preds.get((cat.lower(), norm_key(folder)), {"plate": "", "conf": 0.0, "plate_img": ""})

            # Recover any Plate_Image_Path logged in master_violation_log.csv whose name lacked 'plate'
            p_img_abs = pred_info.get("plate_img", "")
            if p_img_abs and p_img_abs.startswith(abs_cropped):
                rel_from_crop = os.path.relpath(p_img_abs, abs_cropped).replace("\\", "/")
                parts = rel_from_crop.split("/")
                if len(parts) == 3 and parts[2] not in seen_names and parts[2] != "BEST.jpg":
                    plate_cands.append({
                        "name": parts[2],
                        "url": f"/img/{quote(parts[0])}/{quote(parts[1])}/{quote(parts[2])}"
                    })
                    seen_names.add(parts[2])

            def cand_priority(item):
                nm = item["name"]
                if nm == "MANUAL_PLATE_CROP.jpg":
                    return (0, nm)
                if nm == "BEST_PLATE_CROP.jpg":
                    return (1, nm)
                return (2, nm)

            plate_cands.sort(key=cand_priority)
            if not plate_cands and not vehicle_img:
                continue

            temp_tracks.append({
                "vehicle_id": folder,
                "category": cat,
                "vehicle_img": vehicle_img,
                "plate_cands": plate_cands,
                "draft_plate": pred_info["plate"],
                "draft_conf": pred_info["conf"],
            })

    temp_tracks.sort(key=lambda t: (
        0 if t["category"] == "Cars" else (1 if "Rickshaw" in t["category"] else 2),
        0 if t["draft_plate"] else 1,
        t["vehicle_id"]
    ))

    TRACKS = temp_tracks
    TRACK_INDEX = {t["vehicle_id"]: i for i, t in enumerate(TRACKS)}


def build_state_payload(target_idx: int = None, direction: str = "next_unlabeled") -> dict:
    total = len(TRACKS)
    labeled_count = sum(1 for t in TRACKS if t["vehicle_id"] in LABELS)
    readable_count = sum(1 for t in TRACKS if LABELS.get(t["vehicle_id"], {}).get("status") == "readable")
    unreadable_count = labeled_count - readable_count

    if total == 0:
        return {"total": 0, "labeled": 0, "readable": 0, "unreadable": 0, "current": None, "prefetch": []}

    idx = 0
    if direction == "exact" and target_idx is not None:
        idx = max(0, min(total - 1, target_idx))
    elif direction == "prev" and target_idx is not None:
        idx = max(0, target_idx - 1)
    else:
        start = 0 if target_idx is None else (target_idx + 1)
        found = None
        for offset in range(total):
            cand = (start + offset) % total
            if TRACKS[cand]["vehicle_id"] not in LABELS:
                found = cand
                break
        idx = found if found is not None else min(total - 1, start % total)

    cur = dict(TRACKS[idx])
    cur["index"] = idx
    existing = LABELS.get(cur["vehicle_id"])
    cur["saved_label"] = existing if existing else None

    prefetch_urls = []
    for step in range(1, 4):
        p_idx = (idx + step) % total
        pt = TRACKS[p_idx]
        if pt["vehicle_img"]:
            prefetch_urls.append(pt["vehicle_img"])
        for pc in pt["plate_cands"][:4]:
            prefetch_urls.append(pc["url"])

    return {
        "total": total,
        "labeled": labeled_count,
        "readable": readable_count,
        "unreadable": unreadable_count,
        "current": cur,
        "prefetch": prefetch_urls,
    }


def save_manual_crop_from_best(track: dict, x1_norm: float, y1_norm: float, x2_norm: float, y2_norm: float) -> bool:
    folder_path = os.path.join(CROPPED_DIR, track["category"], track["vehicle_id"])
    best_path = os.path.join(folder_path, "BEST.jpg")
    if not os.path.isfile(best_path):
        for fn in sorted(os.listdir(folder_path)):
            if fn.lower().endswith((".jpg", ".jpeg", ".png")) and "plate" not in fn.lower():
                best_path = os.path.join(folder_path, fn)
                break
    if not os.path.isfile(best_path):
        return False

    out_name = "MANUAL_PLATE_CROP.jpg"
    out_path = os.path.join(folder_path, out_name)

    try:
        import cv2
        img = cv2.imread(best_path)
        if img is None:
            return False
        h, w = img.shape[:2]
        px1 = max(0, min(w - 2, int(round(min(x1_norm, x2_norm) * w))))
        py1 = max(0, min(h - 2, int(round(min(y1_norm, y2_norm) * h))))
        px2 = max(px1 + 4, min(w, int(round(max(x1_norm, x2_norm) * w))))
        py2 = max(py1 + 4, min(h, int(round(max(y1_norm, y2_norm) * h))))
        crop = img[py1:py2, px1:px2]
        if crop.size == 0:
            return False
        cv2.imwrite(out_path, crop)
    except Exception:
        try:
            from PIL import Image
            with Image.open(best_path) as im:
                w, h = im.size
                px1 = max(0, min(w - 2, int(round(min(x1_norm, x2_norm) * w))))
                py1 = max(0, min(h - 2, int(round(min(y1_norm, y2_norm) * h))))
                px2 = max(px1 + 4, min(w, int(round(max(x1_norm, x2_norm) * w))))
                py2 = max(py1 + 4, min(h, int(round(max(y1_norm, y2_norm) * h))))
                im.crop((px1, py1, px2, py2)).save(out_path, quality=95)
        except Exception:
            return False

    rel_url = f"/img/{quote(track['category'])}/{quote(track['vehicle_id'])}/{quote(out_name)}?t={int(datetime.now().timestamp())}"
    existing = [c for c in track["plate_cands"] if c["name"] != out_name]
    track["plate_cands"] = [{"name": out_name, "url": rel_url}] + existing
    return True


def export_paddleocr_dataset() -> dict:
    if os.path.exists(EXPORT_DIR):
        shutil.rmtree(EXPORT_DIR)
    train_img_dir = os.path.join(EXPORT_DIR, "train_images")
    val_img_dir = os.path.join(EXPORT_DIR, "val_images")
    os.makedirs(train_img_dir, exist_ok=True)
    os.makedirs(val_img_dir, exist_ok=True)

    readable_tracks = []
    for t in TRACKS:
        rec = LABELS.get(t["vehicle_id"])
        if not rec or rec.get("status") != "readable":
            continue
        plate_clean = re.sub(r"[^A-Z0-9]", "", rec.get("plate_text", "").upper())
        if len(plate_clean) < 3:
            continue
        sel = [s.strip() for s in rec.get("selected_images", "").split(";") if s.strip()]
        if not sel:
            sel = [c["name"] for c in t["plate_cands"]]
        # Fallback: if a track had no plate crop file on disk, include BEST.jpg so the label is never lost
        if not sel and t.get("vehicle_img"):
            best_fn = unquote(t["vehicle_img"].split("/")[-1].split("?")[0])
            if best_fn:
                sel = [best_fn]
        if sel:
            readable_tracks.append((t, plate_clean, sel, bool(rec.get("two_line"))))

    rng = random.Random(42)
    rng.shuffle(readable_tracks)
    split_idx = max(1, int(len(readable_tracks) * 0.85)) if len(readable_tracks) > 1 else len(readable_tracks)
    train_tracks = readable_tracks[:split_idx]
    val_tracks = readable_tracks[split_idx:]

    def write_split(split_items, img_out_dir, rel_prefix, txt_path):
        lines = []
        count = 0
        for t, plate_clean, sel_names, is_two_line in split_items:
            src_folder = os.path.join(CROPPED_DIR, t["category"], t["vehicle_id"])
            for fn in sel_names:
                src_p = os.path.join(src_folder, fn)
                if not os.path.exists(src_p):
                    continue
                out_name = f"{t['vehicle_id']}__{fn}"
                dst_p = os.path.join(img_out_dir, out_name)

                # If flagged as a 2-line stacked commercial plate, split at mid-height & stitch horizontally
                stitched = False
                if is_two_line and "plate" in fn.lower():
                    try:
                        import cv2
                        import numpy as np
                        im = cv2.imread(src_p)
                        if im is not None and im.shape[0] >= 16 and im.shape[1] >= 16:
                            hh, ww = im.shape[:2]
                            top_h = im[:int(hh * 0.54), :]
                            bot_h = im[int(hh * 0.46):, :]
                            target_h = max(top_h.shape[0], bot_h.shape[0])
                            top_r = cv2.resize(top_h, (int(ww * target_h / top_h.shape[0]), target_h))
                            bot_r = cv2.resize(bot_h, (int(ww * target_h / bot_h.shape[0]), target_h))
                            cv2.imwrite(dst_p, np.hstack([top_r, bot_r]))
                            stitched = True
                    except Exception:
                        stitched = False

                if not stitched:
                    shutil.copy2(src_p, dst_p)
                lines.append(f"{rel_prefix}/{out_name}\t{plate_clean}")
                count += 1
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        return count

    tr_cnt = write_split(train_tracks, train_img_dir, "train_images", os.path.join(EXPORT_DIR, "rec_gt_train.txt"))
    va_cnt = write_split(val_tracks, val_img_dir, "val_images", os.path.join(EXPORT_DIR, "rec_gt_val.txt"))
    return {
        "export_dir": EXPORT_DIR,
        "readable_tracks": len(readable_tracks),
        "train_images": tr_cnt,
        "val_images": va_cnt,
    }


HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Fast Plate Ground-Truth Labeler</title>
<style>
  body { font-family: system-ui, -apple-system, sans-serif; background: #0b1120; color: #f1f5f9; margin: 0; padding: 18px; }
  .wrap { max-width: 1220px; margin: 0 auto; }
  .topbar { display: flex; justify-content: space-between; align-items: center; background: #1e293b; padding: 12px 18px; border-radius: 12px; border: 1px solid #334155; margin-bottom: 16px; }
  .stats span { margin-right: 18px; font-weight: 700; font-size: 14px; }
  .num { color: #38bdf8; font-size: 17px; }
  .grid { display: grid; grid-template-columns: 380px 1fr; gap: 18px; }
  .panel { background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 16px; }
  .veh-wrap { position: relative; display: inline-block; width: 100%; background: #020617; border-radius: 8px; overflow: hidden; cursor: crosshair; user-select: none; }
  .veh-img { width: 100%; max-height: 380px; object-fit: contain; display: block; pointer-events: none; }
  .sel-box { position: absolute; border: 2px solid #38bdf8; background: rgba(56, 189, 248, 0.22); pointer-events: none; display: none; }
  .cands { display: grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); gap: 10px; margin-bottom: 16px; }
  .cand { background: #0f172a; border: 2px solid #334155; border-radius: 8px; padding: 6px; text-align: center; cursor: pointer; }
  .cand.checked { border-color: #38bdf8; }
  .cand img { width: 100%; height: 82px; object-fit: contain; display: block; margin-bottom: 4px; }
  .cand label { font-size: 11px; color: #cbd5e1; cursor: pointer; }
  .zoom-fallback { grid-column: 1 / -1; display: flex; gap: 14px; align-items: center; background: #0f172a; border: 1px dashed #38bdf8; border-radius: 8px; padding: 10px; }
  .zoom-fallback canvas { width: 220px; height: 120px; background: #020617; border-radius: 6px; image-rendering: auto; }
  .input-row { display: flex; gap: 10px; align-items: center; margin-bottom: 12px; }
  input[type=text] { flex: 1; font-size: 24px; font-weight: 800; letter-spacing: 3px; text-transform: uppercase; padding: 10px 14px; border-radius: 8px; border: 2px solid #38bdf8; background: #020617; color: #fff; }
  button { padding: 11px 16px; border-radius: 8px; border: none; font-weight: 700; font-size: 14px; cursor: pointer; }
  .btn-save { background: #0284c7; color: #fff; }
  .btn-bad { background: #b91c1c; color: #fff; }
  .btn-nav { background: #334155; color: #e2e8f0; }
  .btn-exp { background: #047857; color: #fff; }
  .opts-row { display: flex; align-items: center; gap: 16px; margin-bottom: 10px; font-size: 13px; color: #cbd5e1; }
  .hints { font-size: 12px; color: #94a3b8; line-height: 1.6; }
  kbd { background: #0f172a; border: 1px solid #475569; border-radius: 4px; padding: 2px 6px; color: #e2e8f0; font-family: monospace; }
  .badge { display: inline-block; padding: 3px 9px; border-radius: 999px; font-size: 12px; font-weight: 700; background: #0f172a; color: #38bdf8; margin-bottom: 8px; }
</style>
</head>
<body>
<div class="wrap">
  <div class="topbar">
    <div class="stats">
      <span>Progress: <b class="num" id="stProg">0 / 0</b></span>
      <span>Readable: <b class="num" id="stRead">0</b></span>
      <span>Unreadable: <b class="num" id="stUnread">0</b></span>
    </div>
    <div>
      <button class="btn-nav" onclick="navTrack('prev')">← Prev (Ctrl+Z)</button>
      <button class="btn-nav" onclick="navTrack('next')">Next Unlabeled →</button>
      <button class="btn-exp" onclick="exportDataset()">Export PaddleOCR Dataset</button>
    </div>
  </div>

  <div class="grid">
    <div class="panel">
      <div class="badge" id="catBadge">Category</div>
      <div style="font-size:12px;color:#94a3b8;margin-bottom:8px;word-break:break-all;" id="vidLabel"></div>
      <div class="veh-wrap" id="vehWrap" title="Move mouse to magnify or click-and-drag a box over the plate to crop it">
        <img id="vehImg" class="veh-img" src="" alt="Vehicle">
        <div class="sel-box" id="selBox"></div>
      </div>
      <div style="font-size:11px;color:#94a3b8;margin-top:6px;">Tip: Hover over vehicle to zoom plate, or drag a box to crop it.</div>
    </div>

    <div class="panel">
      <div style="font-weight:700;margin-bottom:8px;">Plate Crops (uncheck blurry sibling crops before saving):</div>
      <div class="cands" id="candsBox"></div>

      <div class="input-row">
        <input type="text" id="plateInput" placeholder="TYPE PLATE OR PRESS \ FOR UNREADABLE" autocomplete="off">
        <button class="btn-save" onclick="submitLabel('readable')">Save (Enter)</button>
        <button class="btn-bad" onclick="submitLabel('unreadable')">Unreadable (\ / Esc)</button>
      </div>

      <div class="opts-row">
        <label style="cursor:pointer;"><input type="checkbox" id="twoLineChk"> 2-Line Stacked Plate (e.g. Rickshaw D18 / 09656) [Alt+2]</label>
      </div>

      <div class="hints">
        Shortcuts: <kbd>Enter</kbd> Save readable plate &nbsp;|&nbsp;
        <kbd>\\</kbd> or <kbd>Esc</kbd> or <kbd>Delete</kbd> Mark Unreadable &nbsp;|&nbsp;
        <kbd>Ctrl+Z</kbd> Prev track &nbsp;|&nbsp;
        <kbd>Alt+2</kbd> Toggle 2-Line
      </div>
      <div id="statusMsg" style="margin-top:10px;font-size:13px;color:#38bdf8;"></div>
    </div>
  </div>
</div>

<script>
let currentTrack = null;
const prefetchCache = new Set();
let zoomCanvas = null;
let dragStart = null;

function prefetchImages(urls) {
  (urls || []).forEach(u => {
    if (!prefetchCache.has(u)) {
      prefetchCache.add(u);
      const im = new Image();
      im.src = u;
    }
  });
}

function drawZoomRegion(normX, normY) {
  if (!zoomCanvas) return;
  const img = document.getElementById('vehImg');
  if (!img || !img.naturalWidth) return;
  const ctx = zoomCanvas.getContext('2d');
  const nw = img.naturalWidth, nh = img.naturalHeight;
  const sw = Math.max(40, nw * 0.42);
  const sh = Math.max(30, nh * 0.34);
  const sx = Math.max(0, Math.min(nw - sw, normX * nw - sw * 0.5));
  const sy = Math.max(0, Math.min(nh - sh, normY * nh - sh * 0.5));
  ctx.clearRect(0, 0, zoomCanvas.width, zoomCanvas.height);
  ctx.drawImage(img, sx, sy, sw, sh, 0, 0, zoomCanvas.width, zoomCanvas.height);
}

function renderState(data) {
  document.getElementById('stProg').textContent = `${data.labeled} / ${data.total}`;
  document.getElementById('stRead').textContent = data.readable;
  document.getElementById('stUnread').textContent = data.unreadable;
  prefetchImages(data.prefetch);

  currentTrack = data.current;
  if (!currentTrack) return;

  document.getElementById('catBadge').textContent = `${currentTrack.category}  (#${currentTrack.index + 1})`;
  document.getElementById('vidLabel').textContent = currentTrack.vehicle_id;

  const vehImg = document.getElementById('vehImg');
  vehImg.src = currentTrack.vehicle_img || '';

  const candsBox = document.getElementById('candsBox');
  candsBox.innerHTML = '';
  zoomCanvas = null;

  const cands = currentTrack.plate_cands || [];
  const savedSel = currentTrack.saved_label && currentTrack.saved_label.selected_images
    ? new Set(currentTrack.saved_label.selected_images.split(';'))
    : null;

  if (cands.length > 0) {
    cands.forEach((c) => {
      const isChecked = savedSel ? savedSel.has(c.name) : true;
      const div = document.createElement('div');
      div.className = 'cand' + (isChecked ? ' checked' : '');
      div.innerHTML = `<img src="${c.url}"><label><input type="checkbox" value="${c.name}" ${isChecked ? 'checked' : ''}> ${c.name}</label>`;
      div.onclick = (e) => {
        const cb = div.querySelector('input');
        if (e.target !== cb) cb.checked = !cb.checked;
        div.classList.toggle('checked', cb.checked);
      };
      candsBox.appendChild(div);
    });
  } else {
    const fb = document.createElement('div');
    fb.className = 'zoom-fallback';
    fb.innerHTML = `<canvas id="autoZoomCv" width="320" height="175"></canvas>
      <div style="font-size:12px;color:#cbd5e1;line-height:1.5;">
        <b style="color:#38bdf8;">No dedicated plate crop file found — Auto-Zoom Preview active</b><br>
        Move your mouse over the vehicle image on the left to aim this magnifier, or <b>drag a rectangle</b> over the plate to crop &amp; save it.
      </div>`;
    candsBox.appendChild(fb);
    zoomCanvas = document.getElementById('autoZoomCv');
    vehImg.onload = () => drawZoomRegion(0.50, 0.72);
    if (vehImg.complete) drawZoomRegion(0.50, 0.72);
  }

  const inp = document.getElementById('plateInput');
  const tlChk = document.getElementById('twoLineChk');
  const isRickshaw = currentTrack.category.toLowerCase().includes('rickshaw');

  if (currentTrack.saved_label) {
    inp.value = currentTrack.saved_label.status === 'readable' ? currentTrack.saved_label.plate_text : '';
    tlChk.checked = Boolean(currentTrack.saved_label.two_line);
    document.getElementById('statusMsg').textContent = `Previously labeled: ${currentTrack.saved_label.status.toUpperCase()} ${currentTrack.saved_label.plate_text || ''}`;
  } else {
    inp.value = currentTrack.draft_plate || '';
    tlChk.checked = isRickshaw;
    document.getElementById('statusMsg').textContent = currentTrack.draft_plate
      ? `OCR Draft: ${currentTrack.draft_plate} (conf ${(currentTrack.draft_conf || 0).toFixed(2)})`
      : 'No OCR prediction — type plate or press \\ for Unreadable';
  }
  inp.focus();
  inp.select();
}

const vehWrap = document.getElementById('vehWrap');
const selBox = document.getElementById('selBox');

vehWrap.addEventListener('mousemove', (e) => {
  const rect = vehWrap.getBoundingClientRect();
  const nx = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
  const ny = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
  if (zoomCanvas && !dragStart) {
    drawZoomRegion(nx, ny);
  }
  if (dragStart) {
    const x1 = Math.min(dragStart.x, e.clientX - rect.left);
    const y1 = Math.min(dragStart.y, e.clientY - rect.top);
    const w = Math.abs((e.clientX - rect.left) - dragStart.x);
    const h = Math.abs((e.clientY - rect.top) - dragStart.y);
    selBox.style.left = x1 + 'px';
    selBox.style.top = y1 + 'px';
    selBox.style.width = w + 'px';
    selBox.style.height = h + 'px';
  }
});

vehWrap.addEventListener('mousedown', (e) => {
  if (!currentTrack) return;
  const rect = vehWrap.getBoundingClientRect();
  dragStart = { x: e.clientX - rect.left, y: e.clientY - rect.top, rect };
  selBox.style.display = 'block';
  selBox.style.left = dragStart.x + 'px';
  selBox.style.top = dragStart.y + 'px';
  selBox.style.width = '0px';
  selBox.style.height = '0px';
});

window.addEventListener('mouseup', async (e) => {
  if (!dragStart || !currentTrack) return;
  const { x, y, rect } = dragStart;
  dragStart = null;
  selBox.style.display = 'none';

  const endX = Math.max(0, Math.min(rect.width, e.clientX - rect.left));
  const endY = Math.max(0, Math.min(rect.height, e.clientY - rect.top));
  if (Math.abs(endX - x) < 10 || Math.abs(endY - y) < 8) return;

  const res = await fetch('/api/crop_from_best', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      index: currentTrack.index,
      vehicle_id: currentTrack.vehicle_id,
      x1: x / rect.width,
      y1: y / rect.height,
      x2: endX / rect.width,
      y2: endY / rect.height
    })
  });
  renderState(await res.json());
});

async function fetchState(params = '') {
  const res = await fetch('/api/state' + params);
  renderState(await res.json());
}

async function submitLabel(status) {
  if (!currentTrack) return;
  const inp = document.getElementById('plateInput');
  const text = inp.value.trim().toUpperCase();
  if (status === 'readable' && !text) {
    status = 'unreadable';
  }
  const checked = Array.from(document.querySelectorAll('#candsBox input:checked')).map(cb => cb.value);
  const res = await fetch('/api/save', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      index: currentTrack.index,
      vehicle_id: currentTrack.vehicle_id,
      category: currentTrack.category,
      plate_text: status === 'readable' ? text : '',
      status: status,
      two_line: document.getElementById('twoLineChk').checked,
      selected_images: checked.join(';')
    })
  });
  renderState(await res.json());
}

async function navTrack(dir) {
  if (!currentTrack) return;
  const idx = currentTrack.index;
  if (dir === 'prev') {
    await fetchState(`?dir=prev&idx=${idx}`);
  } else {
    await fetchState(`?dir=exact&idx=${idx + 1}`);
  }
}

async function exportDataset() {
  const res = await fetch('/api/export', { method: 'POST' });
  const d = await res.json();
  alert(`Exported ${d.readable_tracks} readable tracks (${d.train_images} train / ${d.val_images} val crops) to:\n${d.export_dir}`);
}

document.addEventListener('keydown', (e) => {
  if (e.key === 'Enter') {
    e.preventDefault();
    submitLabel('readable');
  } else if (e.key === '\\\\' || e.key === 'Escape' || e.key === 'Delete') {
    e.preventDefault();
    submitLabel('unreadable');
  } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
    e.preventDefault();
    navTrack('prev');
  } else if (e.altKey && e.key === '2') {
    e.preventDefault();
    const cb = document.getElementById('twoLineChk');
    cb.checked = !cb.checked;
  }
});

fetchState();
</script>
</body>
</html>
"""


class FastLabelHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def send_json(self, payload: dict):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/":
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif parsed.path == "/api/state":
            qs = parse_qs(parsed.query)
            direction = qs.get("dir", ["next_unlabeled"])[0]
            idx = int(qs["idx"][0]) if "idx" in qs else None
            with STATE_LOCK:
                payload = build_state_payload(target_idx=idx, direction=direction)
            self.send_json(payload)
        elif parsed.path.startswith("/img/"):
            rel_parts = [unquote(p) for p in parsed.path[len("/img/"):].split("/")]
            img_path = os.path.normpath(os.path.join(CROPPED_DIR, *rel_parts))
            if not img_path.startswith(os.path.abspath(CROPPED_DIR)) or not os.path.isfile(img_path):
                self.send_error(404)
                return
            with open(img_path, "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Cache-Control", "public, max-age=86400")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        else:
            self.send_error(404)

    def do_POST(self):
        parsed = urlparse(self.path)
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
        data = json.loads(raw)

        if parsed.path == "/api/save":
            vid = str(data.get("vehicle_id", "")).strip()
            idx = int(data.get("index", 0))
            with STATE_LOCK:
                existing_raw = LABELS.get(vid, {}).get("raw_row", {})
                LABELS[vid] = {
                    "vehicle_id": vid,
                    "category": str(data.get("category", "")).strip(),
                    "plate_text": str(data.get("plate_text", "")).strip().upper(),
                    "status": str(data.get("status", "unreadable")).strip().lower(),
                    "two_line": bool(data.get("two_line", False)),
                    "selected_images": str(data.get("selected_images", "")).strip(),
                    "raw_row": existing_raw,
                }
                flush_ground_truth_csv()
                payload = build_state_payload(target_idx=idx, direction="next_unlabeled")
            self.send_json(payload)
        elif parsed.path == "/api/crop_from_best":
            idx = int(data.get("index", 0))
            with STATE_LOCK:
                if 0 <= idx < len(TRACKS):
                    save_manual_crop_from_best(
                        TRACKS[idx],
                        float(data.get("x1", 0.3)),
                        float(data.get("y1", 0.5)),
                        float(data.get("x2", 0.7)),
                        float(data.get("y2", 0.9)),
                    )
                payload = build_state_payload(target_idx=idx, direction="exact")
            self.send_json(payload)
        elif parsed.path == "/api/export":
            with STATE_LOCK:
                res = export_paddleocr_dataset()
            self.send_json(res)
        else:
            self.send_error(404)


def main():
    print("Indexing cropped tracks into memory...")
    index_tracks_once()
    print(f"Indexed {len(TRACKS)} tracks ({len(LABELS)} already labeled in {GT_CSV}).")
    server = ThreadingHTTPServer((HOST, PORT), FastLabelHandler)
    print(f"Open in browser: http://{HOST}:{PORT}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nLabeler stopped.")


if __name__ == "__main__":
    main()