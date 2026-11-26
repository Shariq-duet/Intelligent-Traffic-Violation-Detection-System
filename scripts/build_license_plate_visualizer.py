"""
License Plate Extraction & OCR Visualizer Generator
===================================================
1. Scans vehicle crops across Cars, Bikes/Motorcycles, and Rickshaws.
2. Detects license plates with Models/plate_detector.pt.
3. Crops the best plate with padding.
4. Performs Pakistani emblem suppression & contrast preprocessing.
5. Runs PaddleOCR + Pakistani character-correction logic.
6. Saves plate crops to output/license_plates/crops/
7. Writes output/license_plate_ocr_results.csv
8. Generates output/license_plate_visualizer.html
9. Updates output/model_review_hub.html with plate metrics.
"""

import os
import sys
import re
import cv2
import json
import logging
import numpy as np
import pandas as pd
from ultralytics import YOLO
from paddleocr import PaddleOCR

# Fix Windows console UTF-8 output
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Disable Paddle logging noise
logging.getLogger("ppocr").setLevel(logging.ERROR)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.normpath(os.path.join(SCRIPT_DIR, ".."))
CROPPED_PHOTOS_DIR = os.path.join(PROJECT_ROOT, "output", "cropped_photos")
RICKSHAW_CROPS_DIR = os.path.join(PROJECT_ROOT, "output", "dataset_rickshaws", "clean_crops")
MODELS_DIR = os.path.join(PROJECT_ROOT, "Models")

PLATE_MODEL_PATH = os.path.join(MODELS_DIR, "plate_detector.pt")
OUTPUT_BASE = os.path.join(PROJECT_ROOT, "output", "license_plates")
PLATE_CROPS_DIR = os.path.join(OUTPUT_BASE, "crops")
CSV_PATH = os.path.join(PROJECT_ROOT, "output", "license_plate_ocr_results.csv")
HTML_PATH = os.path.join(PROJECT_ROOT, "output", "license_plate_visualizer.html")
HUB_HTML_PATH = os.path.join(PROJECT_ROOT, "output", "model_review_hub.html")

os.makedirs(PLATE_CROPS_DIR, exist_ok=True)

CONFIDENCE_THRESHOLD = 0.35


# =====================================================================
# 🧠 PAKISTANI OCR LOGIC & PREPROCESSING
# =====================================================================
def remove_red_emblem(img):
    """Suppresses red/maroon provincial emblems (e.g. Sindh/Punjab) from plates."""
    if img is None or img.size == 0:
        return img
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lower_red1 = np.array([0, 35, 35])
    upper_red1 = np.array([18, 255, 255])
    lower_red2 = np.array([160, 35, 35])
    upper_red2 = np.array([180, 255, 255])
    mask = cv2.inRange(hsv, lower_red1, upper_red1) | cv2.inRange(hsv, lower_red2, upper_red2)
    mask[:, int(w * 0.35):] = 0
    mask[int(h * 0.55):, :] = 0
    if np.any(mask):
        bg_color = [int(x) for x in np.median(img[int(h * 0.6):, :], axis=(0, 1))]
        cleaned = img.copy()
        cleaned[mask > 0] = bg_color
        return cleaned
    return img


def preprocess_for_ocr(img):
    """Applies 2x cubic upscale for text recognition (red emblem suppression bypassed to preserve characters)."""
    if img is None or img.size == 0:
        return None
    scale = 200
    w = int(img.shape[1] * scale / 100)
    h = int(img.shape[0] * scale / 100)
    return cv2.resize(img, (max(1, w), max(1, h)), interpolation=cv2.INTER_CUBIC)


def apply_pakistan_correction(text):
    """Cleans, formats, and disambiguates alphanumeric characters in Pakistani plates."""
    if not isinstance(text, str) or not text:
        return ""
    # Strip whitespace, brackets, and pipe noise (never strip valid trailing digits)
    text = text.strip(" |][)(_-\t\r\n")
    text = re.sub(r'[^A-Z0-9-]', '', text.upper())
    if not text:
        return ""

    if "-" in text:
        parts = text.split('-')
        alpha_part = parts[0]
        num_part = "".join(parts[1:])
    else:
        # If plate begins with digit confusion e.g. 3VF591 or 8ZD796 where first character is B
        if len(text) >= 5 and text[0] in ['3', '8', '0'] and text[1].isalpha():
            if text[0] in ['3', '8']:
                text = 'B' + text[1:]
            elif text[0] == '0':
                text = 'O' + text[1:]

        match = re.search(r'\d', text)
        if match:
            idx = match.start()
            alpha_part = text[:idx]
            num_part = text[idx:]
        else:
            alpha_part, num_part = text, ""

    dict_to_letters = {'8': 'B', '3': 'B', '0': 'O'}
    dict_to_numbers = {'O': '0', 'I': '1', 'L': '1', 'B': '8', 'S': '5'}

    new_alpha = "".join([dict_to_letters.get(c, c) for c in alpha_part])
    new_num = "".join([dict_to_numbers.get(c, c) for c in num_part])
    return (new_alpha + new_num).replace('-', '')


def run_ocr(ocr_engine, crop_img):
    """Runs PaddleOCR and returns (raw_text, clean_text, confidence, is_readable)."""
    if crop_img is None or crop_img.size == 0:
        return "", "", 0.0, False

    processed = preprocess_for_ocr(crop_img)
    try:
        result = ocr_engine.ocr(processed)
        raw_text = ""
        conf = 0.0
        if result:
            stack = [result]
            while stack:
                current = stack.pop(0)
                if isinstance(current, list):
                    stack.extend(current)
                elif isinstance(current, tuple) and len(current) == 2:
                    if isinstance(current[0], str):
                        raw_text += current[0]
                        conf = float(current[1])
        cleaned_text = apply_pakistan_correction(raw_text)
        is_readable = len(cleaned_text) >= 3
        return raw_text, cleaned_text, conf, is_readable
    except Exception:
        return "", "", 0.0, False


# =====================================================================
# 🎨 HTML VISUALIZER GENERATOR
# =====================================================================
def generate_html_visualizer(records):
    records_json = json.dumps(records)
    html_template = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>License Plate Review & OCR Ground Truth Dashboard</title>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;700;800&display=swap" rel="stylesheet">
  <style>
    :root {
      --bg: #0b0f19;
      --card: #151d30;
      --card-hover: #1c2742;
      --border: #232f48;
      --accent: #38bdf8;
      --success: #10b981;
      --danger: #ef4444;
      --warning: #f59e0b;
      --text: #f3f4f6;
      --muted: #9ca3af;
      --plate-box: #0f172a;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: 'Inter', sans-serif;
      background: radial-gradient(circle at 50% 0%, #0e2242 0%, var(--bg) 80%);
      color: var(--text);
      min-height: 100vh;
      padding: 24px 32px;
    }
    .header {
      display: flex; justify-content: space-between; align-items: center; gap: 20px;
      padding: 22px 28px; background: var(--card); border: 1px solid var(--border);
      border-radius: 18px; margin-bottom: 24px; box-shadow: 0 10px 30px rgba(0,0,0,0.5);
    }
    .header-title { display: flex; align-items: center; gap: 16px; }
    .badge-icon {
      background: linear-gradient(135deg, #0284c7, #38bdf8); width: 54px; height: 54px;
      border-radius: 14px; display: flex; align-items: center; justify-content: center; font-size: 26px;
    }
    .btn {
      background: #1e293b; color: var(--text); border: 1px solid var(--border);
      padding: 9px 16px; border-radius: 10px; font-weight: 600; font-size: 13px;
      cursor: pointer; transition: all 0.2s ease; display: inline-flex; align-items: center; gap: 6px;
    }
    .btn:hover { background: #2b3952; border-color: #3b4e72; }
    .btn.active { background: #0284c7; border-color: #38bdf8; color: #fff; }
    .btn-success { background: rgba(16, 185, 129, 0.2); border-color: rgba(16, 185, 129, 0.5); color: #34d399; }
    .btn-success:hover, .btn-success.active { background: #10b981; color: #fff; }
    .btn-danger { background: rgba(239, 68, 68, 0.2); border-color: rgba(239, 68, 68, 0.5); color: #f87171; }
    .btn-danger:hover, .btn-danger.active { background: #ef4444; color: #fff; }
    .btn-warning { background: rgba(245, 158, 11, 0.2); border-color: rgba(245, 158, 11, 0.5); color: #fbbf24; }
    .btn-warning:hover, .btn-warning.active { background: #f59e0b; color: #111; }

    /* KPI Grid */
    .kpi-grid {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
      gap: 14px; margin-bottom: 24px;
    }
    .kpi-card {
      background: var(--card); border: 1px solid var(--border);
      border-radius: 14px; padding: 16px 18px; display: flex; flex-direction: column; gap: 4px;
    }
    .kpi-label { font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.5px; color: var(--muted); }
    .kpi-val { font-size: 22px; font-weight: 800; font-family: 'JetBrains Mono', monospace; }
    .kpi-val.accent { color: var(--accent); }
    .kpi-val.success { color: var(--success); }
    .kpi-val.danger { color: var(--danger); }
    .kpi-val.warning { color: var(--warning); }

    /* Controls Bar */
    .controls {
      background: var(--card); border: 1px solid var(--border); border-radius: 14px;
      padding: 16px 20px; display: flex; flex-wrap: wrap; gap: 14px; justify-content: space-between;
      align-items: center; margin-bottom: 24px;
    }
    .filter-group { display: flex; flex-wrap: wrap; gap: 8px; }
    .search-input {
      background: #0f172a; border: 1px solid var(--border); color: #fff;
      padding: 9px 16px; border-radius: 10px; font-size: 13px; width: 280px; outline: none;
    }
    .search-input:focus { border-color: var(--accent); }

    /* Grid */
    .grid {
      display: grid; grid-template-columns: repeat(auto-fill, minmax(320px, 1fr)); gap: 20px;
    }
    .card {
      background: var(--card); border: 2px solid var(--border); border-radius: 16px;
      overflow: hidden; display: flex; flex-direction: column; transition: all 0.2s ease;
      box-shadow: 0 4px 15px rgba(0,0,0,0.3);
    }
    .card:hover { transform: translateY(-2px); box-shadow: 0 8px 25px rgba(0,0,0,0.45); }
    .card.reviewed-correct { border-color: rgba(16, 185, 129, 0.7); background: #122425; }
    .card.reviewed-incorrect { border-color: rgba(239, 68, 68, 0.7); background: #26161b; }
    .card.reviewed-blurry { border-color: rgba(245, 158, 11, 0.7); background: #261f14; }

    .plate-wrap {
      width: 100%; height: 130px; background: #000; display: flex; align-items: center;
      justify-content: center; overflow: hidden; border-bottom: 1px solid var(--border);
      position: relative; cursor: zoom-in;
    }
    .plate-wrap img { max-width: 100%; max-height: 100%; object-fit: contain; }
    .zoom-hint {
      position: absolute; bottom: 6px; right: 8px; background: rgba(0,0,0,0.7);
      padding: 3px 8px; border-radius: 6px; font-size: 11px; color: var(--muted);
    }

    .card-body { padding: 16px; display: flex; flex-direction: column; gap: 12px; flex: 1; }
    .ocr-header { display: flex; justify-content: space-between; align-items: center; }
    .plate-badge-box {
      background: var(--plate-box); border: 1.5px solid #475569; border-radius: 8px;
      padding: 8px 12px; text-align: center;
    }
    .plate-text {
      font-family: 'JetBrains Mono', monospace; font-size: 17px; font-weight: 800;
      letter-spacing: 1.5px; color: #38bdf8;
    }
    .plate-text.empty { color: #f87171; font-size: 13px; font-style: italic; }

    .meta-row { display: flex; justify-content: space-between; font-size: 12px; color: var(--muted); }
    .meta-val { font-weight: 600; color: #fff; font-family: 'JetBrains Mono', monospace; }

    /* Review Area */
    .review-box {
      background: rgba(15, 23, 42, 0.8); border: 1px solid var(--border); border-radius: 12px;
      padding: 12px; display: flex; flex-direction: column; gap: 10px; margin-top: auto;
    }
    .review-status-pill {
      font-size: 11px; font-weight: 700; text-transform: uppercase; padding: 4px 8px;
      border-radius: 6px; display: inline-block; width: fit-content;
    }
    .status-unreviewed { background: #334155; color: #cbd5e1; }
    .status-correct { background: rgba(16, 185, 129, 0.25); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.5); }
    .status-incorrect { background: rgba(239, 68, 68, 0.25); color: #f87171; border: 1px solid rgba(239, 68, 68, 0.5); }
    .status-blurry { background: rgba(245, 158, 11, 0.25); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.5); }

    .action-btn-row { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 6px; }
    .act-btn {
      padding: 6px 4px; border-radius: 8px; font-size: 11px; font-weight: 700;
      border: 1px solid transparent; cursor: pointer; text-align: center; transition: all 0.15s ease;
    }
    .act-btn.correct { background: rgba(16, 185, 129, 0.15); border-color: rgba(16, 185, 129, 0.4); color: #34d399; }
    .act-btn.correct:hover, .act-btn.correct.selected { background: #10b981; color: #fff; }
    .act-btn.incorrect { background: rgba(239, 68, 68, 0.15); border-color: rgba(239, 68, 68, 0.4); color: #f87171; }
    .act-btn.incorrect:hover, .act-btn.incorrect.selected { background: #ef4444; color: #fff; }
    .act-btn.blurry { background: rgba(245, 158, 11, 0.15); border-color: rgba(245, 158, 11, 0.4); color: #fbbf24; }
    .act-btn.blurry:hover, .act-btn.blurry.selected { background: #f59e0b; color: #111; }

    .actual-input-wrap { display: flex; flex-direction: column; gap: 4px; }
    .actual-input-label { font-size: 11px; font-weight: 600; color: var(--muted); }
    .actual-input {
      background: #020617; border: 1px solid #334155; border-radius: 8px; color: #fff;
      padding: 7px 10px; font-family: 'JetBrains Mono', monospace; font-size: 13px; font-weight: 700;
      outline: none; text-transform: uppercase;
    }
    .actual-input:focus { border-color: var(--accent); }

    .tags { display: flex; flex-wrap: wrap; gap: 6px; }
    .tag {
      font-size: 11px; font-weight: 600; padding: 2px 7px; border-radius: 6px;
      background: #1e293b; color: var(--muted);
    }
    .tag.success { background: rgba(16, 185, 129, 0.2); color: #34d399; }
    .tag.danger { background: rgba(239, 68, 68, 0.2); color: #f87171; }

    /* Modal */
    .modal {
      display: none; position: fixed; top: 0; left: 0; width: 100vw; height: 100vh;
      background: rgba(0,0,0,0.85); z-index: 100; align-items: center; justify-content: center;
      padding: 20px;
    }
    .modal.active { display: flex; }
    .modal-content {
      background: var(--card); border: 1px solid var(--border); border-radius: 18px;
      padding: 24px; max-width: 650px; width: 100%; display: flex; flex-direction: column; gap: 16px;
      box-shadow: 0 20px 50px rgba(0,0,0,0.7);
    }
    .modal-img-wrap {
      width: 100%; height: 260px; background: #000; display: flex; align-items: center;
      justify-content: center; border-radius: 12px; border: 1px solid var(--border); overflow: hidden;
    }
    .modal-img-wrap img { max-width: 100%; max-height: 100%; object-fit: contain; }
  </style>
</head>
<body>
  <div class="header">
    <div class="header-title">
      <div class="badge-icon">🪪</div>
      <div>
        <h1 style="font-size: 22px; font-weight: 800;">License Plate Review & OCR Ground Truth Dashboard</h1>
        <p style="font-size: 13px; color: var(--muted); margin-top: 4px;">Human Review Tool • Verification & Correction • Ground Truth Collection</p>
      </div>
    </div>
    <div style="display: flex; gap: 10px;">
      <button class="btn btn-success" onclick="exportReviewCSV()">💾 Export Reviews (CSV)</button>
      <button class="btn" onclick="document.getElementById('importFile').click()">📂 Import Reviews</button>
      <input type="file" id="importFile" accept=".csv" style="display: none;" onchange="importReviewCSV(event)">
    </div>
  </div>

  <!-- Review KPI Dashboard -->
  <div class="kpi-grid">
    <div class="kpi-card">
      <span class="kpi-label">Total Plates</span>
      <span class="kpi-val accent" id="kpiTotal">0</span>
    </div>
    <div class="kpi-card">
      <span class="kpi-label">Review Progress</span>
      <span class="kpi-val accent" id="kpiProgress">0%</span>
    </div>
    <div class="kpi-card">
      <span class="kpi-label">✅ Correct OCR</span>
      <span class="kpi-val success" id="kpiCorrect">0</span>
    </div>
    <div class="kpi-card">
      <span class="kpi-label">❌ Incorrect OCR</span>
      <span class="kpi-val danger" id="kpiIncorrect">0</span>
    </div>
    <div class="kpi-card">
      <span class="kpi-label">🌫️ Too Blurry</span>
      <span class="kpi-val warning" id="kpiBlurry">0</span>
    </div>
    <div class="kpi-card">
      <span class="kpi-label">⏳ Unreviewed</span>
      <span class="kpi-val" style="color: #94a3b8;" id="kpiUnreviewed">0</span>
    </div>
  </div>

  <!-- Filter Controls -->
  <div class="controls">
    <div class="filter-group">
      <button class="btn active" onclick="setFilter('all', this)">All (<span id="cntAll">0</span>)</button>
      <button class="btn" style="color: #cbd5e1;" onclick="setFilter('unreviewed', this)">⏳ Unreviewed (<span id="cntUnreviewed">0</span>)</button>
      <button class="btn btn-success" onclick="setFilter('correct', this)">✅ Correct (<span id="cntCorrect">0</span>)</button>
      <button class="btn btn-danger" onclick="setFilter('incorrect', this)">❌ Incorrect (<span id="cntIncorrect">0</span>)</button>
      <button class="btn btn-warning" onclick="setFilter('blurry', this)">🌫️ Blurry (<span id="cntBlurry">0</span>)</button>
      <span style="border-right: 1px solid var(--border); margin: 0 4px;"></span>
      <button class="btn" onclick="setFilter('cars', this)">🚗 Cars</button>
      <button class="btn" onclick="setFilter('bikes', this)">🏍️ Bikes</button>
      <button class="btn" onclick="setFilter('rickshaws', this)">🛺 Rickshaws</button>
    </div>
    <div>
      <input type="text" class="search-input" id="searchBox" placeholder="🔍 Search Plate #, Vehicle ID..." oninput="applyFilters()">
    </div>
  </div>

  <!-- Grid of Plate Cards -->
  <div class="grid" id="plateGrid"></div>

  <!-- Zoom & Review Modal -->
  <div class="modal" id="modal" onclick="closeModal()">
    <div class="modal-content" onclick="event.stopPropagation()">
      <div style="display: flex; justify-content: space-between; align-items: center;">
        <h3 id="modalTitle" style="font-size: 17px; font-weight: 700;">Plate Review</h3>
        <button class="btn" onclick="closeModal()">✕</button>
      </div>
      <div class="modal-img-wrap">
        <img id="modalImg" src="" alt="Zoomed Plate">
      </div>
      <div id="modalDetails"></div>
      <div id="modalReviewControls" class="review-box"></div>
      <div style="display: flex; justify-content: space-between; align-items: center; margin-top: 6px;">
        <button class="btn" onclick="prevPlate()">← Previous (Left)</button>
        <span style="font-size: 12px; color: var(--muted);">Shortcut: [1] Correct • [2] Incorrect • [3] Blurry</span>
        <button class="btn" onclick="nextPlate()">Next (Right) →</button>
      </div>
    </div>
  </div>

  <script>
    const data = """ + records_json + """;
    const STORAGE_KEY = 'license_plate_manual_reviews_v1';
    
    // Load reviews from localStorage
    let reviews = {};
    try {
      const saved = localStorage.getItem(STORAGE_KEY);
      if (saved) reviews = JSON.parse(saved);
    } catch(e) {
      console.error('Failed to load reviews from localStorage', e);
    }

    let currentFilter = 'all';
    let currentModalIndex = -1;
    let filteredIndices = [];

    function saveReviews() {
      try {
        localStorage.setItem(STORAGE_KEY, JSON.stringify(reviews));
      } catch(e) {
        console.error('Failed to save to localStorage', e);
      }
      updateKPIs();
    }

    function setReviewStatus(idx, status) {
      const r = data[idx];
      const key = r.crop_filename || (r.vehicle_id + '_' + r.category);
      if (!reviews[key]) reviews[key] = {};
      reviews[key].status = status;
      
      // Auto-populate actual plate text if marking correct and empty
      if (status === 'correct' && !reviews[key].actual && r.clean_text) {
        reviews[key].actual = r.clean_text;
      }
      if (status === 'blurry' && !reviews[key].actual) {
        reviews[key].actual = 'BLURRY';
      }

      saveReviews();
      applyFilters();
      if (currentModalIndex === idx) renderModalContent(idx);
    }

    function setActualText(idx, val) {
      const r = data[idx];
      const key = r.crop_filename || (r.vehicle_id + '_' + r.category);
      if (!reviews[key]) reviews[key] = {};
      reviews[key].actual = val.toUpperCase().trim();
      
      // If user typed actual text and status is unreviewed, mark as reviewed (correct or incorrect)
      if (!reviews[key].status) {
        if (r.clean_text && reviews[key].actual === r.clean_text.toUpperCase()) {
          reviews[key].status = 'correct';
        } else {
          reviews[key].status = 'incorrect';
        }
      }
      saveReviews();
    }

    function getReview(r) {
      const key = r.crop_filename || (r.vehicle_id + '_' + r.category);
      return reviews[key] || { status: '', actual: '' };
    }

    function updateKPIs() {
      const total = data.length;
      let correct = 0, incorrect = 0, blurry = 0;
      data.forEach(r => {
        const rev = getReview(r);
        if (rev.status === 'correct') correct++;
        else if (rev.status === 'incorrect') incorrect++;
        else if (rev.status === 'blurry') blurry++;
      });
      const reviewed = correct + incorrect + blurry;
      const unreviewed = total - reviewed;
      const pct = ((reviewed / max(1, total)) * 100).toFixed(1);

      document.getElementById('kpiTotal').innerText = total;
      document.getElementById('kpiProgress').innerText = reviewed + ' / ' + total + ' (' + pct + '%)';
      document.getElementById('kpiCorrect').innerText = correct;
      document.getElementById('kpiIncorrect').innerText = incorrect;
      document.getElementById('kpiBlurry').innerText = blurry;
      document.getElementById('kpiUnreviewed').innerText = unreviewed;

      document.getElementById('cntAll').innerText = total;
      document.getElementById('cntUnreviewed').innerText = unreviewed;
      document.getElementById('cntCorrect').innerText = correct;
      document.getElementById('cntIncorrect').innerText = incorrect;
      document.getElementById('cntBlurry').innerText = blurry;
    }

    function max(a, b) { return a > b ? a : b; }

    function setFilter(filt, btn) {
      currentFilter = filt;
      document.querySelectorAll('.filter-group .btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      applyFilters();
    }

    function applyFilters() {
      const q = document.getElementById('searchBox').value.trim().toUpperCase();
      filteredIndices = [];

      data.forEach((r, idx) => {
        const rev = getReview(r);
        const st = rev.status || 'unreviewed';

        if (currentFilter === 'unreviewed' && st !== 'unreviewed') return;
        if (currentFilter === 'correct' && st !== 'correct') return;
        if (currentFilter === 'incorrect' && st !== 'incorrect') return;
        if (currentFilter === 'blurry' && st !== 'blurry') return;
        if (currentFilter === 'cars' && r.category !== 'Cars') return false;
        if (currentFilter === 'bikes' && r.category !== 'Bikes_Motorcycles') return false;
        if (currentFilter === 'rickshaws' && r.category !== 'Rickshaws') return false;

        if (q) {
          const matchPlate = r.clean_text && r.clean_text.toUpperCase().includes(q);
          const matchRaw = r.raw_text && r.raw_text.toUpperCase().includes(q);
          const matchId = r.vehicle_id && r.vehicle_id.toUpperCase().includes(q);
          const matchActual = rev.actual && rev.actual.toUpperCase().includes(q);
          if (!matchPlate && !matchRaw && !matchId && !matchActual) return;
        }

        filteredIndices.push(idx);
      });

      renderGrid();
    }

    function renderGrid() {
      const container = document.getElementById('plateGrid');
      if (filteredIndices.length === 0) {
        container.innerHTML = '<div style="grid-column: 1/-1; text-align: center; padding: 60px 20px; color: var(--muted);">' +
          '<div style="font-size: 36px; margin-bottom: 12px;">🔍</div>' +
          '<h3>No license plates match the selected filters</h3>' +
          '</div>';
        return;
      }

      container.innerHTML = filteredIndices.map(idx => {
        const r = data[idx];
        const rev = getReview(r);
        const st = rev.status || 'unreviewed';
        
        let cardClass = 'card';
        if (st === 'correct') cardClass += ' reviewed-correct';
        else if (st === 'incorrect') cardClass += ' reviewed-incorrect';
        else if (st === 'blurry') cardClass += ' reviewed-blurry';

        let statusBadge = '<span class="review-status-pill status-unreviewed">⏳ Unreviewed</span>';
        if (st === 'correct') statusBadge = '<span class="review-status-pill status-correct">✅ Correct OCR</span>';
        else if (st === 'incorrect') statusBadge = '<span class="review-status-pill status-incorrect">❌ Incorrect OCR</span>';
        else if (st === 'blurry') statusBadge = '<span class="review-status-pill status-blurry">🌫️ Too Blurry</span>';

        const ocrConfPct = (Number(r.ocr_conf || 0) * 100).toFixed(1);
        const detConfPct = (Number(r.det_conf || 0) * 100).toFixed(1);
        const actualVal = rev.actual || '';

        return `
          <div class="${cardClass}">
            <div class="plate-wrap" onclick="openModal(${idx})">
              <img src="${r.rel_path}" alt="${r.vehicle_id}" loading="lazy">
              <span class="zoom-hint">🔍 Zoom / Review</span>
            </div>
            <div class="card-body">
              <div class="ocr-header">
                <div class="plate-badge-box">
                  <div class="plate-text ${r.clean_text ? '' : 'empty'}">
                    ${r.clean_text ? r.clean_text : 'UNREADABLE'}
                  </div>
                </div>
                ${statusBadge}
              </div>

              <div class="meta-row">
                <span>Paddle OCR</span>
                <span class="meta-val" style="color: var(--accent);">${r.clean_text || '-'}</span>
              </div>
              <div class="meta-row">
                <span>OCR Confidence</span>
                <span class="meta-val" style="color: ${r.ocr_conf >= 0.75 ? '#34d399' : (r.ocr_conf >= 0.5 ? '#fbbf24' : '#f87171')}">${ocrConfPct}%</span>
              </div>
              <div class="meta-row">
                <span>Vehicle / Type</span>
                <span class="meta-val">${r.category} • ${r.vehicle_id}</span>
              </div>

              <!-- Interactive Review Form -->
              <div class="review-box">
                <div style="font-size: 11px; font-weight: 700; color: #cbd5e1; text-transform: uppercase;">Review Decision</div>
                <div class="action-btn-row">
                  <button class="act-btn correct ${st === 'correct' ? 'selected' : ''}" onclick="setReviewStatus(${idx}, 'correct')">✅ Correct</button>
                  <button class="act-btn incorrect ${st === 'incorrect' ? 'selected' : ''}" onclick="setReviewStatus(${idx}, 'incorrect')">❌ Incorrect</button>
                  <button class="act-btn blurry ${st === 'blurry' ? 'selected' : ''}" onclick="setReviewStatus(${idx}, 'blurry')">🌫️ Blurry</button>
                </div>
                <div class="actual-input-wrap">
                  <span class="actual-input-label">Actual Text on Plate (Ground Truth):</span>
                  <input type="text" class="actual-input" placeholder="e.g. LEB 1234" value="${actualVal}" onchange="setActualText(${idx}, this.value)" oninput="setActualText(${idx}, this.value)">
                </div>
              </div>

            </div>
          </div>
        `;
      }).join('');
    }

    function openModal(idx) {
      currentModalIndex = idx;
      renderModalContent(idx);
      document.getElementById('modal').classList.add('active');
    }

    function closeModal() {
      document.getElementById('modal').classList.remove('active');
      currentModalIndex = -1;
    }

    function renderModalContent(idx) {
      const r = data[idx];
      const rev = getReview(r);
      const st = rev.status || 'unreviewed';
      const ocrConfPct = (Number(r.ocr_conf || 0) * 100).toFixed(1);
      const detConfPct = (Number(r.det_conf || 0) * 100).toFixed(1);

      document.getElementById('modalImg').src = r.rel_path;
      document.getElementById('modalTitle').innerText = r.category + ' — ' + r.vehicle_id + ' (' + (r.clean_text || 'Unreadable') + ')';
      
      document.getElementById('modalDetails').innerHTML = `
        <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 8px; font-size: 13px; background: #0f172a; padding: 12px; border-radius: 10px;">
          <div><span style="color: var(--muted);">Clean Plate:</span> <strong style="color: #38bdf8; font-family: monospace; font-size: 15px;">${r.clean_text || 'N/A'}</strong></div>
          <div><span style="color: var(--muted);">Raw OCR:</span> <strong style="color: #cbd5e1; font-family: monospace;">${r.raw_text || 'N/A'}</strong></div>
          <div><span style="color: var(--muted);">OCR Confidence:</span> <strong>${ocrConfPct}%</strong></div>
          <div><span style="color: var(--muted);">Detector Conf:</span> <strong>${detConfPct}%</strong></div>
        </div>
      `;

      document.getElementById('modalReviewControls').innerHTML = `
        <div style="font-size: 12px; font-weight: 700; color: #cbd5e1;">Review Assessment:</div>
        <div class="action-btn-row">
          <button class="act-btn correct ${st === 'correct' ? 'selected' : ''}" style="padding: 10px;" onclick="setReviewStatus(${idx}, 'correct')">✅ Read Correctly [1]</button>
          <button class="act-btn incorrect ${st === 'incorrect' ? 'selected' : ''}" style="padding: 10px;" onclick="setReviewStatus(${idx}, 'incorrect')">❌ Incorrect Reading [2]</button>
          <button class="act-btn blurry ${st === 'blurry' ? 'selected' : ''}" style="padding: 10px;" onclick="setReviewStatus(${idx}, 'blurry')">🌫️ Too Blurry / Illegible [3]</button>
        </div>
        <div class="actual-input-wrap" style="margin-top: 6px;">
          <span class="actual-input-label">Actual Text on Plate (Type what is actually written):</span>
          <input type="text" id="modalActualInput" class="actual-input" style="font-size: 16px; padding: 10px;" placeholder="e.g. LEB 1234" value="${rev.actual || ''}" oninput="setActualText(${idx}, this.value)">
        </div>
      `;
    }

    function nextPlate() {
      if (filteredIndices.length === 0) return;
      const currPos = filteredIndices.indexOf(currentModalIndex);
      const nextPos = (currPos + 1) % filteredIndices.length;
      openModal(filteredIndices[nextPos]);
    }

    function prevPlate() {
      if (filteredIndices.length === 0) return;
      const currPos = filteredIndices.indexOf(currentModalIndex);
      const prevPos = (currPos - 1 + filteredIndices.length) % filteredIndices.length;
      openModal(filteredIndices[prevPos]);
    }

    // Keyboard Shortcuts
    document.addEventListener('keydown', (e) => {
      if (document.getElementById('modal').classList.contains('active')) {
        if (e.target.tagName === 'INPUT') return; // don't override while typing in input
        if (e.key === 'ArrowRight') nextPlate();
        else if (e.key === 'ArrowLeft') prevPlate();
        else if (e.key === 'Escape') closeModal();
        else if (e.key === '1' || e.key.toLowerCase() === 'c') { setReviewStatus(currentModalIndex, 'correct'); nextPlate(); }
        else if (e.key === '2' || e.key.toLowerCase() === 'i') {
          setReviewStatus(currentModalIndex, 'incorrect');
          document.getElementById('modalActualInput')?.focus();
        }
        else if (e.key === '3' || e.key.toLowerCase() === 'b') { setReviewStatus(currentModalIndex, 'blurry'); nextPlate(); }
      }
    });

    // Export Review CSV
    function exportReviewCSV() {
      const headers = ['vehicle_id', 'category', 'crop_filename', 'det_conf', 'ocr_conf', 'raw_text', 'clean_text', 'review_status', 'actual_plate_text', 'is_correct', 'is_blurry'];
      const csvRows = [headers.join(',')];

      data.forEach(r => {
        const rev = getReview(r);
        const st = rev.status || 'unreviewed';
        const actual = (rev.actual || '').replace(/"/g, '""');
        const isCorrect = st === 'correct' ? 'True' : (st ? 'False' : '');
        const isBlurry = st === 'blurry' ? 'True' : 'False';

        const row = [
          r.vehicle_id,
          r.category,
          r.crop_filename,
          r.det_conf,
          r.ocr_conf,
          `"${(r.raw_text || '').replace(/"/g, '""')}"`,
          `"${(r.clean_text || '').replace(/"/g, '""')}"`,
          st,
          `"${actual}"`,
          isCorrect,
          isBlurry
        ];
        csvRows.push(row.join(','));
      });

      const blob = new Blob([csvRows.join('\\n')], { type: 'text/csv;charset=utf-8;' });
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = url;
      link.setAttribute('download', 'license_plate_manual_review_' + new Date().toISOString().slice(0,10) + '.csv');
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
    }

    // Import Review CSV
    function importReviewCSV(event) {
      const file = event.target.files[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = function(e) {
        const text = e.target.result;
        const lines = text.split('\\n');
        if (lines.length < 2) return;
        const headers = lines[0].split(',').map(h => h.trim());
        const cropIdx = headers.indexOf('crop_filename');
        const stIdx = headers.indexOf('review_status');
        const actualIdx = headers.indexOf('actual_plate_text');

        let count = 0;
        for (let i = 1; i < lines.length; i++) {
          const line = lines[i].trim();
          if (!line) continue;
          // Simple CSV parse
          const parts = line.split(',');
          if (parts.length >= headers.length) {
            const crop = parts[cropIdx]?.replace(/"/g, '').trim();
            const st = parts[stIdx]?.replace(/"/g, '').trim();
            const actual = parts[actualIdx]?.replace(/"/g, '').trim();
            if (crop && (st || actual)) {
              reviews[crop] = { status: st, actual: actual };
              count++;
            }
          }
        }
        saveReviews();
        applyFilters();
        alert('Imported ' + count + ' reviews successfully!');
      };
      reader.readAsText(file);
    }

    updateKPIs();
    applyFilters();
  </script>
</body>
</html>
"""
    
    with open(HTML_PATH, "w", encoding="utf-8") as f:
        f.write(html_template)
    print(f"🎉 Generated License Plate Review Visualizer: {HTML_PATH}")


def update_model_review_hub(records):
    """Adds or updates the License Plate tab/card in Model Review Hub."""
    if not os.path.exists(HUB_HTML_PATH):
        return

    with open(HUB_HTML_PATH, "r", encoding="utf-8") as f:
        content = f.read()

    total = len(records)
    readable = sum(1 for r in records if r["is_readable"])
    read_rate = (readable / max(1, total)) * 100

    # Ensure URL entry in URLS map
    if "plate: 'license_plate_visualizer.html'" not in content:
        content = content.replace(
            "rickshaw_raw: 'rickshaw_raw_visualizer.html'",
            "rickshaw_raw: 'rickshaw_raw_visualizer.html',\n        plate: 'license_plate_visualizer.html'"
        )

    # Ensure tab button exists
    if "tab-plate" not in content:
        content = content.replace(
            '<button class="tab-btn" id="tab-rickshaw_raw" onclick="switchViewer(\'rickshaw_raw\')">🛺 Raw Rickshaws (Clean)</button>',
            '<button class="tab-btn" id="tab-rickshaw_raw" onclick="switchViewer(\'rickshaw_raw\')">🛺 Raw Rickshaws (Clean)</button>\n          <button class="tab-btn" id="tab-plate" onclick="switchViewer(\'plate\')">🪪 License Plates & OCR</button>'
        )

    with open(HUB_HTML_PATH, "w", encoding="utf-8") as f:
        f.write(content)
    print("Updated model_review_hub.html with License Plate visualizer navigation.")


# =====================================================================
# 🚀 MAIN PIPELINE
# =====================================================================
def main():
    if "--from-csv" in sys.argv or "--review-only" in sys.argv or "--regenerate-html" in sys.argv:
        print(f"Loading existing OCR records from {CSV_PATH}...")
        df = pd.read_csv(CSV_PATH).fillna("")
        records = df.to_dict(orient="records")
        generate_html_visualizer(records)
        update_model_review_hub(records)
        print("✅ License plate review visualizer regenerated from CSV successfully!")
        return
    print("============================================================")
    print("Starting License Plate Extraction & OCR Pipeline")
    print("============================================================")

    print(f"Loading Plate Detector ({PLATE_MODEL_PATH})...")
    plate_detector = YOLO(PLATE_MODEL_PATH)

    print("Initializing PaddleOCR...")
    try:
        ocr_engine = PaddleOCR(lang='en', show_log=False)
    except Exception:
        ocr_engine = PaddleOCR(lang='en')

    records = []
    total_processed = 0

    # 1. Process Cars and Bikes from cropped_photos
    categories = ["Cars", "Bikes_Motorcycles"]
    for cat in categories:
        cat_dir = os.path.join(CROPPED_PHOTOS_DIR, cat)
        if not os.path.exists(cat_dir):
            continue

        vehicle_ids = sorted(os.listdir(cat_dir))
        print(f"\nScanning Category: {cat} ({len(vehicle_ids)} vehicle folders)...")

        for vid in vehicle_ids:
            v_dir = os.path.join(cat_dir, vid)
            if not os.path.isdir(v_dir):
                continue

            images = [
                os.path.join(v_dir, f) for f in os.listdir(v_dir)
                if f.lower().endswith(('.jpg', '.jpeg', '.png')) and "plate" not in f.lower()
            ]

            if not images:
                continue

            # Check up to 3 candidate images per vehicle
            best_conf = -1.0
            best_crop = None
            best_box = None

            for img_path in images[:3]:
                img = cv2.imread(img_path)
                if img is None:
                    continue
                h, w = img.shape[:2]

                res = plate_detector.predict(img, conf=CONFIDENCE_THRESHOLD, verbose=False)
                if not res or len(res[0].boxes) == 0:
                    continue

                for box in res[0].boxes:
                    conf = float(box.conf[0])
                    xyxy = box.xyxy[0].tolist()
                    if conf > best_conf:
                        best_conf = conf
                        x1, y1, x2, y2 = map(int, xyxy)
                        # 6px padding
                        x1, y1 = max(0, x1 - 6), max(0, y1 - 6)
                        x2, y2 = min(w, x2 + 6), min(h, y2 + 6)
                        best_crop = img[y1:y2, x1:x2].copy()
                        best_box = (x1, y1, x2, y2)

            if best_crop is not None and best_crop.size > 0:
                crop_fname = f"{cat}_{vid}_plate.jpg"
                crop_path = os.path.join(PLATE_CROPS_DIR, crop_fname)
                cv2.imwrite(crop_path, best_crop)

                raw_text, clean_text, ocr_conf, is_readable = run_ocr(ocr_engine, best_crop)

                records.append({
                    "vehicle_id": vid,
                    "category": cat,
                    "crop_filename": crop_fname,
                    "rel_path": f"license_plates/crops/{crop_fname}",
                    "det_conf": round(best_conf, 3),
                    "ocr_conf": round(ocr_conf, 3),
                    "raw_text": raw_text,
                    "clean_text": clean_text,
                    "is_readable": bool(is_readable)
                })

            total_processed += 1
            if total_processed % 100 == 0:
                print(f"  Processed {total_processed} vehicles... Found {len(records)} plates so far.")

    # 2. Process Clean Rickshaw Crops
    if os.path.exists(RICKSHAW_CROPS_DIR):
        rickshaw_images = sorted([
            os.path.join(RICKSHAW_CROPS_DIR, f) for f in os.listdir(RICKSHAW_CROPS_DIR)
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))
        ])
        print(f"\nScanning Rickshaws ({len(rickshaw_images)} clean crops)...")

        for r_path in rickshaw_images:
            img = cv2.imread(r_path)
            if img is None:
                continue
            h, w = img.shape[:2]
            fname = os.path.basename(r_path)

            res = plate_detector.predict(img, conf=CONFIDENCE_THRESHOLD, verbose=False)
            if not res or len(res[0].boxes) == 0:
                continue

            # Pick highest confidence plate
            best_box = res[0].boxes[0]
            conf = float(best_box.conf[0])
            x1, y1, x2, y2 = map(int, best_box.xyxy[0].tolist())
            x1, y1 = max(0, x1 - 6), max(0, y1 - 6)
            x2, y2 = min(w, x2 + 6), min(h, y2 + 6)
            crop = img[y1:y2, x1:x2].copy()

            if crop.size > 0:
                crop_fname = f"Rickshaws_{os.path.splitext(fname)[0]}_plate.jpg"
                crop_path = os.path.join(PLATE_CROPS_DIR, crop_fname)
                cv2.imwrite(crop_path, crop)

                raw_text, clean_text, ocr_conf, is_readable = run_ocr(ocr_engine, crop)

                records.append({
                    "vehicle_id": fname.split("_")[2] if len(fname.split("_")) > 2 else fname,
                    "category": "Rickshaws",
                    "crop_filename": crop_fname,
                    "rel_path": f"license_plates/crops/{crop_fname}",
                    "det_conf": round(conf, 3),
                    "ocr_conf": round(ocr_conf, 3),
                    "raw_text": raw_text,
                    "clean_text": clean_text,
                    "is_readable": bool(is_readable)
                })

    print(f"\nTotal Plates Extracted: {len(records)}")

    # Save CSV
    df = pd.DataFrame(records)
    df.to_csv(CSV_PATH, index=False)
    print(f"📊 Saved Plate OCR CSV to: {CSV_PATH}")

    # Build Visualizer HTML
    generate_html_visualizer(records)
    update_model_review_hub(records)

    print("\n============================================================")
    print("✅ LICENSE PLATE OCR AUDIT COMPLETE")
    print(f"Total Plates: {len(records)}")
    readable_cnt = sum(1 for r in records if r['is_readable'])
    print(f"Readable Plates: {readable_cnt} ({(readable_cnt/max(1, len(records)))*100:.1f}%)")
    print("============================================================")


if __name__ == "__main__":
    main()
