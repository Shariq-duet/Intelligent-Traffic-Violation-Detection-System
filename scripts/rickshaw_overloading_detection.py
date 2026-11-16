"""
Rickshaw Overloading & Cabin Spatial Violation Detection System
---------------------------------------------------------------
Features:
1. Evaluates Rickshaw crops in output/cropped_photos/Rickshaws/
2. Enhances interior cabin visibility using CLAHE (Contrast-Limited Adaptive Histogram Equalization)
   to penetrate tinted windows, acrylic door panels, and deep canopy shadows.
3. Detects bodies, torsos, and arms using YOLO (without dropping confidence indiscriminately).
4. Evaluates Cabin Spatial Placement & Traffic Violations:
   - FRONT_COCKPIT_OVERCROWDING: > 1 person in the front driver section (passenger seated beside driver).
   - FOOTBOARD_HANGING_HAZARD: Passenger protruding outside the protective perimeter or on footboard.
   - GROSS_OVERLOADED: Total occupants >= 5 (or customizable via --overload-threshold).
   - FULL_CAPACITY: Exactly 4 persons (1 driver + 3 rear passengers).
   - NORMAL_OCCUPANCY: 2 - 3 persons (legally compliant).
   - DRIVER_ONLY: 1 person (solo driver).
   - UNOCCUPIED: 0 persons detected.
5. Generates rich annotated bounding box images with color-coded violation banners.
6. Exports comprehensive CSV log: output/rickshaw_overloading_results.csv
7. Generates modern, interactive HTML audit tool: output/rickshaw_overloading_visualizer.html
   with real-time filtering, violation tabs, remark caching, and CSV/JSON export.
"""

import os
import sys
import json
import csv
import argparse
import re
import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

# Fix Windows console encoding for Unicode/emojis
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.normpath(os.path.join(SCRIPT_DIR, ".."))

DEFAULT_MODEL_PATH = os.path.join(PROJECT_ROOT, "Models", "yolov8m.pt")
DEFAULT_CROPS_DIR = os.path.join(PROJECT_ROOT, "output", "cropped_photos", "Rickshaws")
DEFAULT_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output", "rickshaw_overloading_results")
DEFAULT_CSV_PATH = os.path.join(PROJECT_ROOT, "output", "rickshaw_overloading_results.csv")
DEFAULT_HTML_PATH = os.path.join(PROJECT_ROOT, "output", "rickshaw_overloading_visualizer.html")

PERSON_CLASS = 0  # COCO Class 0 = Person


def apply_cabin_contrast_enhancement(img):
    """
    Apply CLAHE on Luminance channel to penetrate dark canopy shadows,
    tinted glass, and mesh doors, revealing torsos, arms, and clothing.
    """
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.8, tileGridSize=(8, 8))
    enhanced_l = clahe.apply(l_channel)
    enhanced_lab = cv2.merge((enhanced_l, a_channel, b_channel))
    return cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)


def deduplicate_and_filter_occupants(raw_detections, crop_w, crop_h):
    """
    Filter phantom road textures and deduplicate overlapping body/torso/limb parts.
    """
    valid = []
    for d in raw_detections:
        x1, y1, x2, y2, conf = d
        bw = x2 - x1
        bh = y2 - y1

        # Reject boxes lying exclusively on the road below the chassis/floor
        if y1 > 0.80 * crop_h:
            continue
        # Reject background slivers entering from the top crop boundary
        if y2 < 0.12 * crop_h and bh < 60:
            continue
        # Reject tiny false-positive noise
        if bw < 18 or bh < 22:
            continue

        valid.append(d)

    # Sort descending by confidence
    valid.sort(key=lambda d: d[4], reverse=True)
    kept = []

    for d in valid:
        x1, y1, x2, y2, conf = d
        bw, bh = x2 - x1, y2 - y1
        area = bw * bh
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        is_dup = False

        for k in kept:
            kx1, ky1, kx2, ky2, kconf = k
            kbw, kbh = kx2 - kx1, ky2 - ky1
            karea = kbw * kbh
            kcx = (kx1 + kx2) / 2.0

            # 1. Standard IoU Check
            ix1, iy1 = max(x1, kx1), max(y1, ky1)
            ix2, iy2 = min(x2, kx2), min(y2, ky2)
            if ix2 > ix1 and iy2 > iy1:
                inter = (ix2 - ix1) * (iy2 - iy1)
                union = area + karea - inter
                iou = inter / union if union > 0 else 0
                if iou > 0.45:
                    is_dup = True
                    break

                # 2. Containment (e.g. arm or partial torso inside full body)
                smaller_area = min(area, karea)
                if smaller_area > 0 and (inter / smaller_area) > 0.58:
                    is_dup = True
                    break

            # 3. Column Alignment (nearly identical horizontal center)
            if abs(cx - kcx) < 25:
                v_inter = max(0, min(y2, ky2) - max(y1, ky1))
                v_union = max(y2, ky2) - min(y1, ky1)
                v_overlap = v_inter / v_union if v_union > 0 else 0
                if v_overlap > 0.50:
                    is_dup = True
                    break

        if not is_dup:
            kept.append(d)

    # Sort left to right
    kept.sort(key=lambda d: d[0])
    return kept


def analyze_cabin_spatial_violations(detections, crop_w, crop_h, filename):
    """
    Spatial Cabin Analysis:
    1. Distinguishes Front Cockpit (Driver) vs Rear Cabin (Passengers)
    2. Flags FRONT_COCKPIT_OVERCROWDING if >1 person is in front
    3. Flags FOOTBOARD_HANGING_HAZARD if person protrudes outside vehicle threshold
    """
    direction = "right"
    if "left" in filename.lower():
        direction = "left"

    front_persons = 0
    rear_persons = 0
    hanging_persons = 0
    classified_dets = []

    for d in detections:
        x1, y1, x2, y2, conf = d
        cx = (x1 + x2) / 2.0
        rel_cx = cx / max(1, crop_w)
        rel_y2 = y2 / max(1, crop_h)

        # Check for hanging / footboard posture (lower body dangling near threshold)
        is_hanging = False
        if rel_y2 > 0.74 and (rel_cx < 0.15 or rel_cx > 0.85):
            is_hanging = True
            hanging_persons += 1

        # Determine Front vs Rear zone based on movement direction
        if direction == "right":
            # For right-moving rickshaws, front cockpit is on the right (rel_cx > 0.55)
            is_front = (rel_cx > 0.55)
        else:
            # For left-moving rickshaws, front cockpit is on the left (rel_cx < 0.45)
            is_front = (rel_cx < 0.45)

        if is_front:
            front_persons += 1
            zone = "Front Cockpit"
        else:
            rear_persons += 1
            zone = "Rear Cabin"

        classified_dets.append({
            "box": [x1, y1, x2, y2],
            "conf": conf,
            "zone": zone,
            "is_hanging": is_hanging,
        })

    # Violation determination
    violations = []
    if front_persons > 1:
        violations.append("FRONT_COCKPIT_OVERCROWDING")
    if hanging_persons > 0:
        violations.append("FOOTBOARD_HANGING_HAZARD")
    if len(detections) >= 5:
        violations.append("GROSS_OVERLOADED")

    return classified_dets, front_persons, rear_persons, hanging_persons, violations


def draw_occupant_annotations(img, classified_dets, violations, total_count, overload_threshold=5):
    """Draw colorful bounding boxes and top summary banner with spatial violation tags."""
    annotated = img.copy()
    h, w = annotated.shape[:2]

    # Color scheme
    colors = {
        "Front Cockpit": (0, 255, 0),      # Emerald Green for Driver
        "Rear Cabin": (255, 170, 0),       # Cyan / Sky Blue for Passengers
        "Violation": (0, 0, 255),          # Red for Illegal Cockpit / Hanging
    }

    for idx, d in enumerate(classified_dets):
        x1, y1, x2, y2 = d["box"]
        conf = d["conf"]
        zone = d["zone"]
        is_hanging = d["is_hanging"]

        is_front_violation = (zone == "Front Cockpit" and "FRONT_COCKPIT_OVERCROWDING" in violations)
        if is_front_violation or is_hanging:
            color = colors["Violation"]
            tag = "ILLEGAL PAX" if is_front_violation else "HANGING"
        else:
            color = colors.get(zone, (0, 215, 255))
            tag = "Driver" if (zone == "Front Cockpit" and idx == 0) else f"Pax #{idx}"

        label = f"{tag} ({conf*100:.0f}%)"
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(annotated, (x1, max(0, y1 - 24)), (x1 + tw + 10, y1), color, -1)
        cv2.putText(
            annotated,
            label,
            (x1 + 5, max(17, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )

    # Top Status Banner overlay
    banner_h = 44
    if "FRONT_COCKPIT_OVERCROWDING" in violations:
        banner_bg = (0, 0, 220)
        text = f"🚨 ILLEGAL FRONT-SEAT OVERCROWDING ({total_count} OCCUPANTS)"
    elif "FOOTBOARD_HANGING_HAZARD" in violations:
        banner_bg = (0, 0, 220)
        text = f"🚨 FOOTBOARD / HANGING PASSENGER HAZARD ({total_count} OCCUPANTS)"
    elif "GROSS_OVERLOADED" in violations:
        banner_bg = (0, 0, 220)
        text = f"🚨 GROSS OVERLOADING ({total_count} PERSONS DETECTED)"
    elif total_count == 4:
        banner_bg = (0, 140, 230)
        text = f"⚡ FULL CAPACITY (4 PERSONS: 1 DRIVER + 3 PAX)"
    elif total_count in (2, 3):
        banner_bg = (20, 140, 40)
        text = f"✅ NORMAL OCCUPANCY ({total_count} PERSONS)"
    elif total_count == 1:
        banner_bg = (180, 100, 20)
        text = f"👤 DRIVER ONLY (1 PERSON)"
    else:
        banner_bg = (60, 60, 65)
        text = "UNOCCUPIED / NO PERSON DETECTED"

    cv2.rectangle(annotated, (0, 0), (w, banner_h), banner_bg, -1)
    cv2.putText(
        annotated,
        text,
        (14, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    return annotated


def generate_html_visualizer(results_data, html_path, overload_threshold=5):
    """Generate modern, interactive HTML audit visualizer with dedicated Spatial Violation filters."""
    total_crops = len(results_data)
    unique_rickshaws = len(set(r["vehicle_id"] for r in results_data))

    front_overcrowd_count = sum(1 for r in results_data if "FRONT_COCKPIT_OVERCROWDING" in r["violations"])
    hanging_count = sum(1 for r in results_data if "FOOTBOARD_HANGING_HAZARD" in r["violations"])
    gross_overload_count = sum(1 for r in results_data if "GROSS_OVERLOADED" in r["violations"])
    total_violations = sum(1 for r in results_data if len(r["violations"]) > 0)

    full_count = sum(1 for r in results_data if r["person_count"] == 4 and len(r["violations"]) == 0)
    normal_count = sum(1 for r in results_data if r["person_count"] in (2, 3) and len(r["violations"]) == 0)
    driver_only_count = sum(1 for r in results_data if r["person_count"] == 1 and len(r["violations"]) == 0)
    zero_count = sum(1 for r in results_data if r["person_count"] == 0)

    json_data = json.dumps(results_data)

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Rickshaw Overloading & Cabin Spatial Audit</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap" rel="stylesheet">
  <style>
    :root {{
      --bg-primary: #0a0e17;
      --bg-card: rgba(18, 24, 38, 0.78);
      --bg-card-hover: rgba(28, 38, 60, 0.92);
      --border-color: rgba(255, 255, 255, 0.08);
      --border-highlight: rgba(245, 158, 11, 0.35);
      --text-main: #f1f5f9;
      --text-muted: #94a3b8;
      --danger: #ef4444;
      --danger-glow: rgba(239, 68, 68, 0.3);
      --warning: #f59e0b;
      --warning-glow: rgba(245, 158, 11, 0.3);
      --success: #10b981;
      --info: #3b82f6;
    }}

    * {{
      box-sizing: border-box;
      margin: 0;
      padding: 0;
    }}

    body {{
      font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
      background: radial-gradient(circle at 50% 0%, #1c1c38 0%, var(--bg-primary) 70%);
      color: var(--text-main);
      min-height: 100vh;
      padding: 24px 32px;
      line-height: 1.5;
    }}

    .header {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 20px;
      padding: 24px 28px;
      background: var(--bg-card);
      backdrop-filter: blur(16px);
      border: 1px solid var(--border-color);
      border-radius: 20px;
      margin-bottom: 24px;
      box-shadow: 0 10px 30px rgba(0,0,0,0.45);
    }}

    .header-title {{
      display: flex;
      align-items: center;
      gap: 18px;
    }}

    .header-badge {{
      background: linear-gradient(135deg, #f59e0b, #ef4444);
      width: 56px;
      height: 56px;
      border-radius: 16px;
      display: flex;
      align-items: center;
      justify-content: center;
      font-size: 30px;
      box-shadow: 0 0 24px rgba(245, 158, 11, 0.45);
    }}

    .header h1 {{
      font-size: 25px;
      font-weight: 800;
      letter-spacing: -0.5px;
      background: linear-gradient(to right, #ffffff, #fef08a, #cbd5e1);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
    }}

    .header p {{
      color: var(--text-muted);
      font-size: 14px;
      margin-top: 3px;
    }}

    .header-actions {{
      display: flex;
      gap: 12px;
      flex-wrap: wrap;
    }}

    .btn {{
      padding: 10px 18px;
      border-radius: 10px;
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      gap: 8px;
      transition: all 0.2s ease;
      border: 1px solid transparent;
      outline: none;
    }}

    .btn-primary {{
      background: linear-gradient(135deg, #f59e0b, #d97706);
      color: #000;
      font-weight: 700;
      box-shadow: 0 4px 14px rgba(245, 158, 11, 0.35);
    }}
    .btn-primary:hover {{
      background: linear-gradient(135deg, #fbbf24, #f59e0b);
      transform: translateY(-1px);
    }}

    .btn-secondary {{
      background: rgba(255, 255, 255, 0.06);
      color: var(--text-main);
      border-color: var(--border-color);
    }}
    .btn-secondary:hover {{
      background: rgba(255, 255, 255, 0.12);
    }}

    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
      gap: 16px;
      margin-bottom: 24px;
    }}

    .kpi-card {{
      background: var(--bg-card);
      backdrop-filter: blur(12px);
      border: 1px solid var(--border-color);
      border-radius: 16px;
      padding: 18px 20px;
      display: flex;
      flex-direction: column;
      position: relative;
      overflow: hidden;
      transition: transform 0.2s, border-color 0.2s;
    }}

    .kpi-card:hover {{
      transform: translateY(-2px);
      border-color: var(--border-highlight);
    }}

    .kpi-card::after {{
      content: '';
      position: absolute;
      top: 0;
      left: 0;
      right: 0;
      height: 3px;
    }}
    .kpi-card.violations::after {{ background: linear-gradient(90deg, #ef4444, #dc2626); }}
    .kpi-card.front::after {{ background: linear-gradient(90deg, #f43f5e, #e11d48); }}
    .kpi-card.full::after {{ background: linear-gradient(90deg, #f59e0b, #d97706); }}
    .kpi-card.normal::after {{ background: linear-gradient(90deg, #10b981, #059669); }}
    .kpi-card.total::after {{ background: linear-gradient(90deg, #8b5cf6, #6366f1); }}

    .kpi-label {{
      font-size: 11px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.5px;
      color: var(--text-muted);
      margin-bottom: 8px;
    }}

    .kpi-val {{
      font-size: 28px;
      font-weight: 800;
      font-family: 'JetBrains Mono', monospace;
      color: var(--text-main);
    }}
    .kpi-val.danger {{ color: #ef4444; text-shadow: 0 0 16px var(--danger-glow); }}
    .kpi-val.warning {{ color: #f59e0b; text-shadow: 0 0 16px var(--warning-glow); }}
    .kpi-val.success {{ color: #10b981; }}
    .kpi-val.info {{ color: #3b82f6; }}

    .guide-banner {{
      background: rgba(255, 255, 255, 0.03);
      border: 1px solid var(--border-color);
      border-radius: 14px;
      padding: 14px 20px;
      margin-bottom: 24px;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 16px;
      font-size: 13px;
    }}

    .guide-title {{
      font-weight: 700;
      color: #fef08a;
      display: flex;
      align-items: center;
      gap: 6px;
    }}

    .guide-chips {{
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      flex: 1;
    }}

    .guide-chip {{
      padding: 4px 10px;
      border-radius: 6px;
      background: rgba(255, 255, 255, 0.05);
      border: 1px solid rgba(255, 255, 255, 0.08);
      display: inline-flex;
      align-items: center;
      gap: 6px;
      color: #cbd5e1;
    }}

    .controls-bar {{
      background: var(--bg-card);
      border: 1px solid var(--border-color);
      border-radius: 16px;
      padding: 16px 20px;
      margin-bottom: 24px;
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 16px;
    }}

    .filter-tabs {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }}

    .tab-btn {{
      padding: 8px 16px;
      border-radius: 8px;
      background: rgba(255, 255, 255, 0.04);
      color: var(--text-muted);
      border: 1px solid var(--border-color);
      cursor: pointer;
      font-size: 13px;
      font-weight: 600;
      transition: all 0.2s;
    }}

    .tab-btn:hover {{
      background: rgba(255, 255, 255, 0.1);
      color: var(--text-main);
    }}

    .tab-btn.active {{
      background: #f59e0b;
      color: #000;
      border-color: #fbbf24;
      box-shadow: 0 0 14px rgba(245, 158, 11, 0.4);
    }}

    .tab-btn.active.violation {{
      background: #ef4444;
      color: white;
      border-color: #f87171;
      box-shadow: 0 0 14px rgba(239, 68, 68, 0.5);
    }}

    .search-inputs {{
      display: flex;
      gap: 10px;
      flex: 1;
      max-width: 440px;
    }}

    .search-box {{
      width: 100%;
      background: rgba(0, 0, 0, 0.35);
      border: 1px solid var(--border-color);
      border-radius: 8px;
      padding: 8px 14px;
      color: white;
      font-size: 13px;
      outline: none;
      transition: border-color 0.2s;
    }}
    .search-box:focus {{
      border-color: #f59e0b;
    }}

    .select-box {{
      background: rgba(0, 0, 0, 0.35);
      border: 1px solid var(--border-color);
      border-radius: 8px;
      padding: 8px 12px;
      color: white;
      font-size: 13px;
      outline: none;
      cursor: pointer;
    }}

    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(360px, 1fr));
      gap: 20px;
    }}

    .card {{
      background: var(--bg-card);
      border: 1px solid var(--border-color);
      border-radius: 16px;
      overflow: hidden;
      display: flex;
      flex-direction: column;
      transition: transform 0.2s, border-color 0.2s, box-shadow 0.2s;
      position: relative;
    }}

    .card:hover {{
      transform: translateY(-4px);
      border-color: var(--border-highlight);
      box-shadow: 0 12px 28px rgba(0,0,0,0.45);
    }}

    .card.is-violation {{
      border-color: rgba(239, 68, 68, 0.5);
      background: linear-gradient(180deg, rgba(239, 68, 68, 0.08) 0%, var(--bg-card) 45%);
    }}

    .card-img-wrap {{
      position: relative;
      width: 100%;
      height: 270px;
      background: #000;
      overflow: hidden;
      cursor: zoom-in;
    }}

    .card-img {{
      width: 100%;
      height: 100%;
      object-fit: contain;
      transition: transform 0.3s ease;
    }}

    .card-img-wrap:hover .card-img {{
      transform: scale(1.03);
    }}

    .card-badge {{
      position: absolute;
      top: 12px;
      right: 12px;
      padding: 6px 12px;
      border-radius: 8px;
      font-size: 11px;
      font-weight: 700;
      backdrop-filter: blur(8px);
      text-transform: uppercase;
      letter-spacing: 0.5px;
      display: flex;
      align-items: center;
      gap: 6px;
      box-shadow: 0 4px 10px rgba(0,0,0,0.5);
    }}

    .badge-violation {{
      background: rgba(239, 68, 68, 0.92);
      color: white;
      border: 1px solid #fca5a5;
      animation: pulseGlow 2s infinite;
    }}

    @keyframes pulseGlow {{
      0%, 100% {{ box-shadow: 0 0 10px rgba(239, 68, 68, 0.6); }}
      50% {{ box-shadow: 0 0 22px rgba(239, 68, 68, 0.95); }}
    }}

    .badge-full {{
      background: rgba(245, 158, 11, 0.9);
      color: #000;
      border: 1px solid #fef08a;
    }}

    .badge-normal {{
      background: rgba(16, 185, 129, 0.88);
      color: white;
      border: 1px solid #6ee7b7;
    }}

    .badge-driver {{
      background: rgba(59, 130, 246, 0.88);
      color: white;
      border: 1px solid #93c5fd;
    }}

    .badge-zero {{
      background: rgba(100, 116, 139, 0.85);
      color: white;
    }}

    .card-body {{
      padding: 16px;
      display: flex;
      flex-direction: column;
      gap: 12px;
      flex: 1;
    }}

    .card-meta {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 13px;
    }}

    .meta-id {{
      font-weight: 700;
      color: #fef08a;
      font-family: 'JetBrains Mono', monospace;
      background: rgba(255, 255, 255, 0.06);
      padding: 3px 8px;
      border-radius: 6px;
    }}

    .meta-file {{
      color: var(--text-muted);
      font-family: 'JetBrains Mono', monospace;
      font-size: 11px;
      max-width: 180px;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }}

    .detections-pills {{
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
    }}

    .det-pill {{
      font-size: 11px;
      font-family: 'JetBrains Mono', monospace;
      padding: 3px 8px;
      border-radius: 4px;
      background: rgba(255, 255, 255, 0.05);
      border: 1px solid rgba(255, 255, 255, 0.08);
      color: #94a3b8;
    }}
    .det-pill.danger {{
      background: rgba(239, 68, 68, 0.2);
      border-color: #ef4444;
      color: #fca5a5;
    }}

    .review-section {{
      background: rgba(0, 0, 0, 0.25);
      border: 1px solid rgba(255, 255, 255, 0.05);
      border-radius: 10px;
      padding: 12px;
      display: flex;
      flex-direction: column;
      gap: 10px;
      margin-top: auto;
    }}

    .review-label {{
      font-size: 11px;
      font-weight: 700;
      color: var(--text-muted);
      text-transform: uppercase;
      letter-spacing: 0.5px;
      display: flex;
      justify-content: space-between;
    }}

    .status-indicator {{
      font-size: 11px;
      color: var(--success);
      font-weight: 500;
      display: none;
    }}

    .rating-chips {{
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
    }}

    .rate-btn {{
      padding: 4px 10px;
      border-radius: 6px;
      font-size: 11px;
      font-weight: 600;
      cursor: pointer;
      background: rgba(255, 255, 255, 0.04);
      border: 1px solid rgba(255, 255, 255, 0.1);
      color: var(--text-muted);
      transition: all 0.15s;
    }}

    .rate-btn:hover {{
      background: rgba(255, 255, 255, 0.12);
      color: white;
    }}

    .rate-btn.selected-accurate {{
      background: rgba(16, 185, 129, 0.2);
      border-color: #10b981;
      color: #34d399;
    }}
    .rate-btn.selected-over {{
      background: rgba(245, 158, 11, 0.2);
      border-color: #f59e0b;
      color: #fbbf24;
    }}
    .rate-btn.selected-under {{
      background: rgba(239, 68, 68, 0.2);
      border-color: #ef4444;
      color: #f87171;
    }}
    .rate-btn.selected-bleed {{
      background: rgba(139, 92, 246, 0.2);
      border-color: #8b5cf6;
      color: #a78bfa;
    }}
    .rate-btn.selected-ambiguous {{
      background: rgba(100, 116, 139, 0.2);
      border-color: #64748b;
      color: #cbd5e1;
    }}

    .remark-input {{
      width: 100%;
      background: rgba(0, 0, 0, 0.4);
      border: 1px solid rgba(255, 255, 255, 0.1);
      border-radius: 6px;
      padding: 6px 10px;
      color: white;
      font-size: 12px;
      outline: none;
      transition: border-color 0.2s;
    }}
    .remark-input:focus {{
      border-color: #f59e0b;
    }}

    .modal {{
      display: none;
      position: fixed;
      inset: 0;
      background: rgba(0, 0, 0, 0.88);
      backdrop-filter: blur(8px);
      z-index: 9999;
      justify-content: center;
      align-items: center;
      padding: 24px;
    }}

    .modal.active {{ display: flex; }}

    .modal-content {{
      max-width: 90vw;
      max-height: 90vh;
      display: flex;
      flex-direction: column;
      align-items: center;
      gap: 16px;
    }}

    .modal-img {{
      max-width: 100%;
      max-height: 80vh;
      border-radius: 12px;
      box-shadow: 0 20px 50px rgba(0,0,0,0.85);
      border: 1px solid rgba(255, 255, 255, 0.15);
    }}

    .modal-close {{
      position: absolute;
      top: 24px;
      right: 32px;
      background: rgba(255, 255, 255, 0.1);
      border: 1px solid rgba(255, 255, 255, 0.2);
      color: white;
      font-size: 24px;
      width: 44px;
      height: 44px;
      border-radius: 50%;
      cursor: pointer;
      display: flex;
      align-items: center;
      justify-content: center;
    }}

    .empty-state {{
      grid-column: 1 / -1;
      text-align: center;
      padding: 60px;
      background: var(--bg-card);
      border-radius: 16px;
      color: var(--text-muted);
    }}
  </style>
</head>
<body>

  <header class="header">
    <div class="header-title">
      <div class="header-badge">🛺</div>
      <div>
        <h1>Rickshaw Overloading & Cabin Spatial Audit</h1>
        <p>CLAHE De-glare + Spatial Zoning across {total_crops} crops ({unique_rickshaws} unique Rickshaws)</p>
      </div>
    </div>
    <div class="header-actions">
      <button class="btn btn-secondary" onclick="exportAuditJSON()">📥 Export Audit JSON</button>
      <button class="btn btn-secondary" onclick="exportAuditCSV()">📊 Export CSV Report</button>
      <button class="btn btn-primary" onclick="window.scrollTo({{top: 0, behavior: 'smooth'}})">⬆️ Top</button>
    </div>
  </header>

  <section class="kpi-grid">
    <div class="kpi-card total">
      <span class="kpi-label">Total Rickshaw Crops</span>
      <span class="kpi-val">{total_crops}</span>
    </div>
    <div class="kpi-card total">
      <span class="kpi-label">Tracked Rickshaws</span>
      <span class="kpi-val">{unique_rickshaws}</span>
    </div>
    <div class="kpi-card violations">
      <span class="kpi-label">🚨 Total Violations</span>
      <span class="kpi-val danger">{total_violations}</span>
    </div>
    <div class="kpi-card front">
      <span class="kpi-label">⚠️ Front Cockpit Violations</span>
      <span class="kpi-val danger">{front_overcrowd_count}</span>
    </div>
    <div class="kpi-card full">
      <span class="kpi-label">⚡ Full Capacity (4 Pax)</span>
      <span class="kpi-val warning">{full_count}</span>
    </div>
    <div class="kpi-card normal">
      <span class="kpi-label">✅ Normal Load (2-3 Pax)</span>
      <span class="kpi-val success">{normal_count}</span>
    </div>
  </section>

  <div class="guide-banner">
    <span class="guide-title">📋 Spatial Violation Rules:</span>
    <div class="guide-chips">
      <span class="guide-chip"><strong>🚨 Front Cockpit:</strong> Legally for driver only. &gt;1 person beside steering handle = Illegal Challan.</span>
      <span class="guide-chip"><strong>🚨 Footboard Hazard:</strong> Passenger dangling outside threshold or standing on rear step.</span>
      <span class="guide-chip"><strong>⚡ Legal Capacity:</strong> 4 persons max (1 Driver + up to 3 rear passengers).</span>
      <span class="guide-chip"><strong>🔍 CLAHE Enhanced:</strong> Penetrates tinted acrylic and dark roofline shadows to expose torsos & arms.</span>
    </div>
  </div>

  <div class="controls-bar">
    <div class="filter-tabs">
      <button class="tab-btn active" onclick="setFilter('all', this)">All Crops ({total_crops})</button>
      <button class="tab-btn violation" onclick="setFilter('violations', this)">🚨 Any Violation ({total_violations})</button>
      <button class="tab-btn violation" onclick="setFilter('front', this)">⚠️ Front Overcrowded ({front_overcrowd_count})</button>
      <button class="tab-btn" onclick="setFilter('full', this)">⚡ Full (4 Pax) ({full_count})</button>
      <button class="tab-btn" onclick="setFilter('normal', this)">✅ Normal (2-3) ({normal_count})</button>
      <button class="tab-btn" onclick="setFilter('driver', this)">👤 Driver Only ({driver_only_count})</button>
      <button class="tab-btn" onclick="setFilter('zero', this)">❓ No Person ({zero_count})</button>
    </div>

    <div class="search-inputs">
      <select class="select-box" id="reviewFilter" onchange="applyFilters()">
        <option value="all">All Review Statuses</option>
        <option value="unreviewed">Unreviewed Only</option>
        <option value="Accurate">✅ Accurate</option>
        <option value="Over-count">⚠️ Over-count</option>
        <option value="Under-count">⚠️ Under-count</option>
        <option value="Neighbor Bleed">🔀 Neighbor Bleed</option>
        <option value="Ambiguous">❓ Ambiguous</option>
      </select>
      <input type="text" class="search-box" id="searchBox" placeholder="Search Rickshaw ID (e.g. 2, 14)..." oninput="applyFilters()">
    </div>
  </div>

  <main class="grid" id="cardsGrid"></main>

  <div class="modal" id="modal" onclick="closeModal()">
    <button class="modal-close" onclick="closeModal()">&times;</button>
    <div class="modal-content" onclick="event.stopPropagation()">
      <img id="modalImg" class="modal-img" src="" alt="Enlarged view">
      <div id="modalCaption" style="font-size: 14px; color: #cbd5e1; font-family: 'JetBrains Mono', monospace;"></div>
    </div>
  </div>

  <script>
    const DATA = {json_data};
    let currentFilter = 'all';

    const STORAGE_KEY = 'RICKSHAW_SPATIAL_AUDIT_RATINGS';
    let userRatings = JSON.parse(localStorage.getItem(STORAGE_KEY) || '{{}}');

    function saveUserRatings() {{
      localStorage.setItem(STORAGE_KEY, JSON.stringify(userRatings));
    }}

    function setRating(imgKey, ratingValue) {{
      if (!userRatings[imgKey]) userRatings[imgKey] = {{}};
      userRatings[imgKey].rating = ratingValue;
      userRatings[imgKey].updatedAt = new Date().toISOString();
      saveUserRatings();

      const card = document.getElementById('card-' + imgKey);
      if (card) {{
        card.querySelectorAll('.rate-btn').forEach(b => b.className = 'rate-btn');
        const activeBtn = card.querySelector(`[data-val="${{ratingValue}}"]`);
        if (activeBtn) {{
          if (ratingValue === 'Accurate') activeBtn.classList.add('selected-accurate');
          else if (ratingValue === 'Over-count') activeBtn.classList.add('selected-over');
          else if (ratingValue === 'Under-count') activeBtn.classList.add('selected-under');
          else if (ratingValue === 'Neighbor Bleed') activeBtn.classList.add('selected-bleed');
          else if (ratingValue === 'Ambiguous') activeBtn.classList.add('selected-ambiguous');
        }}
        const indicator = card.querySelector('.status-indicator');
        if (indicator) {{
          indicator.style.display = 'inline';
          indicator.textContent = '💾 Saved';
          setTimeout(() => {{ indicator.style.display = 'none'; }}, 1500);
        }}
      }}
    }}

    function saveRemark(imgKey, text) {{
      if (!userRatings[imgKey]) userRatings[imgKey] = {{}};
      userRatings[imgKey].remark = text;
      userRatings[imgKey].updatedAt = new Date().toISOString();
      saveUserRatings();

      const card = document.getElementById('card-' + imgKey);
      if (card) {{
        const indicator = card.querySelector('.status-indicator');
        if (indicator) {{
          indicator.style.display = 'inline';
          indicator.textContent = '💾 Remark Saved';
          setTimeout(() => {{ indicator.style.display = 'none'; }}, 1500);
        }}
      }}
    }}

    function setFilter(filterType, element) {{
      currentFilter = filterType;
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      element.classList.add('active');
      applyFilters();
    }}

    function applyFilters() {{
      const search = document.getElementById('searchBox').value.toLowerCase().trim();
      const reviewFilter = document.getElementById('reviewFilter').value;
      const grid = document.getElementById('cardsGrid');

      const filtered = DATA.filter(item => {{
        if (currentFilter === 'violations' && item.violations.length === 0) return false;
        if (currentFilter === 'front' && !item.violations.includes('FRONT_COCKPIT_OVERCROWDING')) return false;
        if (currentFilter === 'full' && (item.person_count !== 4 || item.violations.length > 0)) return false;
        if (currentFilter === 'normal' && (item.person_count < 2 || item.person_count > 3 || item.violations.length > 0)) return false;
        if (currentFilter === 'driver' && (item.person_count !== 1 || item.violations.length > 0)) return false;
        if (currentFilter === 'zero' && item.person_count !== 0) return false;

        if (search) {{
          const matchesId = item.vehicle_id.toString().toLowerCase().includes(search) || 
                            `id_${{item.vehicle_id}}`.includes(search);
          const matchesFile = item.filename.toLowerCase().includes(search);
          if (!matchesId && !matchesFile) return false;
        }}

        const key = item.key;
        const review = userRatings[key] || {{}};
        if (reviewFilter === 'unreviewed' && review.rating) return false;
        if (reviewFilter !== 'all' && reviewFilter !== 'unreviewed' && review.rating !== reviewFilter) return false;

        return true;
      }});

      if (filtered.length === 0) {{
        grid.innerHTML = '<div class="empty-state"><h3>No rickshaws found matching current filters</h3></div>';
        return;
      }}

      grid.innerHTML = filtered.map(item => {{
        const key = item.key;
        const review = userRatings[key] || {{}};
        const currentRating = review.rating || '';
        const currentRemark = review.remark || '';
        const isViolation = item.violations.length > 0;

        let badgeClass = 'badge-zero';
        let badgeText = '0 OCCUPANTS';
        if (item.violations.includes('FRONT_COCKPIT_OVERCROWDING')) {{
          badgeClass = 'badge-violation';
          badgeText = `🚨 FRONT OVERCROWDED (${{item.person_count}})`;
        }} else if (item.violations.includes('FOOTBOARD_HANGING_HAZARD')) {{
          badgeClass = 'badge-violation';
          badgeText = `🚨 FOOTBOARD HANGING (${{item.person_count}})`;
        }} else if (item.person_count >= {overload_threshold}) {{
          badgeClass = 'badge-violation';
          badgeText = `🚨 OVERLOADED (${{item.person_count}})`;
        }} else if (item.person_count === 4) {{
          badgeClass = 'badge-full';
          badgeText = `⚡ FULL (4 PAX)`;
        }} else if (item.person_count === 2 || item.person_count === 3) {{
          badgeClass = 'badge-normal';
          badgeText = `✅ NORMAL (${{item.person_count}})`;
        }} else if (item.person_count === 1) {{
          badgeClass = 'badge-driver';
          badgeText = `👤 DRIVER (1)`;
        }}

        const pills = item.detections.map(d => {{
          const pillClass = d.is_hanging || (d.zone === 'Front Cockpit' && item.violations.includes('FRONT_COCKPIT_OVERCROWDING')) ? 'det-pill danger' : 'det-pill';
          return `<span class="${{pillClass}}">${{d.zone}}: ${{Math.round(d.conf*100)}}%</span>`;
        }}).join('');

        return `
          <div class="card ${{isViolation ? 'is-violation' : ''}}" id="card-${{key}}">
            <div class="card-img-wrap" onclick="openModal('${{item.annotated_url}}', 'Rickshaw ID #${{item.vehicle_id}} - ${{item.filename}} - ${{item.person_count}} Occupants')">
              <img class="card-img" src="${{item.annotated_url}}" alt="Rickshaw #${{item.vehicle_id}}" loading="lazy">
              <div class="card-badge ${{badgeClass}}">${{badgeText}}</div>
            </div>
            <div class="card-body">
              <div class="card-meta">
                <span class="meta-id">Rickshaw #${{item.vehicle_id}}</span>
                <span class="meta-file" title="${{item.filename}}">${{item.filename}}</span>
              </div>
              <div class="detections-pills">
                ${{pills || '<span class="det-pill" style="opacity: 0.5;">No occupants detected</span>'}}
              </div>
              
              <div class="review-section">
                <div class="review-label">
                  <span>Audit Review</span>
                  <span class="status-indicator">💾 Saved</span>
                </div>
                <div class="rating-chips">
                  <button class="rate-btn ${{currentRating === 'Accurate' ? 'selected-accurate' : ''}}" data-val="Accurate" onclick="setRating('${{key}}', 'Accurate')">✅ Accurate</button>
                  <button class="rate-btn ${{currentRating === 'Over-count' ? 'selected-over' : ''}}" data-val="Over-count" onclick="setRating('${{key}}', 'Over-count')">⚠️ Over-count</button>
                  <button class="rate-btn ${{currentRating === 'Under-count' ? 'selected-under' : ''}}" data-val="Under-count" onclick="setRating('${{key}}', 'Under-count')">⚠️ Under-count</button>
                  <button class="rate-btn ${{currentRating === 'Neighbor Bleed' ? 'selected-bleed' : ''}}" data-val="Neighbor Bleed" onclick="setRating('${{key}}', 'Neighbor Bleed')">🔀 Bleed</button>
                  <button class="rate-btn ${{currentRating === 'Ambiguous' ? 'selected-ambiguous' : ''}}" data-val="Ambiguous" onclick="setRating('${{key}}', 'Ambiguous')">❓ Ambiguous</button>
                </div>
                <input type="text" class="remark-input" placeholder="Add remark..." value="${{currentRemark.replace(/"/g, '&quot;')}}" onchange="saveRemark('${{key}}', this.value)">
              </div>
            </div>
          </div>
        `;
      }}).join('');
    }}

    function openModal(imgSrc, caption) {{
      document.getElementById('modalImg').src = imgSrc;
      document.getElementById('modalCaption').textContent = caption;
      document.getElementById('modal').classList.add('active');
    }}

    function closeModal() {{
      document.getElementById('modal').classList.remove('active');
    }}

    document.addEventListener('keydown', e => {{
      if (e.key === 'Escape') closeModal();
    }});

    function exportAuditJSON() {{
      const exportData = DATA.map(item => ({{
        vehicle_id: item.vehicle_id,
        filename: item.filename,
        detected_occupants: item.person_count,
        violations: item.violations,
        is_violation: item.violations.length > 0,
        detections: item.detections,
        audit_rating: (userRatings[item.key] || {{}}).rating || 'Unreviewed',
        audit_remark: (userRatings[item.key] || {{}}).remark || '',
      }}));

      const blob = new Blob([JSON.stringify(exportData, null, 2)], {{ type: 'application/json' }});
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = 'rickshaw_spatial_audit_review.json';
      a.click();
      URL.revokeObjectURL(url);
    }}

    function exportAuditCSV() {{
      const headers = ['vehicle_id', 'filename', 'detected_occupants', 'violations', 'is_violation', 'audit_rating', 'audit_remark'];
      const rows = DATA.map(item => {{
        const r = userRatings[item.key] || {{}};
        return [
          item.vehicle_id,
          `"${{item.filename}}"`,
          item.person_count,
          `"${{item.violations.join('; ')}}"`,
          item.violations.length > 0 ? 'YES' : 'NO',
          `"${{r.rating || 'Unreviewed'}}"`,
          `"${{(r.remark || '').replace(/"/g, '""')}}"`
        ].join(',');
      }});

      const csvContent = [headers.join(','), ...rows].join('\\n');
      const blob = new Blob([csvContent], {{ type: 'text/csv;charset=utf-8;' }});
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = 'rickshaw_spatial_audit_results.csv';
      a.click();
      URL.revokeObjectURL(url);
    }}

    applyFilters();
  </script>
</body>
</html>
"""

    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html_content)

    print(f"🎉 Upgraded Rickshaw Spatial Visualizer generated: {html_path}")


def main():
    parser = argparse.ArgumentParser(description="Rickshaw Overloading & Cabin Spatial Audit")
    parser.add_argument("--crops-dir", type=str, default=DEFAULT_CROPS_DIR, help="Directory containing Rickshaw crops")
    parser.add_argument("--output-dir", type=str, default=DEFAULT_OUTPUT_DIR, help="Directory for annotated crop images")
    parser.add_argument("--csv-path", type=str, default=DEFAULT_CSV_PATH, help="Path for output CSV")
    parser.add_argument("--html-path", type=str, default=DEFAULT_HTML_PATH, help="Path for output HTML visualizer")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_PATH, help="YOLO model path")
    parser.add_argument("--conf", type=float, default=0.25, help="Person detection confidence threshold")
    parser.add_argument("--overload-threshold", type=int, default=5, help="Threshold for overloading violation (default: 5)")
    args = parser.parse_args()

    print("=" * 65)
    print("🛺 RICKSHAW OVERLOADING & CABIN SPATIAL VIOLATION DETECTION")
    print("=" * 65)
    print(f"Model              : {args.model}")
    print(f"Crops Dir          : {args.crops_dir}")
    print(f"Output Dir         : {args.output_dir}")
    print(f"CSV Path           : {args.csv_path}")
    print(f"HTML Visualizer    : {args.html_path}")
    print(f"Conf Threshold     : {args.conf}")

    if not os.path.exists(args.crops_dir):
        print(f"❌ Error: Rickshaw crops directory not found: {args.crops_dir}")
        return

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.csv_path), exist_ok=True)
    os.makedirs(os.path.dirname(args.html_path), exist_ok=True)

    print(f"\nLoading pretrained YOLO model...")
    model = YOLO(args.model)

    id_folders = sorted([
        f for f in os.listdir(args.crops_dir)
        if os.path.isdir(os.path.join(args.crops_dir, f)) and f.startswith("id_")
    ])

    if not id_folders:
        print(f"❌ No id_XXX folders found in {args.crops_dir}")
        return

    print(f"Found {len(id_folders)} Rickshaw IDs to evaluate.\n")

    csv_rows = []
    html_items = []
    total_crops_processed = 0
    total_violations_flagged = 0

    for id_folder in id_folders:
        folder_path = os.path.join(args.crops_dir, id_folder)
        try:
            vehicle_id = int(id_folder.replace("id_", ""))
        except Exception:
            vehicle_id = id_folder

        id_out_dir = os.path.join(args.output_dir, id_folder)
        os.makedirs(id_out_dir, exist_ok=True)

        img_files = sorted([
            f for f in os.listdir(folder_path)
            if f.lower().endswith((".jpg", ".jpeg", ".png")) and "plate" not in f.lower()
        ])

        for filename in img_files:
            img_path = os.path.join(folder_path, filename)
            img = cv2.imread(img_path)
            if img is None:
                continue

            h, w = img.shape[:2]
            total_crops_processed += 1

            # 1. Apply CLAHE image enhancement on cabin to cut tinted glass/deep shadows
            enhanced_img = apply_cabin_contrast_enhancement(img)

            # 2. Run detection on enhanced crop for torsos, arms, and seated bodies
            results = model.predict(enhanced_img, conf=args.conf, classes=[PERSON_CLASS], verbose=False)
            boxes = results[0].boxes

            raw_detections = []
            if boxes is not None and len(boxes) > 0:
                for b in boxes:
                    x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
                    conf = float(b.conf[0])
                    raw_detections.append((x1, y1, x2, y2, conf))

            # 3. Deduplicate parts & filter bottom road artifacts
            filtered_detections = deduplicate_and_filter_occupants(raw_detections, crop_w=w, crop_h=h)
            person_count = len(filtered_detections)

            # 4. Analyze Spatial Cabin Placement (Front Cockpit Overcrowding, Hanging, Gross Overload)
            classified_dets, front_cnt, rear_cnt, hanging_cnt, violations = analyze_cabin_spatial_violations(
                filtered_detections, crop_w=w, crop_h=h, filename=filename
            )

            if len(violations) > 0:
                total_violations_flagged += 1

            # 5. Draw annotations on original image
            annotated_img = draw_occupant_annotations(
                img,
                classified_dets,
                violations,
                total_count=person_count,
                overload_threshold=args.overload_threshold,
            )
            out_filename = f"annotated_{filename}"
            out_path = os.path.join(id_out_dir, out_filename)
            cv2.imwrite(out_path, annotated_img)

            # Store in CSV records
            conf_str = ";".join([f"{d['conf']:.2f}" for d in classified_dets])
            box_str = ";".join([f"{d['box'][0]},{d['box'][1]},{d['box'][2]},{d['box'][3]}" for d in classified_dets])
            viol_str = "; ".join(violations) if violations else "NONE"
            csv_rows.append([
                vehicle_id, filename, person_count, front_cnt, rear_cnt, hanging_cnt, viol_str, conf_str, box_str, out_path
            ])

            # Store in HTML records
            rel_annotated = f"rickshaw_overloading_results/{id_folder}/{out_filename}".replace("\\", "/")
            key = f"v{vehicle_id}_{filename.replace('.', '_')}"

            html_items.append({
                "key": key,
                "vehicle_id": vehicle_id,
                "filename": filename,
                "person_count": person_count,
                "violations": violations,
                "annotated_url": rel_annotated,
                "detections": classified_dets,
            })

        print(f"  ID {id_folder}: Evaluated {len(img_files)} crops")

    # Write CSV
    with open(args.csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "vehicle_id", "filename", "person_count", "front_cockpit_count", "rear_cabin_count",
            "hanging_count", "violations", "confidences", "boxes", "annotated_path"
        ])
        writer.writerows(csv_rows)

    print(f"\n✅ Upgraded CSV saved to: {args.csv_path}")
    print(f"Total rickshaw crops evaluated: {total_crops_processed}")
    print(f"Total spatial/overloading violations flagged: {total_violations_flagged}")

    # Generate upgraded HTML
    generate_html_visualizer(html_items, args.html_path, overload_threshold=args.overload_threshold)


if __name__ == "__main__":
    main()
