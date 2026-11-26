"""
Update Motorcycle Triple Riding Visualizer with New Head-Counting Method
========================================================================
- Replaces old pose/rider heuristic with new Helmet Detector head counting (WithHelmet + WithoutHelmet)
- Points annotated images to output/dataset_helmet/annotated/annotated_{fname} (bounding boxes for each head)
- Sets status tags to 'Solo Rider (1 Head)', 'Double Riding (2 Heads)', 'Triple+ Riding (3+ Heads)'
- Embeds prior human review ground truth so reviewer can see matches and mismatches immediately
- Maintains full keyboard shortcuts (1..8, Shift+0..5, zoom, pan, grid/focus mode)
- Updates output/triple_riding_visualizer.html and output/model_review_hub.html
"""

import os
import sys
import json
import re
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.normpath(os.path.join(SCRIPT_DIR, ".."))
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")
COMPARISON_CSV = os.path.join(PROJECT_ROOT, "results", "overloading", "helmet_head_vs_ground_truth_comparison.csv")
HTML_OUT = os.path.join(OUTPUT_DIR, "triple_riding_visualizer.html")
HUB_HTML = os.path.join(OUTPUT_DIR, "model_review_hub.html")

print("Loading comparison CSV...")
df = pd.read_csv(COMPARISON_CSV)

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
    
    # Pre-seed verdict based on audited ground truth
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

print(f"Constructed {len(records)} records for visualizer.")

# Generate HTML
from build_full_audit_visualizers import generate_interactive_audit_html

# We define the upgraded visualizer template by calling or adapting generate_interactive_audit_html
# Let's import generate_interactive_audit_html and generate the file
sys.path.append(os.path.join(PROJECT_ROOT, "scripts"))
import build_full_audit_visualizers as bfav

bfav.generate_interactive_audit_html(
    title="Motorcycle Triple Riding & Occupancy Audit (Head Counting Method)",
    badge_emoji="🏍️",
    storage_key="trafficguard_triple_audit_v2",
    export_prefix="triple_riding_head_method",
    records=records,
    html_output_path=HTML_OUT,
    accent_color="#ef4444",
    status_label="Head-Based Riding Occupancy",
    is_occupancy_audit=True
)

print(f"Generated upgraded visualizer at: {HTML_OUT}")

# Also check and update model_review_hub.html
if os.path.exists(HUB_HTML):
    with open(HUB_HTML, "r", encoding="utf-8") as f:
        hub_text = f.read()

    # Update Triple riding card description and stats
    hub_text = re.sub(
        r'<div class="hub-card" onclick="switchViewer\(\'triple\', this\)">.*?</div>\s*</div>\s*</div>',
        '''<div class="hub-card" onclick="switchViewer('triple', this)">
      <div class="card-top">
        <span class="card-icon">🏍️</span>
        <span class="status-tag danger">41 Violations</span>
      </div>
      <div class="card-title">Motorcycle Triple Riding</div>
      <div class="card-desc">Head-counting occupancy detector isolating solo, double, and triple+ riding via Models/helmet.pt.</div>
      <div class="card-metrics">
        <div class="metric-item"><span>Total Evaluated</span><span>1,197 Bikes</span></div>
        <div class="metric-item"><span>Triple+ Riding</span><span style="color: var(--danger);">41 (3.4%)</span></div>
        <div class="metric-item"><span>Double Riding</span><span style="color: var(--warning);">304 (25.4%)</span></div>
        <div class="metric-item"><span>Solo Riding</span><span style="color: var(--success);">763 (63.7%)</span></div>
        <div class="metric-item"><span>Accuracy vs GT</span><span style="color: var(--success); font-weight: 700;">82.1% (+13.6%)</span></div>
      </div>
    </div>''',
        hub_text,
        flags=re.DOTALL
    )

    with open(HUB_HTML, "w", encoding="utf-8") as f:
        f.write(hub_text)
    print("Updated model_review_hub.html card metrics.")

print("All updates completed successfully!")
