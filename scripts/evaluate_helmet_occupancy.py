"""
Evaluate New Helmet Detector for Motorcycle Occupancy & Overloading
===================================================================
Compares:
1. Ground Truth from Model Review Hub audit (1,197 crops)
2. Old Pipeline (Pose/Rider heuristic Model_Status)
3. New Helmet Detector (Models/helmet.pt: WithHelmet + WithoutHelmet = Total Heads)
"""

import os
import sys
import numpy as np
import pandas as pd

# Fix console encoding
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.normpath(os.path.join(SCRIPT_DIR, ".."))

AUDIT_CSV = os.path.join(PROJECT_ROOT, "output", "triple_riding_manual_review_audit_2026-11-18.csv")
PRED_CSV = os.path.join(PROJECT_ROOT, "review", "helmet_predictions.csv")
OUT_CSV = os.path.join(PROJECT_ROOT, "results", "overloading", "helmet_head_vs_ground_truth_comparison.csv")
OUT_MD = os.path.join(PROJECT_ROOT, "results", "overloading", "helmet_detector_occupancy_evaluation.md")

os.makedirs(os.path.join(PROJECT_ROOT, "results", "overloading"), exist_ok=True)

# 1. Load Data
audit_df = pd.read_csv(AUDIT_CSV)
pred_df = pd.read_csv(PRED_CSV)
pred_df["Filename"] = pred_df["crop_path"].apply(lambda x: os.path.basename(x))

# 2. Extract Head Counts from Helmet Predictions
# Detections with valid class
valid_dets = pred_df[pred_df["predicted_class"].isin(["WithHelmet", "WithoutHelmet"])]
head_counts = valid_dets.groupby("Filename").size().to_dict()
helmet_on_counts = valid_dets[valid_dets["predicted_class"] == "WithHelmet"].groupby("Filename").size().to_dict()
helmet_off_counts = valid_dets[valid_dets["predicted_class"] == "WithoutHelmet"].groupby("Filename").size().to_dict()

# Merge into audit dataframe
audit_df["helmet_on"] = audit_df["Filename"].apply(lambda f: helmet_on_counts.get(f, 0))
audit_df["helmet_off"] = audit_df["Filename"].apply(lambda f: helmet_off_counts.get(f, 0))
audit_df["new_pred_heads"] = audit_df["Filename"].apply(lambda f: head_counts.get(f, 0))

# Categorize new prediction
def cat_heads(c):
    if c == 0: return "No Head Detected (0)"
    if c == 1: return "Solo (1 Head)"
    if c == 2: return "Double Riding (2 Heads)"
    return f"Triple+ Riding ({c} Heads)"

audit_df["new_pred_category"] = audit_df["new_pred_heads"].apply(cat_heads)

# 3. Old Pipeline Prediction
def parse_old_status(s):
    s = str(s)
    if "Solo" in s: return 1
    if "Double" in s or "Pillion" in s: return 2
    if "Triple" in s: return 3
    if "No Rider" in s: return 0
    return 0

audit_df["old_pred_count"] = audit_df["Model_Status"].apply(parse_old_status)

# 4. Resolve Ground Truth
def resolve_ground_truth(row):
    verdict = row["User_Verdict"]
    toc = row["True_Occupancy_Count"]
    old_p = row["old_pred_count"]
    
    if verdict == "CUTOFF_CROP":
        # Cutoff crop: rider head/body cropped out of frame
        if not np.isnan(toc):
            return int(toc), "CUTOFF_WITH_COUNT"
        return np.nan, "CUTOFF_CROP"
    
    if verdict == "CORRECT":
        if not np.isnan(toc):
            # User explicitly entered a count
            return int(toc), "CORRECT_EXPLICIT"
        return old_p, "CORRECT_IMPLICIT"
    
    if verdict in ["UNDER_COUNTING", "OVER_COUNTING"]:
        if not np.isnan(toc):
            return int(toc), verdict
        return np.nan, f"{verdict}_MISSING_COUNT"
    
    return np.nan, "UNKNOWN"

gt_tuples = audit_df.apply(resolve_ground_truth, axis=1)
audit_df["ground_truth"] = [t[0] for t in gt_tuples]
audit_df["gt_resolution_reason"] = [t[1] for t in gt_tuples]

# Save comprehensive per-row comparison
audit_df.to_csv(OUT_CSV, index=False)
print(f"Saved full row comparison to {OUT_CSV}")

# 5. Evaluate on unambiguous ground truth subset
eval_df = audit_df[audit_df["ground_truth"].notna()].copy()
eval_df["ground_truth"] = eval_df["ground_truth"].astype(int)

n_total = len(audit_df)
n_eval = len(eval_df)
n_cutoff = (audit_df["User_Verdict"] == "CUTOFF_CROP").sum()
n_missing = audit_df["ground_truth"].isna().sum() - (audit_df["User_Verdict"] == "CUTOFF_CROP").sum()

print("\n" + "=" * 80)
print(f"EVALUATION SUMMARY (Total Crops: {n_total})")
print(f"Evaluable Crops: {n_eval} | Cutoff Crops: {n_cutoff} | Missing Count Discrepancies: {n_missing}")
print("=" * 80)

# Exact match accuracy
old_exact = (eval_df["old_pred_count"] == eval_df["ground_truth"]).sum()
new_exact = (eval_df["new_pred_heads"] == eval_df["ground_truth"]).sum()

print(f"\n[EXACT MATCH ACCURACY]")
print(f"Old Method:            {old_exact}/{n_eval} ({old_exact/n_eval*100:.2f}%)")
print(f"New Helmet Detector:   {new_exact}/{n_eval} ({new_exact/n_eval*100:.2f}%)")
print(f"Absolute Gain:         +{(new_exact - old_exact)/n_eval*100:.2f}%")

# Confusion Matrices
def make_cm(pred_col, gt_col, df):
    # bins: 0, 1, 2, 3+
    p = df[pred_col].apply(lambda x: min(x, 3))
    g = df[gt_col].apply(lambda x: min(x, 3))
    return pd.crosstab(g, p, rownames=["True"], colnames=["Pred"], margins=True)

print("\n[OLD METHOD CONFUSION MATRIX (0, 1, 2, 3+)]")
print(make_cm("old_pred_count", "ground_truth", eval_df))

print("\n[NEW HELMET DETECTOR CONFUSION MATRIX (0, 1, 2, 3+)]")
print(make_cm("new_pred_heads", "ground_truth", eval_df))

# Detailed Breakdown by Ground Truth Occupancy
print("\n[PER-OCCUPANCY BREAKDOWN]")
breakdown_rows = []
for gt in sorted(eval_df["ground_truth"].unique()):
    sub = eval_df[eval_df["ground_truth"] == gt]
    k = len(sub)
    
    o_corr = (sub["old_pred_count"] == gt).sum()
    o_und = (sub["old_pred_count"] < gt).sum()
    o_ovr = (sub["old_pred_count"] > gt).sum()
    
    n_corr = (sub["new_pred_heads"] == gt).sum()
    n_und = (sub["new_pred_heads"] < gt).sum()
    n_ovr = (sub["new_pred_heads"] > gt).sum()
    
    breakdown_rows.append({
        "Ground Truth": gt,
        "Count": k,
        "Old_Correct": f"{o_corr} ({o_corr/k*100:.1f}%)",
        "Old_Under": f"{o_und} ({o_und/k*100:.1f}%)",
        "Old_Over": f"{o_ovr} ({o_ovr/k*100:.1f}%)",
        "New_Correct": f"{n_corr} ({n_corr/k*100:.1f}%)",
        "New_Under": f"{n_und} ({n_und/k*100:.1f}%)",
        "New_Over": f"{n_ovr} ({n_ovr/k*100:.1f}%)",
    })

b_df = pd.DataFrame(breakdown_rows)
print(b_df.to_string(index=False))

# Violation (Triple+ Riding: GT >= 3) Metrics
print("\n[TRIPLE+ RIDING VIOLATION DETECTION (True Count >= 3)]")
n_viol = (eval_df["ground_truth"] >= 3).sum()

old_tp = ((eval_df["old_pred_count"] >= 3) & (eval_df["ground_truth"] >= 3)).sum()
old_fp = ((eval_df["old_pred_count"] >= 3) & (eval_df["ground_truth"] < 3)).sum()
old_fn = ((eval_df["old_pred_count"] < 3) & (eval_df["ground_truth"] >= 3)).sum()
old_rec = old_tp / (old_tp + old_fn) if (old_tp + old_fn) > 0 else 0
old_prec = old_tp / (old_tp + old_fp) if (old_tp + old_fp) > 0 else 0
old_f1 = 2 * old_prec * old_rec / (old_prec + old_rec) if (old_prec + old_rec) > 0 else 0

new_tp = ((eval_df["new_pred_heads"] >= 3) & (eval_df["ground_truth"] >= 3)).sum()
new_fp = ((eval_df["new_pred_heads"] >= 3) & (eval_df["ground_truth"] < 3)).sum()
new_fn = ((eval_df["new_pred_heads"] < 3) & (eval_df["ground_truth"] >= 3)).sum()
new_rec = new_tp / (new_tp + new_fn) if (new_tp + new_fn) > 0 else 0
new_prec = new_tp / (new_tp + new_fp) if (new_tp + new_fp) > 0 else 0
new_f1 = 2 * new_prec * new_rec / (new_prec + new_rec) if (new_prec + new_rec) > 0 else 0

print(f"Total True Violations: {n_viol}")
print(f"Old Method:          TP={old_tp:2d}, FP={old_fp:2d}, FN={old_fn:2d} | Recall={old_rec*100:5.1f}% | Precision={old_prec*100:5.1f}% | F1={old_f1*100:5.1f}%")
print(f"New Helmet Detector: TP={new_tp:2d}, FP={new_fp:2d}, FN={new_fn:2d} | Recall={new_rec*100:5.1f}% | Precision={new_prec*100:5.1f}% | F1={new_f1*100:5.1f}%")

# Helmet Status (On vs Off) Distribution
print("\n[HELMET COMPLIANCE (ON VS OFF) ACROSS ALL DETECTED HEADS]")
total_on = audit_df["helmet_on"].sum()
total_off = audit_df["helmet_off"].sum()
total_heads = audit_df["new_pred_heads"].sum()
print(f"Total Detected Heads:  {total_heads}")
print(f"  - With Helmet (On):   {total_on} ({total_on/total_heads*100:.1f}%)")
print(f"  - Without Helmet (Off): {total_off} ({total_off/total_heads*100:.1f}%)")

# Per Video Breakdown
print("\n[PER-VIDEO ACCURACY BREAKDOWN]")
vid_rows = []
for v in sorted(eval_df["Video_Source"].unique()):
    sub_v = eval_df[eval_df["Video_Source"] == v]
    k_v = len(sub_v)
    o_acc = (sub_v["old_pred_count"] == sub_v["ground_truth"]).sum() / k_v
    n_acc = (sub_v["new_pred_heads"] == sub_v["ground_truth"]).sum() / k_v
    viol_v = (sub_v["ground_truth"] >= 3).sum()
    n_tp_v = ((sub_v["new_pred_heads"] >= 3) & (sub_v["ground_truth"] >= 3)).sum()
    
    vid_rows.append({
        "Video": v,
        "Crops": k_v,
        "Old_Acc": f"{o_acc*100:.1f}%",
        "New_Acc": f"{n_acc*100:.1f}%",
        "Gain": f"{(n_acc - o_acc)*100:+.1f}%",
        "True_Violations": viol_v,
        "New_Viol_Detected": n_tp_v
    })

v_df = pd.DataFrame(vid_rows)
print(v_df.to_string(index=False))
