import pandas as pd
import yaml

review_csv_path = 'output/triple_riding_manual_review_audit_2026-11-18.csv'
eval_split_path = 'config/eval_split.yaml'

df = pd.read_csv(review_csv_path)
with open(eval_split_path) as f:
    cfg = yaml.safe_load(f)

dev_vids = set(cfg.get('development_videos', []))
test_vids = set(cfg.get('held_out_evaluation_videos', []))
all_split_vids = dev_vids.union(test_vids)

print("=" * 80)
print("PHASE A VERIFICATION AUDIT")
print("=" * 80)
print(f"Total rows in review CSV: {len(df)}")

# -------------------------------------------------------------
# CHECK A1.1: Model_Status conversion
# -------------------------------------------------------------
print("\n[CHECK A1.1] Model_Status Pattern Conversion:")
def parse_status(s):
    s = str(s).lower()
    if 'solo' in s:
        return 1
    elif 'pillion' in s or 'double' in s:
        return 2
    elif 'triple' in s:
        return 3
    return None

df['pred_count'] = df['Model_Status'].apply(parse_status)
unmatched_status = df[df['pred_count'].isna()]
print(f"  Unmatched Model_Status rows: {len(unmatched_status)}")
if len(unmatched_status) > 0:
    for val, cnt in unmatched_status['Model_Status'].value_counts().items():
        print(f"    - '{val}': {cnt} rows")

# -------------------------------------------------------------
# CHECK A1.2: User_Verdict agreement with (predicted, true)
# -------------------------------------------------------------
print("\n[CHECK A1.2] User_Verdict Agreement:")
# Where User_Verdict == CORRECT, if True_Occupancy_Count is NaN, true = pred
df['true_count_inferred'] = df['True_Occupancy_Count']
df.loc[df['User_Verdict'] == 'CORRECT', 'true_count_inferred'] = df.loc[df['User_Verdict'] == 'CORRECT', 'True_Occupancy_Count'].fillna(df['pred_count'])

verdict_mismatches = []
for idx, r in df.iterrows():
    v = r['User_Verdict']
    p = r['pred_count']
    t_raw = r['True_Occupancy_Count']
    t_inf = r['true_count_inferred']
    fn = r['Filename']

    if v == 'CUTOFF_CROP':
        verdict_mismatches.append((idx, fn, v, p, t_raw, "Verdict is CUTOFF_CROP (not CORRECT, UNDER_COUNTING, or OVER_COUNTING)"))
    elif pd.isna(t_inf):
        verdict_mismatches.append((idx, fn, v, p, t_raw, "Missing True_Occupancy_Count"))
    elif v == 'CORRECT' and p != t_inf:
        verdict_mismatches.append((idx, fn, v, p, t_raw, f"CORRECT requires pred == true, but pred={p}, true={t_inf}"))
    elif v == 'UNDER_COUNTING' and (p is None or not (p < t_inf)):
        verdict_mismatches.append((idx, fn, v, p, t_raw, f"UNDER_COUNTING requires pred < true, but pred={p}, true={t_inf}"))
    elif v == 'OVER_COUNTING' and (p is None or not (p > t_inf)):
        verdict_mismatches.append((idx, fn, v, p, t_raw, f"OVER_COUNTING requires pred > true, but pred={p}, true={t_inf}"))

print(f"  Total verdict disagreement / anomaly rows: {len(verdict_mismatches)}")
for m in verdict_mismatches[:5]:
    print(f"    • Row {m[0]} ({m[1]}): {m[5]}")

# -------------------------------------------------------------
# CHECK A1.3: Is_Violation equals 1 exactly when true count >= 3
# -------------------------------------------------------------
print("\n[CHECK A1.3] Is_Violation vs. True Count >= 3:")
viol_disagreements = []
for idx, r in df.iterrows():
    t_inf = r['true_count_inferred']
    is_v = r['Is_Violation']
    fn = r['Filename']
    if pd.notna(t_inf):
        expected_v = 1 if t_inf >= 3 else 0
        if is_v != expected_v:
            viol_disagreements.append((idx, fn, r['Model_Status'], is_v, t_inf, f"Is_Violation={is_v} but true count={int(t_inf)} (expected {expected_v})"))

print(f"  Total Is_Violation disagreements: {len(viol_disagreements)}")
for d in viol_disagreements[:5]:
    print(f"    • Row {d[0]} ({d[1]}): {d[5]}")

# -------------------------------------------------------------
# CHECK A2: Video_Source presence in config/eval_split.yaml
# -------------------------------------------------------------
print("\n[CHECK A2] Video_Source Split Coverage:")
review_videos = set(df['Video_Source'].unique())
unlisted_videos = review_videos - all_split_vids
print(f"  Total distinct videos in review CSV: {len(review_videos)}")
print(f"  Total distinct videos in config/eval_split.yaml: {len(all_split_vids)}")
print(f"  Development videos in config ({len(dev_vids)}): {sorted(list(dev_vids))}")
print(f"  Held-out videos in config ({len(test_vids)}): {sorted(list(test_vids))}")
print(f"  Unlisted videos ({len(unlisted_videos)}): {sorted(list(unlisted_videos))}")

# -------------------------------------------------------------
# ROW COUNTS SUMMARY
# -------------------------------------------------------------
print("\n[ROW COUNTS] Per True Count (where determined):")
for tc, cnt in df['true_count_inferred'].value_counts(dropna=False).items():
    print(f"  True Count {tc}: {cnt} rows")

print("\n[ROW COUNTS] Per Video Source:")
for v, cnt in df['Video_Source'].value_counts().items():
    split_name = "DEVELOPMENT" if v in dev_vids else ("TEST" if v in test_vids else "UNLISTED")
    print(f"  {v:<32} ({split_name:<11}): {cnt} rows")
