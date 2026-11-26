"""
Multi-Video Pipeline Orchestrator
==================================
Runs the full Intelligent Traffic Violation Detection pipeline across ALL
.mp4 files found in input/.

Execution order
---------------
Phase 1 (per video): object_detection.py → detected_photos_crop.py
Phase 2 (global):    best_SS.py → license_plate_detector.py → plate_reader.py
                     → seatbelt_detection.py → helmet_detection.py
Phase 3 (output):    tools/build_echallan_visualizer.py

Usage
-----
    python tools/run_all_videos_pipeline.py

No arguments needed — it auto-discovers input/*.mp4.
"""

import os
import sys
import glob
import re
import subprocess
import shutil
from datetime import datetime

# Fix Windows console encoding
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# ─────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────
TOOL_DIR    = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.normpath(os.path.join(TOOL_DIR, ".."))
SCRIPTS_DIR  = os.path.join(PROJECT_ROOT, "scripts")
INPUT_DIR    = os.path.join(PROJECT_ROOT, "input")
OUTPUT_DIR   = os.path.join(PROJECT_ROOT, "output")
PYTHON       = sys.executable

# ─────────────────────────────────────────
# STEP TOGGLES  (set to False to skip)
# ─────────────────────────────────────────
ENABLE_OBJECT_DETECTION      = True   # Phase 1 – per video
ENABLE_CROPPING              = True   # Phase 1 – per video
ENABLE_BEST_SS               = True   # Phase 2 – global
ENABLE_LICENSE_PLATE_DETECT  = True   # Phase 2 – global
ENABLE_PLATE_READER          = True   # Phase 2 – global
ENABLE_SEATBELT_DETECTION    = True   # Phase 2 – global
ENABLE_HELMET_DETECTION      = True   # Phase 2 – global
ENABLE_ECHALLAN_BUILDER      = True   # Phase 3 – final output

# ─────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────
def banner(msg):
    line = "=" * 70
    print(f"\n{line}\n  {msg}\n{line}")


def run(label, script_path, env=None, cwd=None, fatal=True):
    """Run a python script, inheriting environment + optional overrides."""
    if not os.path.exists(script_path):
        print(f"[WARN] {label}: script not found → {script_path}")
        return False

    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)

    banner(f"▶  {label}")
    try:
        result = subprocess.run(
            [PYTHON, script_path],
            env=merged_env,
            cwd=cwd or PROJECT_ROOT,
            check=True,
        )
        print(f"\n✅  {label} — DONE")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n❌  {label} failed (exit {e.returncode})")
        if fatal:
            raise
        return False
    except Exception as e:
        print(f"\n❌  {label} unexpected error: {e}")
        if fatal:
            raise
        return False


def collect_videos():
    """Return sorted list of absolute .mp4 paths from input/."""
    patterns = [
        os.path.join(INPUT_DIR, "*.mp4"),
        os.path.join(INPUT_DIR, "*.MP4"),
    ]
    videos = []
    for pat in patterns:
        videos.extend(glob.glob(pat))
    seen = set()
    unique = []
    for v in videos:
        norm = os.path.normcase(v)
        if norm not in seen:
            seen.add(norm)
            unique.append(v)
    unique.sort()
    return unique


def accumulate_positions(all_rows_path, per_video_csv_path, video_name):
    """
    Append rows from per-video vehicle_positions.csv into the global
    accumulator, tagging each row with its source video.
    """
    import csv
    if not os.path.exists(per_video_csv_path):
        return
    with open(per_video_csv_path, newline="", encoding="utf-8") as fin:
        reader = csv.DictReader(fin)
        rows = list(reader)
        if not rows:
            return
        fieldnames = reader.fieldnames or []

    need_header = not os.path.exists(all_rows_path)
    if "video" not in fieldnames:
        fieldnames = list(fieldnames) + ["video"]

    with open(all_rows_path, "a", newline="", encoding="utf-8") as fout:
        writer = csv.DictWriter(fout, fieldnames=fieldnames)
        if need_header:
            writer.writeheader()
        for row in rows:
            row.setdefault("video", os.path.splitext(video_name)[0])
            writer.writerow(row)


# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────
def main():
    start_time = datetime.now()
    banner("🚦 Intelligent Traffic Violation — Multi-Video Pipeline")
    print(f"Python     : {PYTHON}")
    print(f"Input dir  : {INPUT_DIR}")
    print(f"Output dir : {OUTPUT_DIR}")
    print(f"Started    : {start_time.isoformat(timespec='seconds')}")

    # ── Discover videos ──────────────────────────────────────────────
    videos = collect_videos()
    if not videos:
        print(f"\n⚠️  No .mp4 files found in {INPUT_DIR}")
        sys.exit(1)

    print(f"\n📹  Found {len(videos)} video(s):")
    for i, v in enumerate(videos, 1):
        print(f"    {i:2d}. {os.path.basename(v)}")

    # ── Ensure output directories exist ──────────────────────────────
    for sub in ["", "cropped_photos/Cars", "cropped_photos/Bikes_Motorcycles",
                "cropped_photos/Rickshaws", "cropped_photos/Unknown"]:
        os.makedirs(os.path.join(OUTPUT_DIR, sub), exist_ok=True)

    # ── Global accumulator CSVs ───────────────────────────────────────
    global_positions_csv = os.path.join(OUTPUT_DIR, "vehicle_positions.csv")
    # Wipe stale accumulator so we start fresh
    if os.path.exists(global_positions_csv):
        os.remove(global_positions_csv)

    # Temporary file for the per-video CSV produced by object_detection.py
    per_video_positions_csv = os.path.join(OUTPUT_DIR, "vehicle_positions.csv")

    # ═══════════════════════════════════════════════════════════════════
    # PHASE 1 – per video: detection + cropping
    # ═══════════════════════════════════════════════════════════════════
    banner("PHASE 1 — Per-Video: Detection & Cropping")

    for video_path in videos:
        video_name = os.path.basename(video_path)
        video_stem = os.path.splitext(video_name)[0]
        video_prefix = re.sub(r'[^a-zA-Z0-9]+', '_', video_stem).strip('_')
        banner(f"🎬  Processing: {video_name} (prefix: {video_prefix})")

        env_overrides = {
            "VIDEO_PATH": video_path,
            "VIDEO_PREFIX": video_prefix,
            "FRAME_SKIP": os.environ.get("FRAME_SKIP", "4"),
            "HEADLESS": "1",
            "DISABLE_VIDEO_OUTPUT": "1",
        }

        # Step 1: Object detection → vehicle_positions.csv (per video)
        if ENABLE_OBJECT_DETECTION:
            run(
                f"[1] Object Detection — {video_name}",
                os.path.join(SCRIPTS_DIR, "object_detection.py"),
                env=env_overrides,
                fatal=False,
            )
        else:
            print(f"[SKIP] Object detection disabled for {video_name}")

        # Accumulate positions into global CSV before next video overwrites it
        if ENABLE_OBJECT_DETECTION and os.path.exists(per_video_positions_csv):
            # Temporarily save per-video CSV under a unique name, then accumulate
            tmp_csv = os.path.join(OUTPUT_DIR, f"vpos_{os.path.splitext(video_name)[0].replace(' ', '_')}.csv")
            shutil.copy2(per_video_positions_csv, tmp_csv)
            # NOTE: object_detection.py also uses vehicle_positions.csv for cropping,
            # so we must keep the original intact for detected_photos_crop.py below.

        # Step 2: Crop vehicles from this video's frames
        if ENABLE_CROPPING:
            run(
                f"[2] Vehicle Cropping — {video_name}",
                os.path.join(SCRIPTS_DIR, "detected_photos_crop.py"),
                env=env_overrides,
                fatal=False,
            )
        else:
            print(f"[SKIP] Cropping disabled for {video_name}")

    # Rebuild global vehicle_positions.csv from all per-video tmp files
    if ENABLE_OBJECT_DETECTION:
        tmp_files = glob.glob(os.path.join(OUTPUT_DIR, "vpos_*.csv"))
        if tmp_files:
            import csv
            if os.path.exists(global_positions_csv):
                os.remove(global_positions_csv)
            header_written = False
            for tmp_f in sorted(tmp_files):
                with open(tmp_f, newline="", encoding="utf-8") as fin:
                    reader = csv.DictReader(fin)
                    rows = list(reader)
                    if not rows:
                        continue
                    fieldnames = list(reader.fieldnames or [])
                    if "video" not in fieldnames:
                        fieldnames.append("video")
                    # Derive video stem from filename
                    stem = os.path.splitext(os.path.basename(tmp_f))[0].replace("vpos_", "").replace("_", " ")
                    with open(global_positions_csv, "a", newline="", encoding="utf-8") as fout:
                        writer = csv.DictWriter(fout, fieldnames=fieldnames)
                        if not header_written:
                            writer.writeheader()
                            header_written = True
                        for row in rows:
                            row.setdefault("video", stem)
                            writer.writerow(row)
            # Remove temp files
            for tmp_f in tmp_files:
                os.remove(tmp_f)
            print(f"\n📄 Merged all vehicle positions → {global_positions_csv}")

    # ═══════════════════════════════════════════════════════════════════
    # PHASE 2 – global: analysis on all accumulated crops
    # ═══════════════════════════════════════════════════════════════════
    banner("PHASE 2 — Global: Best Image Selection, Plates, Violations")

    # Step 3: Best screenshot selection
    run(
        "[3] Best Image Selection (BEST.jpg)",
        os.path.join(SCRIPTS_DIR, "best_SS.py"),
        fatal=False,
        # Enabled flag checked inside
    ) if ENABLE_BEST_SS else print("[SKIP] best_SS.py disabled")

    # Step 4: License plate detection
    run(
        "[4] License Plate Detection (BEST_PLATE_CROP.jpg)",
        os.path.join(SCRIPTS_DIR, "license_plate_detector.py"),
        fatal=False,
    ) if ENABLE_LICENSE_PLATE_DETECT else print("[SKIP] license_plate_detector.py disabled")

    # Step 5: OCR plate reading
    run(
        "[5] License Plate OCR (master_violation_log.csv)",
        os.path.join(SCRIPTS_DIR, "plate_reader.py"),
        fatal=False,
    ) if ENABLE_PLATE_READER else print("[SKIP] plate_reader.py disabled")

    # Step 6: Seatbelt detection
    run(
        "[6] Seatbelt Detection (seatbelt_results.csv)",
        os.path.join(SCRIPTS_DIR, "seatbelt_detection.py"),
        fatal=False,
    ) if ENABLE_SEATBELT_DETECTION else print("[SKIP] seatbelt_detection.py disabled")

    # Step 7: Helmet detection
    run(
        "[7] Helmet Detection (helmet_results.csv)",
        os.path.join(SCRIPTS_DIR, "helmet_detection.py"),
        fatal=False,
    ) if ENABLE_HELMET_DETECTION else print("[SKIP] helmet_detection.py disabled")

    # ═══════════════════════════════════════════════════════════════════
    # PHASE 3 – e-Challan generation
    # ═══════════════════════════════════════════════════════════════════
    banner("PHASE 3 — e-Challan Generation")

    run(
        "[8] e-Challan Builder",
        os.path.join(TOOL_DIR, "build_echallan_visualizer.py"),
        fatal=False,
    ) if ENABLE_ECHALLAN_BUILDER else print("[SKIP] build_echallan_visualizer.py disabled")

    # ═══════════════════════════════════════════════════════════════════
    # SUMMARY
    # ═══════════════════════════════════════════════════════════════════
    end_time = datetime.now()
    elapsed = end_time - start_time

    banner("🎉 Pipeline Complete")
    print(f"  Videos processed : {len(videos)}")
    print(f"  Started          : {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Finished         : {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Elapsed          : {str(elapsed).split('.')[0]}")
    print()

    challan_html = os.path.join(OUTPUT_DIR, "echallan_database_visualizer.html")
    challan_csv  = os.path.join(OUTPUT_DIR, "final_consolidated_violations.csv")
    if os.path.exists(challan_html):
        print(f"  ✅ e-Challan HTML  → {challan_html}")
    if os.path.exists(challan_csv):
        print(f"  ✅ e-Challan CSV   → {challan_csv}")

    summary_path = os.path.join(OUTPUT_DIR, "run_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as sf:
        sf.write(f"Multi-Video Pipeline Run Summary\n{'='*50}\n")
        sf.write(f"Videos      : {len(videos)}\n")
        for v in videos:
            sf.write(f"  - {os.path.basename(v)}\n")
        sf.write(f"\nStarted     : {start_time.isoformat(timespec='seconds')}\n")
        sf.write(f"Finished    : {end_time.isoformat(timespec='seconds')}\n")
        sf.write(f"Elapsed     : {str(elapsed).split('.')[0]}\n")
    print(f"\n  📄 Run summary     → {summary_path}\n")


if __name__ == "__main__":
    main()
