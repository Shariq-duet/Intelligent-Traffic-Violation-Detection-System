import os
import sys
import glob
import re
import shutil
import subprocess
import csv as _csv
from datetime import datetime

# Fix Windows console encoding for Unicode/emojis
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


# ============================================
# CONFIGURATION FLAGS
# ============================================

# Toggle individual steps here (set to False to skip)
ENABLE_OBJECT_DETECTION = True     # 1) object_detection.py  (runs per video)
ENABLE_CROPPING = True             # 2) detected_photos_crop.py (runs per video)
ENABLE_BEST_SS = True              # 3) best_SS.py
ENABLE_LICENSE_PLATE_DETECTOR = True   # 4) license_plate_detector.py
ENABLE_PLATE_READING = True         # 5) plate_reader.py
ENABLE_SEATBELT_DETECTION = True      # 6) seatbelt_detection.py
ENABLE_HELMET_DETECTION = True     # 7) helmet_detection.py
ENABLE_RED_LIGHT = False            # 8) red_light.py
ENABLE_VEHICLE_CLOSENESS = False   # 9) vehicle_closeness.py (distance)
ENABLE_PHONE_DETECTION = False     # 10) phone_detection.py (image-based, interactive)
ENABLE_CONSOLIDATION = True        # 11) consolidate_results.py
ENABLE_VISUALIZER = True           # 12) plate_visualizer.py

# ─── Auto multi-video: set to None to process all *.mp4 in input/ ─────────────
# Or set to a single path string, e.g. "input/test3 Front.mp4", to run just one.
SINGLE_VIDEO_PATH = None   # None → auto-discover ALL videos in input/


# Known outputs (for quick reference / summary only)
OUTPUT_MAP = {
    "object_detection.py": "../output/vehicle_positions.csv",
    "detected_photos_crop.py": "../output/cropped_photos/",
    "best_SS.py": "../output/cropped_photos/**/BEST.jpg",
    "license_plate_detector.py": "../output/cropped_photos/**/BEST_PLATE_CROP.jpg",
    "plate_reader.py": "../output/master_violation_log.csv",
    "seatbelt_detection.py": "../output/seatbelt_results.csv",
    "helmet_detection.py": "../output/helmet_results.csv",
    "red_light.py": "../output/redlight_out.mp4",
    "vehicle_closeness.py": "../output/vehicle_closeness_check/violations.csv",
    "phone_detection.py": "C:/Users/syedm/OneDrive/Documents/Traffic Violation System/phone_detection_test/phone_detection_results.csv",
    "consolidate_results.py": "../output/final_consolidated_violations.csv",
}


def _collect_videos() -> list:
    """Return sorted list of absolute .mp4 paths from input/."""
    scripts_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.normpath(os.path.join(scripts_dir, ".."))
    input_dir = os.path.join(project_root, "input")

    if SINGLE_VIDEO_PATH:
        # Single-video override — resolve relative to project root
        p = SINGLE_VIDEO_PATH if os.path.isabs(SINGLE_VIDEO_PATH) \
            else os.path.join(project_root, SINGLE_VIDEO_PATH)
        if os.path.exists(p):
            return [os.path.abspath(p)]
        print(f"[WARN] SINGLE_VIDEO_PATH not found: {p}")
        return []

    patterns = [os.path.join(input_dir, "*.mp4"),
                os.path.join(input_dir, "*.MP4")]
    videos = []
    seen = set()
    for pat in patterns:
        for v in glob.glob(pat):
            norm = os.path.normcase(v)
            if norm not in seen:
                seen.add(norm)
                videos.append(v)
    videos.sort()
    return videos


def run_script(label: str, filename: str, enabled: bool = True,
               env_overrides: dict = None) -> None:
    """
    Run another script in this folder as a subprocess.
    Uses the same Python executable that launched main.py.
    Optional env_overrides are merged into the child process environment.
    """
    if not enabled:
        print(f"\n[SKIP] {label} ({filename}) is disabled in main.py")
        return

    scripts_dir = os.path.dirname(os.path.abspath(__file__))
    script_path = os.path.join(scripts_dir, filename)

    if not os.path.exists(script_path):
        print(f"\n[WARN] {label}: script not found at {script_path}")
        return

    print("\n" + "=" * 70)
    print(f"▶ Starting: {label}  [{filename}]")
    print("=" * 70)

    child_env = os.environ.copy()
    if env_overrides:
        child_env.update(env_overrides)

    try:
        subprocess.run([sys.executable, script_path], env=child_env, check=True)
        print(f"✅ Finished: {label}")
    except subprocess.CalledProcessError as e:
        print(f"❌ {label} failed with exit code {e.returncode}")
    except Exception as e:  # pragma: no cover - defensive
        print(f"❌ {label} failed with unexpected error: {e}")


def write_run_summary(start_time: datetime, end_time: datetime) -> None:
    """Write a simple summary file listing main outputs."""
    scripts_dir = os.path.dirname(os.path.abspath(__file__))
    summary_path = os.path.normpath(os.path.join(scripts_dir, "../output/run_summary.txt"))
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)

    lines = [
        "Intelligent Traffic Violation - Pipeline Run Summary",
        "-" * 60,
        f"Started: {start_time.isoformat(timespec='seconds')}",
        f"Finished: {end_time.isoformat(timespec='seconds')}",
        "",
        "Main outputs (relative to scripts folder unless absolute):",
    ]

    for script, out_path in OUTPUT_MAP.items():
        lines.append(f"- {script:25s} -> {out_path}")

    lines.append("")
    lines.append("Note: Files are only created if the corresponding script ran successfully.")

    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"\n📄 Run summary written to: {summary_path}")


def main() -> None:
    scripts_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.normpath(os.path.join(scripts_dir, ".."))
    output_dir = os.path.join(project_root, "output")
    start_time = datetime.now()

    # ── Discover videos ───────────────────────────────────────────────
    videos = _collect_videos()

    print("=" * 70)
    print("🚦 Intelligent Traffic Violation Detection - Main Pipeline")
    print("=" * 70)
    print(f"Scripts directory : {scripts_dir}")
    print(f"Python executable : {sys.executable}")
    print(f"Start time        : {start_time.isoformat(timespec='seconds')}")
    print(f"Videos found      : {len(videos)}")
    for i, v in enumerate(videos, 1):
        print(f"  {i:2d}. {os.path.basename(v)}")
    print("")
    print("Step toggles:")
    print(f"  Object detection      : {ENABLE_OBJECT_DETECTION}  (per video)")
    print(f"  Cropping              : {ENABLE_CROPPING}  (per video)")
    print(f"  Best screenshot (BEST): {ENABLE_BEST_SS}")
    print(f"  License Plate Detector: {ENABLE_LICENSE_PLATE_DETECTOR}")
    print(f"  Plate reading         : {ENABLE_PLATE_READING}")
    print(f"  Seatbelt detection    : {ENABLE_SEATBELT_DETECTION}")
    print(f"  Helmet detection      : {ENABLE_HELMET_DETECTION}")
    print(f"  Red light detection   : {ENABLE_RED_LIGHT}")
    print(f"  Vehicle closeness     : {ENABLE_VEHICLE_CLOSENESS}")
    print(f"  Phone detection       : {ENABLE_PHONE_DETECTION}")
    print(f"  Consolidation         : {ENABLE_CONSOLIDATION}")
    print("=" * 70)

    if not videos:
        print("⚠️  No videos found in input/. Aborting.")
        return

    # Ensure output dirs exist
    for sub in ["", "cropped_photos/Cars", "cropped_photos/Bikes_Motorcycles",
                "cropped_photos/Rickshaws", "cropped_photos/Unknown"]:
        os.makedirs(os.path.join(output_dir, sub), exist_ok=True)

    # ─────────────────────────────────────────────────────────────────
    # PHASE 1 — Per-video: detection + cropping
    # ─────────────────────────────────────────────────────────────────
    global_positions_csv = os.path.join(output_dir, "vehicle_positions.csv")
    # Wipe stale accumulator
    if os.path.exists(global_positions_csv):
        os.remove(global_positions_csv)

    for video_path in videos:
        video_name = os.path.basename(video_path)
        video_stem = os.path.splitext(video_name)[0]
        video_prefix = re.sub(r'[^a-zA-Z0-9]+', '_', video_stem).strip('_')
        print("\n" + "─" * 70)
        print(f"🎬  Video: {video_name} (prefix: {video_prefix})")
        print("─" * 70)

        env_ov = {
            "VIDEO_PATH": video_path,
            "VIDEO_PREFIX": video_prefix,
            "FRAME_SKIP": os.environ.get("FRAME_SKIP", "4"),
            "HEADLESS": "1",
            "DISABLE_VIDEO_OUTPUT": "1",
        }

        # 1) Object detection → per-video vehicle_positions.csv
        run_script(
            f"Object detection — {video_name}",
            "object_detection.py",
            enabled=ENABLE_OBJECT_DETECTION,
            env_overrides=env_ov,
        )

        # Stash the per-video CSV before next video overwrites it
        per_csv = os.path.join(output_dir, "vehicle_positions.csv")
        stem_safe = os.path.splitext(video_name)[0].replace(" ", "_")
        tmp_csv = os.path.join(output_dir, f"vpos_{stem_safe}.csv")
        if ENABLE_OBJECT_DETECTION and os.path.exists(per_csv):
            shutil.copy2(per_csv, tmp_csv)

        # 2) Crop vehicles from this video's frames
        run_script(
            f"Vehicle Cropping — {video_name}",
            "detected_photos_crop.py",
            enabled=ENABLE_CROPPING,
            env_overrides=env_ov,
        )

    # Merge per-video position files into the global vehicle_positions.csv
    if ENABLE_OBJECT_DETECTION:
        tmp_files = sorted(glob.glob(os.path.join(output_dir, "vpos_*.csv")))
        if tmp_files:
            header_written = False
            if os.path.exists(global_positions_csv):
                os.remove(global_positions_csv)
            for tmp_f in tmp_files:
                stem = (os.path.splitext(os.path.basename(tmp_f))[0]
                        .replace("vpos_", "").replace("_", " "))
                try:
                    with open(tmp_f, newline="", encoding="utf-8") as fin:
                        reader = _csv.DictReader(fin)
                        rows = list(reader)
                        if not rows:
                            continue
                        fieldnames = list(reader.fieldnames or [])
                        if "video" not in fieldnames:
                            fieldnames.append("video")
                        with open(global_positions_csv, "a", newline="",
                                  encoding="utf-8") as fout:
                            writer = _csv.DictWriter(fout, fieldnames=fieldnames)
                            if not header_written:
                                writer.writeheader()
                                header_written = True
                            for row in rows:
                                row.setdefault("video", stem)
                                writer.writerow(row)
                except Exception as exc:
                    print(f"[WARN] Could not merge {tmp_f}: {exc}")
            for tmp_f in tmp_files:
                os.remove(tmp_f)
            print(f"\n📄 Merged all vehicle positions → {global_positions_csv}")

    # ─────────────────────────────────────────────────────────────────
    # PHASE 2 — Global: analysis on all accumulated crops
    # ─────────────────────────────────────────────────────────────────

    # 3) Select BEST.jpg per vehicle
    run_script(
        "Best screenshot selection (BEST.jpg per vehicle)",
        "best_SS.py",
        enabled=ENABLE_BEST_SS,
    )

    # 4) License plate detection (Crops plate from BEST.jpg)
    run_script(
        "License plate detection",
        "license_plate_detector.py",
        enabled=ENABLE_LICENSE_PLATE_DETECTOR,
    )

    # 5) License plate reading on BEST_PLATE_CROP.jpg
    run_script(
        "License plate reading (automated OCR)",
        "plate_reader.py",
        enabled=ENABLE_PLATE_READING,
    )

    # 6) Seatbelt detection on cropped Cars
    run_script(
        "Seatbelt detection",
        "seatbelt_detection.py",
        enabled=ENABLE_SEATBELT_DETECTION,
    )

    # 7) Helmet detection on cropped Bikes/Motorcycles
    run_script(
        "Helmet detection",
        "helmet_detection.py",
        enabled=ENABLE_HELMET_DETECTION,
    )

    # 8) Optional: Red-light violation detection
    run_script(
        "Red light violation detection",
        "red_light.py",
        enabled=ENABLE_RED_LIGHT,
    )

    # 9) Optional: Vehicle closeness analysis
    run_script(
        "Vehicle closeness detection",
        "vehicle_closeness.py",
        enabled=ENABLE_VEHICLE_CLOSENESS,
    )

    # 10) Optional: Phone detection
    run_script(
        "Phone detection (image-based demo)",
        "phone_detection.py",
        enabled=ENABLE_PHONE_DETECTION,
    )

    # 11) Consolidate all results into one master CSV
    run_script(
        "Consolidate Results",
        "consolidate_results.py",
        enabled=ENABLE_CONSOLIDATION,
    )

    # 12) Launch Interactive Visualizer Dashboard
    run_script(
        "Interactive Visualizer Dashboard",
        "plate_visualizer.py",
        enabled=ENABLE_VISUALIZER,
    )

    # ─────────────────────────────────────────────────────────────────
    # PHASE 3 — e-Challan generation
    # ─────────────────────────────────────────────────────────────────
    tools_dir = os.path.join(project_root, "tools")
    echallan_script = os.path.join(tools_dir, "build_echallan_visualizer.py")
    if os.path.exists(echallan_script):
        run_script(
            "e-Challan Database Visualizer",
            os.path.relpath(echallan_script, scripts_dir),
            enabled=True,
        )

    end_time = datetime.now()
    write_run_summary(start_time, end_time)

    print("\n" + "=" * 70)
    print("🎉 Main pipeline finished")
    print(f"   Videos processed : {len(videos)}")
    print(f"   Elapsed          : {str(end_time - start_time).split('.')[0]}")
    print("=" * 70)


if __name__ == "__main__":
    main()


