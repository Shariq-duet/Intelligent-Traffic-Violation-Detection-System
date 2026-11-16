"""
Unified Master Dataset Builder: Seatbelt & Helmet
-------------------------------------------------
Orchestrates high-precision dataset extraction for both:
1. Seatbelt Dataset (Frontal cars only, strict windshield framing, anti-garbage filters)
2. Helmet Dataset (Motorcycle riders from both Front & Back views, headroom-safe padding)

Usage:
  # Extract both datasets from videos matching 'dataset' in their name:
  python scripts/batch_dataset_builder.py

  # Extract both datasets from all available videos in input/:
  python scripts/batch_dataset_builder.py --all-videos

  # Extract only seatbelt dataset:
  python scripts/batch_dataset_builder.py --target seatbelt

  # Extract only helmet dataset:
  python scripts/batch_dataset_builder.py --target helmet
"""

import sys
import os
import argparse

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from extract_seatbelt_dataset import extract_seatbelt_dataset
from extract_helmet_dataset import extract_helmet_dataset
from prelabel_datasets_label_studio import prelabel_dataset

# Fix Windows console encoding for Unicode/emojis
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def main():
    parser = argparse.ArgumentParser(description="Unified High-Precision Dataset Builder for Seatbelt & Helmet")
    parser.add_argument("--target", type=str, choices=["all", "seatbelt", "helmet"], default="all",
                        help="Which dataset to build: 'all', 'seatbelt', or 'helmet' (default: all)")
    parser.add_argument("--video-filter", type=str, default="dataset",
                        help="Filter input videos by name (default: 'dataset'). Use 'all' for all videos.")
    parser.add_argument("--all-videos", action="store_true",
                        help="Process all available videos in input/ regardless of name.")
    parser.add_argument("--seatbelt-sharpness", type=float, default=55.0,
                        help="Min Laplacian variance for seatbelt crops (default: 55.0)")
    parser.add_argument("--helmet-sharpness", type=float, default=60.0,
                        help="Min Laplacian variance for helmet crops (default: 60.0)")
    parser.add_argument("--max-crops", type=int, default=2,
                        help="Max crops per vehicle track ID (default: 2)")
    parser.add_argument("--frame-step", type=int, default=4,
                        help="Frame sampling step for trajectory pre-scan (default: 4)")
    parser.add_argument("--prelabel", action="store_true",
                        help="Automatically run YOLO models to pre-label extracted datasets for Label Studio")
    parser.add_argument("--conf", type=float, default=0.25,
                        help="Confidence cutoff for pre-labeling (default: 0.25)")
    args = parser.parse_args()

    v_filter = "all" if args.all_videos else args.video_filter

    print("\n" + "#" * 75)
    print("🚀 UNIFIED MASTER DATASET BUILDER (SEATBELT & HELMET)")
    print(f"Target Selection : {args.target.upper()}")
    print(f"Video Filter     : '{v_filter}'")
    print("#" * 75 + "\n")

    if args.target in ["all", "seatbelt"]:
        print("\n" + "=" * 70)
        print("STAGE 1: EXTRACTING SEATBELT FRONTAL DATASET")
        print("=" * 70)
        extract_seatbelt_dataset(
            video_filter=v_filter,
            min_sharpness=args.seatbelt_sharpness,
            frame_step=args.frame_step,
            max_crops_per_car=args.max_crops
        )

    if args.target in ["all", "helmet"]:
        print("\n" + "=" * 70)
        print("STAGE 2: EXTRACTING MOTORCYCLE HELMET DATASET")
        print("=" * 70)
        extract_helmet_dataset(
            video_filter=v_filter,
            min_sharpness=args.helmet_sharpness,
            frame_step=args.frame_step,
            max_crops_per_bike=args.max_crops
        )

    print("\n" + "#" * 75)
    print("✅ DATASET EXTRACTION PIPELINE FINISHED!")
    print("#" * 75 + "\n")

    if args.prelabel:
        print("\n" + "#" * 75)
        print("🏷️  AUTO PRE-LABELING FOR LABEL STUDIO")
        print("#" * 75 + "\n")
        project_root = os.path.normpath(os.path.join(SCRIPT_DIR, ".."))

        if args.target in ["all", "seatbelt"]:
            prelabel_dataset(
                dataset_name="seatbelt",
                images_dir=os.path.join(project_root, "output", "dataset_seatbelt", "images"),
                labels_dir=os.path.join(project_root, "output", "dataset_seatbelt", "labels"),
                json_path=os.path.join(project_root, "output", "dataset_seatbelt", "label_studio_seatbelt_import.json"),
                preview_dir=os.path.join(project_root, "output", "dataset_seatbelt", "previews"),
                zero_det_path=os.path.join(project_root, "output", "dataset_seatbelt", "zero_detections.txt"),
                model_path=os.path.join(project_root, "Models", "seatbelt.pt"),
                conf_thresh=args.conf,
                url_prefix="/data/local-files/?d=Intelligent-Traffic-Violation-Detection-System%2Foutput%2Fdataset_seatbelt%2Fimages%2F"
            )

        if args.target in ["all", "helmet"]:
            prelabel_dataset(
                dataset_name="helmet",
                images_dir=os.path.join(project_root, "output", "dataset_helmet", "images"),
                labels_dir=os.path.join(project_root, "output", "dataset_helmet", "labels"),
                json_path=os.path.join(project_root, "output", "dataset_helmet", "label_studio_helmet_import.json"),
                preview_dir=os.path.join(project_root, "output", "dataset_helmet", "previews"),
                zero_det_path=os.path.join(project_root, "output", "dataset_helmet", "zero_detections.txt"),
                model_path=os.path.join(project_root, "Models", "helmet.pt"),
                conf_thresh=args.conf,
                url_prefix="/data/local-files/?d=Intelligent-Traffic-Violation-Detection-System%2Foutput%2Fdataset_helmet%2Fimages%2F"
            )

        print("\n" + "#" * 75)
        print("🎉 ALL DATASETS EXTRACTED & PRE-LABELED READY FOR LABEL STUDIO!")
        print("#" * 75 + "\n")


if __name__ == "__main__":
    main()

