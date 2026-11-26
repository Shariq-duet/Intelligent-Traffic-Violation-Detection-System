# Tools Directory

This directory contains standalone utility scripts, dataset preparation tools, benchmark experiments, visualizer builders, and archived modules moved from `scripts/` to maintain a lean active pipeline in `scripts/`.

Moved on: **2026-11-19**

---

## 1. Windscreen Study Suite (`tools/windscreen_study/`)

| Filename | Folder | Description |
| :--- | :--- | :--- |
| `windscreen_state.py` | `tools/windscreen_study/` | Defines WindscreenState and WindscreenTracker classes for bounding box estimation and tracking across video frames. |
| `windscreen_classification.py` | `tools/windscreen_study/` | Classifies windscreen visibility and lighting conditions from vehicle crops. |
| `windscreen_labeller.py` | `tools/windscreen_study/` | CLI interactive tool for labeling windscreen regions across vehicle tracks and saving configuration. |
| `derive_track_labels.py` | `tools/windscreen_study/` | Utility aggregating frame-level windscreen observations into unified vehicle track-level labels. |
| `test_windscreen_state.py` | `tools/windscreen_study/` | Unit test suite for windscreen state estimation and visibility heuristics. |
| `test_labeller_and_aggregation.py` | `tools/windscreen_study/` | Unit test suite for windscreen labeling workflows and aggregation logic. |

---

## 2. Standalone Runners & Superseded Batch Scripts (`tools/`)

| Filename | Folder | Description |
| :--- | :--- | :--- |
| `pipeline_rickshaw_overloading_batch.py` | `tools/` | Batch processing pipeline for detecting rickshaw overloading across video tracks. |
| `pipeline_triple_riding_batch.py` | `tools/` | Batch processing pipeline for detecting motorcycle triple-riding across video tracks. |
| `run_rickshaw_overloading_all_videos.py` | `tools/` | Runner script executing rickshaw overloading detection over all input videos. |
| `run_evening_object_detection.py` | `tools/` | Experimental runner evaluating YOLO vehicle detection under evening lighting conditions. |
| `run_clean_rickshaw_pipeline.py` | `tools/` | Pipeline extracting full-view rickshaw crops with screen-edge boundary guards and proportional padding. |
| `run_bike_overloading_all_crops.py` | `tools/` | Runner script evaluating motorcycle overloading detection across all cropped bike images. |

---

## 3. Visualizer and Report Builders (`tools/`)

| Filename | Folder | Description |
| :--- | :--- | :--- |
| `build_raw_rickshaw_visualizer.py` | `tools/` | Generates an interactive HTML dashboard displaying unannotated, clean rickshaw crops for inspection. |
| `rebuild_pure_seatbelt_visualizer.py` | `tools/` | Generates an interactive HTML review dashboard for pure seatbelt violation detection without glare gating. |
| `build_full_audit_visualizers.py` | `tools/` | Builds monolithic audit visualizer dashboards for violation categories across video runs. |
| `challan_audit_visualizer.py` | `tools/` | Generates interactive HTML dashboard for reviewing traffic violation challans. |
| `model_audit_visualizer.py` | `tools/` | Generates interactive visualizer for auditing model detection bounding boxes and confidences. |
| `generate_plate_comparison_html.py` | `tools/` | Generates HTML comparison view contrasting Model A and Model B license plate detections. |
| `generate_seatbelt_gated_visualizer.py` | `tools/` | Legacy visualizer builder for glare-gated seatbelt detection outputs. |
| `upgrade_helmet_seatbelt_visualizers.py` | `tools/` | Upgrades legacy helmet and seatbelt HTML visualizers to latest review dashboard styling. |
| `update_seatbelt_visualizer_active.py` | `tools/` | Updates active seatbelt review dashboard with latest evaluation crops. |
| `update_triple_riding_visualizer.py` | `tools/` | Updates motorcycle triple-riding visualizer dashboard with newly classified tracks. |
| `annotate_helmet_and_seatbelt_crops.py` | `tools/` | Overlays model prediction bounding boxes and labels onto helmet and seatbelt image crops. |

---

## 4. Dataset Preparation & Pre-labeling Tools (`tools/`)

| Filename | Folder | Description |
| :--- | :--- | :--- |
| `batch_dataset_builder.py` | `tools/` | Orchestrates extraction and preparation of dataset batches for Label Studio import. |
| `batch_dataset_extractor.py` | `tools/` | Extracts image crops from videos in batch mode for dataset building. |
| `build_kaggle_helmet_dataset.py` | `tools/` | Downloads, unpacks, and formats Kaggle helmet detection dataset for YOLO training. |
| `build_kaggle_plate_dataset.py` | `tools/` | Downloads, unpacks, and formats Kaggle license plate dataset for training. |
| `extract_helmet_dataset.py` | `tools/` | Extracts and organizes motorcycle and helmet crops from video tracks for training data. |
| `extract_seatbelt_dataset.py` | `tools/` | Extracts and organizes car windscreen crops from video tracks for training data. |
| `prelabel_datasets_label_studio.py` | `tools/` | Pre-annotates extracted crops with model predictions to prepare Label Studio tasks. |
| `prelabel_plates_label_studio.py` | `tools/` | Pre-annotates cropped license plate images for Label Studio review. |

---

## 5. Benchmarks and Experiments (`tools/`)

| Filename | Folder | Description |
| :--- | :--- | :--- |
| `benchmark_plate_models.py` | `tools/` | Benchmarks inference speed, precision, and recall between competing license plate models. |
| `benchmark_shutter_vs_normal.py` | `tools/` | Evaluates detection and OCR performance differences between high shutter speed and standard footage. |
| `generate_helmet_predictions_and_gallery.py` | `tools/` | Runs helmet detector over test set and generates HTML visual gallery of predictions. |
| `verify_phase_a.py` | `tools/` | Verifies integrity and completion of Phase A pipeline outputs and CSV records. |

---

## 6. Scratch Files (`tools/`)

| Filename | Folder | Description |
| :--- | :--- | :--- |
| `test_rickshaw_clean.py` | `tools/` | Scratch test script verifying multi-view rickshaw crop coordinates and aspect ratios. |
| `plate_summary.py` | `tools/` | Scratch summary utility computing OCR detection and readability counts from plate CSVs. |
| `debug_env.py` | `tools/` | Diagnostic script checking Python environment, CUDA availability, and installed package versions. |
| `plate_visulizer.py` | `tools/` | Typo-named duplicate of plate_visualizer.py (superseded). |
