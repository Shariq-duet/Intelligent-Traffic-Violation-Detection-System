"""
Test Full-View Rickshaw Extraction on a single video (shutter back.mp4)
to verify that crops are perfectly centered, well-padded, and not zoomed in.
"""
import os
import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

MODEL_DETECTION = "Models/object_detection.pt"
MODEL_PERSON = "Models/yolov8m.pt"
TEST_VIDEO = "input/shutter back.mp4"
TEST_OUT = "output/test_rickshaw_clean"

os.makedirs(TEST_OUT, exist_ok=True)

detector = YOLO(MODEL_DETECTION)
cap = cv2.VideoCapture(TEST_VIDEO)
orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

small_w = 640
small_h = int(orig_h * (640.0 / orig_w))
if small_h % 32 != 0:
    small_h = ((small_h // 32) + 1) * 32
scale_x = small_w / orig_w
scale_y = small_h / orig_h
inv_scale_x = 1.0 / scale_x
inv_scale_y = 1.0 / scale_y

margin_left = int(orig_w * 0.04)
margin_right = int(orig_w * 0.96)
margin_top = int(orig_h * 0.05)
margin_bottom = int(orig_h * 0.95)

candidates = {} # tid -> list of candidates

frame_idx = 0
frame_step = 5
scan_limit = min(total_frames, 600) # Scan first 600 frames for quick test

print(f"Scanning {TEST_VIDEO} ({orig_w}x{orig_h}, {scan_limit} frames)...")

while frame_idx < scan_limit:
    ret = cap.grab()
    if not ret:
        break
    frame_idx += 1
    if frame_idx % frame_step != 0:
        continue

    ret, frame = cap.retrieve()
    if not ret or frame is None:
        continue

    small = cv2.resize(frame, (small_w, small_h))
    results = detector.track(
        small,
        tracker="botsort.yaml",
        persist=True,
        conf=0.25,
        classes=[5],
        verbose=False
    )

    if not results or len(results) == 0 or results[0].boxes is None or results[0].boxes.id is None:
        continue

    boxes = results[0].boxes
    tids = boxes.id.cpu().numpy().astype(int)
    coords = boxes.xyxy.cpu().numpy()

    for box, tid in zip(coords, tids):
        if tid <= 0:
            continue
        x1 = int(box[0] * inv_scale_x)
        y1 = int(box[1] * inv_scale_y)
        x2 = int(box[2] * inv_scale_x)
        y2 = int(box[3] * inv_scale_y)
        bw = x2 - x1
        bh = y2 - y1

        # Border guard
        if x1 <= margin_left or x2 >= margin_right or y1 <= margin_top or y2 >= margin_bottom:
            continue

        # Dimension guard
        if bw < 140 or bh < 140 or bw > 1800 or bh > 1800:
            continue
        aspect = bw / max(1, bh)
        if aspect < 0.45 or aspect > 1.80:
            continue

        pad_x = int(bw * 0.15)
        pad_y = int(bh * 0.15)
        x1p = max(0, x1 - pad_x)
        x2p = min(orig_w, x2 + pad_x)
        y1p = max(0, y1 - pad_y)
        y2p = min(orig_h, y2 + pad_y)

        crop = frame[y1p:y2p, x1p:x2p]
        if crop.size == 0:
            continue

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        sh = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        if sh < 25.0:
            continue

        area = bw * bh
        score = area * np.sqrt(sh)

        if tid not in candidates:
            candidates[tid] = []
        candidates[tid].append({
            "frame_idx": frame_idx,
            "crop": crop.copy(),
            "score": score,
            "box": (x1, y1, x2, y2),
            "pad_box": (x1p, y1p, x2p, y2p),
            "bw": bw,
            "bh": bh,
            "sharpness": sh
        })

cap.release()
print(f"Tracking complete. Found {len(candidates)} rickshaw tracks with valid candidates.")

# Select best 3 temporally spaced crops per track
saved_count = 0
for tid, cand_list in sorted(candidates.items()):
    cand_list.sort(key=lambda c: c["score"], reverse=True)
    selected = []
    for c in cand_list:
        if all(abs(c["frame_idx"] - s["frame_idx"]) >= 15 for s in selected):
            selected.append(c)
            if len(selected) == 3:
                break
    
    selected.sort(key=lambda s: s["frame_idx"])
    for idx, s in enumerate(selected, 1):
        fname = f"test_rickshaw_id{tid}_view{idx}_f{s['frame_idx']}.jpg"
        fpath = os.path.join(TEST_OUT, fname)
        cv2.imwrite(fpath, s["crop"])
        saved_count += 1
        ch, cw = s["crop"].shape[:2]
        print(f"Saved: {fname} | Box: {s['bw']}x{s['bh']} -> Crop: {cw}x{ch} | Sharpness: {s['sharpness']:.1f}")

print(f"\nTotal test crops saved: {saved_count}")
