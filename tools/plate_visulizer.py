import os
import pandas as pd

# Adjust the module name to match your main script's filename (without .py)
from plate_ocr_pipeline import (
    CSV_PATH,
    generate_html_visualizer,
    update_model_review_hub,
)


def rebuild_visualizer_from_csv(csv_path=CSV_PATH):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Existing CSV not found at: {csv_path}")

    df = pd.read_csv(csv_path).fillna("")
    records = []
    for _, row in df.iterrows():
        clean_text = str(row.get("clean_text", "")).strip()
        is_readable_val = row.get("is_readable", len(clean_text) >= 3)
        if isinstance(is_readable_val, str):
            is_readable = is_readable_val.strip().lower() in ("true", "1", "yes")
        else:
            is_readable = bool(is_readable_val)

        records.append({
            "vehicle_id": str(row.get("vehicle_id", "")),
            "category": str(row.get("category", "")),
            "crop_filename": str(row.get("crop_filename", "")),
            "rel_path": str(row.get("rel_path", "")),
            "det_conf": float(row.get("det_conf", 0.0) or 0.0),
            "ocr_conf": float(row.get("ocr_conf", 0.0) or 0.0),
            "raw_text": str(row.get("raw_text", "")),
            "clean_text": clean_text,
            "actual_text": str(row.get("actual_text", "")),
            "is_readable": is_readable,
        })

    generate_html_visualizer(records)
    update_model_review_hub(records)


if __name__ == "__main__":
    rebuild_visualizer_from_csv()