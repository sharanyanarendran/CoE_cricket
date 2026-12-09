"""Imports manual clip-level labels from CSV and validates against spec vocabularies."""

import csv
from pathlib import Path
from typing import Any, Dict, List

VALID_ERROR_IDS = {
    "head_not_over_front_knee",
    "front_foot_misaligned",
    "insufficient_front_knee_flexion",
    "poor_balance_follow_through",
}


def import_csv_labels(csv_path: str) -> List[Dict[str, Any]]:
    """Imports and validates coach annotation rows from CSV."""
    p = Path(csv_path)
    if not p.exists():
        raise FileNotFoundError(f"Annotation CSV not found: {csv_path}")

    records: List[Dict[str, Any]] = []
    with open(p, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row_idx, row in enumerate(reader):
            clip_id = row.get("clip_id")
            annotator_id = row.get("annotator_id", "coach_1")
            if not clip_id:
                continue

            labels: Dict[str, int] = {}
            for err_id in VALID_ERROR_IDS:
                if err_id in row:
                    try:
                        labels[err_id] = int(row[err_id])
                    except ValueError:
                        labels[err_id] = 0

            records.append({
                "clip_id": clip_id,
                "annotator_id": annotator_id,
                "labels": labels,
                "impact_frame": int(row.get("impact_frame", 35)),
            })

    return records
