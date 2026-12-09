"""Unit tests for criclens_labeling tools."""

from pathlib import Path
import pytest

from criclens_contracts.models import CaptureMetadata
from criclens_labeling.annotator_agreement import compute_annotator_agreement
from criclens_labeling.export_preannotations import export_preannotations_to_json
from criclens_labeling.import_labels import import_csv_labels


def test_export_preannotations(tmp_path: Path) -> None:
    out_json = str(tmp_path / "preannot.json")
    meta = CaptureMetadata(height_cm=175.0, handedness="right")
    res = export_preannotations_to_json("dummy.mp4", out_json, meta, backend="synthetic")

    assert Path(out_json).exists()
    assert "phases" in res
    assert "preliminary_features" in res
    assert res["total_frames"] == 60


def test_import_csv_and_kappa(tmp_path: Path) -> None:
    csv_file = tmp_path / "annotations.csv"
    csv_content = """clip_id,annotator_id,head_not_over_front_knee,front_foot_misaligned,insufficient_front_knee_flexion,poor_balance_follow_through
clip_01,coach_a,0,0,1,0
clip_01,coach_b,0,0,1,0
clip_02,coach_a,1,0,0,1
clip_02,coach_b,1,0,0,1
clip_03,coach_a,0,1,0,0
clip_03,coach_b,0,1,0,0
"""
    csv_file.write_text(csv_content, encoding="utf-8")

    rows = import_csv_labels(str(csv_file))
    assert len(rows) == 6

    report = compute_annotator_agreement(rows, "coach_a", "coach_b")
    assert report.num_clips == 3
    assert report.mean_kappa == 1.0
    assert report.overall_quality == "APPROVED"
