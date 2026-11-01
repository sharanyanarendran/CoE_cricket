"""
Tests for real YoloPoseEstimationService loading and inference.
"""

from __future__ import annotations

import json
from pathlib import Path
import jsonschema
import pytest

from ai.pose_estimation.weights import DEFAULT_YOLO_WEIGHTS, require_weights, PROJECT_ROOT
from ai.pose_estimation.yolo_pose import YoloPoseEstimationService

SCHEMA_PATH = PROJECT_ROOT / "contracts/pose_result.schema.json"
FIXTURE_VIDEO = PROJECT_ROOT / "tests/fixtures/real_person_clip.mp4"


def test_yolo_pose_loading_and_kpt_shape():
    weights_path = require_weights(DEFAULT_YOLO_WEIGHTS)
    assert weights_path.exists()

    service = YoloPoseEstimationService(weights=DEFAULT_YOLO_WEIGHTS)
    kpt_shape = getattr(service._model.model, "kpt_shape", None)
    assert list(kpt_shape) == [17, 3], f"Expected COCO-17 [17, 3], got {kpt_shape}"


def test_yolo_pose_real_inference():
    if not FIXTURE_VIDEO.exists():
        pytest.skip(f"Fixture video {FIXTURE_VIDEO} not found")

    service = YoloPoseEstimationService()
    result = service.estimate(FIXTURE_VIDEO, {"inference_mode": "PRODUCTION_LOCAL"})

    # Validate output structure
    assert result["keypoint_schema"] == "COCO_17"
    assert len(result["keypoint_names"]) == 17
    assert len(result["frames"]) > 0
    assert "quality" in result

    # Check that real keypoints were computed
    valid_frames = [f for f in result["frames"] if f["pose_valid"]]
    assert len(valid_frames) > 0, "Expected at least one valid pose frame from real person video"

    # Schema contract validation
    with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
        schema = json.load(f)
    jsonschema.validate(instance=result, schema=schema)
