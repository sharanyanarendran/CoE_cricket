"""
Unit tests for ai/biomechanics/normalisation.py
Tests cover: COCO-17 lookup, keypoint filtering, handedness mirroring.
"""

from __future__ import annotations

import pytest

from ai.biomechanics.normalisation import (
    COCO_17_INDEX,
    COCO_17_NAMES,
    get_keypoint,
    keypoint_to_point2d,
    mirror_keypoint_name_for_handedness,
)
from ai.biomechanics.angles import Point2D


def _make_kp(name: str, x: float, y: float, conf: float, occluded: bool = False) -> dict:
    return {"name": name, "x_norm": x, "y_norm": y, "confidence": conf, "occluded": occluded}


def _make_full_keypoint_list(conf: float = 0.9) -> list[dict]:
    """Create a complete COCO-17 keypoint list with synthetic positions."""
    return [_make_kp(name, 0.5, 0.5, conf) for name in COCO_17_NAMES]


class TestCOCO17Schema:
    def test_exactly_17_keypoints(self):
        assert len(COCO_17_NAMES) == 17

    def test_index_matches_names(self):
        for i, name in enumerate(COCO_17_NAMES):
            assert COCO_17_INDEX[name] == i

    def test_required_cricket_keypoints_present(self):
        """All keypoints required for biomechanics rules must be present."""
        required = [
            "nose", "left_shoulder", "right_shoulder",
            "left_elbow", "right_elbow", "left_wrist", "right_wrist",
            "left_hip", "right_hip", "left_knee", "right_knee",
            "left_ankle", "right_ankle",
        ]
        for name in required:
            assert name in COCO_17_INDEX, f"Required keypoint '{name}' missing from COCO_17_INDEX"


class TestGetKeypoint:
    def test_retrieve_nose(self):
        kps = _make_full_keypoint_list()
        kp = get_keypoint(kps, "nose")
        assert kp is not None
        assert kp["name"] == "nose"

    def test_retrieve_right_ankle(self):
        kps = _make_full_keypoint_list()
        kp = get_keypoint(kps, "right_ankle")
        assert kp is not None
        assert kp["name"] == "right_ankle"

    def test_unknown_name_returns_none(self):
        kps = _make_full_keypoint_list()
        assert get_keypoint(kps, "bat_handle") is None  # Cricket-specific, never added

    def test_empty_list_returns_none(self):
        assert get_keypoint([], "nose") is None


class TestKeypointToPoint2D:
    def test_valid_keypoint_converts(self):
        kp = _make_kp("left_elbow", 0.6, 0.4, conf=0.85)
        pt = keypoint_to_point2d(kp)
        assert pt is not None
        assert isinstance(pt, Point2D)
        assert pt.x == pytest.approx(0.6)
        assert pt.y == pytest.approx(0.4)

    def test_none_keypoint_returns_none(self):
        assert keypoint_to_point2d(None) is None

    def test_occluded_keypoint_returns_none(self):
        kp = _make_kp("left_elbow", 0.6, 0.4, conf=0.85, occluded=True)
        assert keypoint_to_point2d(kp) is None

    def test_low_confidence_returns_none(self):
        kp = _make_kp("left_elbow", 0.6, 0.4, conf=0.2)  # below 0.3 threshold
        assert keypoint_to_point2d(kp) is None

    def test_exactly_threshold_confidence(self):
        """Confidence of exactly 0.3 should pass the >= check: 0.3 is not < 0.3."""
        kp = _make_kp("left_elbow", 0.6, 0.4, conf=0.3)
        assert keypoint_to_point2d(kp) is not None

    def test_missing_confidence_defaults_to_zero(self):
        """A keypoint without 'confidence' key defaults to 0.0, which is < 0.3."""
        kp = {"name": "left_elbow", "x_norm": 0.5, "y_norm": 0.5}
        assert keypoint_to_point2d(kp) is None


class TestMirrorKeypointNameForHandedness:
    def test_right_handed_no_mirror(self):
        assert mirror_keypoint_name_for_handedness("left_shoulder", "RIGHT") == "left_shoulder"

    def test_unknown_no_mirror(self):
        assert mirror_keypoint_name_for_handedness("left_elbow", "UNKNOWN") == "left_elbow"

    def test_left_handed_mirrors_left_to_right(self):
        assert mirror_keypoint_name_for_handedness("left_shoulder", "LEFT") == "right_shoulder"

    def test_left_handed_mirrors_right_to_left(self):
        assert mirror_keypoint_name_for_handedness("right_hip", "LEFT") == "left_hip"

    def test_symmetric_mirroring(self):
        """Mirroring twice returns the original name."""
        original = "left_knee"
        mirrored = mirror_keypoint_name_for_handedness(original, "LEFT")
        back = mirror_keypoint_name_for_handedness(mirrored, "LEFT")
        assert back == original

    def test_nose_not_mirrored(self):
        """Keypoints not in the mirror map (e.g. nose) are returned unchanged."""
        assert mirror_keypoint_name_for_handedness("nose", "LEFT") == "nose"

    def test_all_paired_keypoints_mirror_correctly(self):
        pairs = [
            ("left_shoulder", "right_shoulder"),
            ("left_elbow", "right_elbow"),
            ("left_wrist", "right_wrist"),
            ("left_hip", "right_hip"),
            ("left_knee", "right_knee"),
            ("left_ankle", "right_ankle"),
        ]
        for left_name, right_name in pairs:
            assert mirror_keypoint_name_for_handedness(left_name, "LEFT") == right_name
            assert mirror_keypoint_name_for_handedness(right_name, "LEFT") == left_name
