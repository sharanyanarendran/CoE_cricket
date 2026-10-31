"""
MockPoseEstimationService: Deterministic COCO-17 pose mock for testing.
Returns synthetic keypoint data without any ML model dependency.
keypoint_schema is always COCO_17.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ai.biomechanics.normalisation import COCO_17_NAMES
from ai.interfaces import IPoseEstimationService

# Synthetic keypoint positions for a right-handed batsman in an upright stance
# Values are normalized [0, 1] within a 480x480 frame (image-plane coordinates)
_SYNTHETIC_KEYPOINTS_RIGHT_HANDED = {
    "nose":           (0.50, 0.08),
    "left_eye":       (0.52, 0.07),
    "right_eye":      (0.48, 0.07),
    "left_ear":       (0.54, 0.08),
    "right_ear":      (0.46, 0.08),
    "left_shoulder":  (0.58, 0.20),
    "right_shoulder": (0.42, 0.20),
    "left_elbow":     (0.65, 0.33),
    "right_elbow":    (0.35, 0.33),
    "left_wrist":     (0.68, 0.46),
    "right_wrist":    (0.32, 0.46),
    "left_hip":       (0.55, 0.50),
    "right_hip":      (0.45, 0.50),
    "left_knee":      (0.56, 0.68),
    "right_knee":     (0.44, 0.68),
    "left_ankle":     (0.56, 0.87),
    "right_ankle":    (0.44, 0.87),
}


def _make_keypoints(confidence: float = 0.88) -> list[dict]:
    """Generate a synthetic COCO-17 keypoint list."""
    kps = []
    for name in COCO_17_NAMES:
        x, y = _SYNTHETIC_KEYPOINTS_RIGHT_HANDED[name]
        kps.append({
            "name": name,
            "x_norm": x,
            "y_norm": y,
            "confidence": confidence,
            "occluded": False,
        })
    return kps


class MockPoseEstimationService(IPoseEstimationService):
    """
    Deterministic mock that generates synthetic COCO-17 keypoint data.
    Returns the same pose for every frame with minor jitter for realism.
    keypoint_schema is always 'COCO_17'.
    """

    def __init__(
        self,
        num_frames: int = 60,
        fps: float = 30.0,
        pose_confidence: float = 0.88,
        keypoint_confidence: float = 0.88,
        force_low_confidence: bool = False,
    ):
        self._num_frames = num_frames
        self._fps = fps
        self._pose_confidence = pose_confidence
        self._keypoint_confidence = keypoint_confidence if not force_low_confidence else 0.1

    def estimate(self, video_path: Path, context: dict[str, Any]) -> dict[str, Any]:
        fps = context.get("fps", self._fps)
        frames = []
        for i in range(self._num_frames):
            timestamp_ms = (i / fps) * 1000.0
            frames.append({
                "frame_index": i,
                "timestamp_ms": round(timestamp_ms, 2),
                "pose_confidence": self._pose_confidence,
                "pose_valid": self._pose_confidence >= 0.5,
                "keypoints": _make_keypoints(self._keypoint_confidence),
            })
        return {
            "keypoint_schema": "COCO_17",
            "keypoint_names": COCO_17_NAMES,
            "frames": frames,
            "inference_mode": "MOCK",
        }
