"""
Normalization utilities for CricLens biomechanics.
Ensures no raw pixel values are returned in output.
"""

from __future__ import annotations

from ai.biomechanics.angles import Point2D, magnitude, vector_from_points


COCO_17_NAMES = [
    "nose",           # 0
    "left_eye",       # 1
    "right_eye",      # 2
    "left_ear",       # 3
    "right_ear",      # 4
    "left_shoulder",  # 5
    "right_shoulder", # 6
    "left_elbow",     # 7
    "right_elbow",    # 8
    "left_wrist",     # 9
    "right_wrist",    # 10
    "left_hip",       # 11
    "right_hip",      # 12
    "left_knee",      # 13
    "right_knee",     # 14
    "left_ankle",     # 15
    "right_ankle",    # 16
]

COCO_17_INDEX = {name: i for i, name in enumerate(COCO_17_NAMES)}


def get_keypoint(keypoints: list[dict], name: str) -> dict | None:
    """Retrieve a keypoint by name from a COCO-17 keypoint list."""
    idx = COCO_17_INDEX.get(name)
    if idx is None:
        return None
    return keypoints[idx] if idx < len(keypoints) else None


def keypoint_to_point2d(kp: dict | None) -> Point2D | None:
    """Convert a keypoint dict to Point2D. Returns None if keypoint is None or occluded."""
    if kp is None:
        return None
    if kp.get("occluded", False):
        return None
    if kp.get("confidence", 0.0) < 0.3:
        return None
    return Point2D(x=kp["x_norm"], y=kp["y_norm"])


def mirror_keypoint_name_for_handedness(
    keypoint_name: str,
    handedness: str,
) -> str:
    """
    Mirror left/right keypoint labels for left-handed batsmen.
    A left-handed batter's front arm corresponds to right_* keypoints in COCO.
    """
    if handedness != "LEFT":
        return keypoint_name
    mirror_map = {
        "left_shoulder": "right_shoulder",
        "right_shoulder": "left_shoulder",
        "left_elbow": "right_elbow",
        "right_elbow": "left_elbow",
        "left_wrist": "right_wrist",
        "right_wrist": "left_wrist",
        "left_hip": "right_hip",
        "right_hip": "left_hip",
        "left_knee": "right_knee",
        "right_knee": "left_knee",
        "left_ankle": "right_ankle",
        "right_ankle": "left_ankle",
    }
    return mirror_map.get(keypoint_name, keypoint_name)
