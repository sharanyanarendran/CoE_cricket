"""
Per-frame biomechanical feature extraction (2D image-plane, COCO-17).

Design rules
------------
* Coordinates are converted from normalised [0,1] back to an aspect-correct plane
  (x * W, y * H) BEFORE any angle is computed, so non-square frames do not distort angles.
* Every length-like output is divided by a body-size reference (torso height or leg length),
  so players of different heights are comparable. No raw pixel values leave this module.
* Front/back side is resolved from handedness: a RIGHT-handed batsman's front side is the
  LEFT side of the body (the existing project convention, see normalisation.py).
* A feature is None when any required keypoint is missing / low confidence.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ai.biomechanics.normalisation import COCO_17_INDEX

CONF_MIN = 0.3

FEATURE_DISPLAY = {
    "front_knee_flexion": "Front Knee Angle",
    "back_knee_flexion": "Back Knee Angle",
    "front_elbow_angle": "Front Elbow Angle",
    "back_elbow_angle": "Back Elbow Angle",
    "front_shoulder_angle": "Front Shoulder Angle",
    "back_shoulder_angle": "Back Shoulder Angle",
    "front_hip_angle": "Front Hip Angle",
    "back_hip_angle": "Back Hip Angle",
    "trunk_inclination": "Trunk Inclination from Vertical",
    "shoulder_line_tilt": "Shoulder Line Tilt",
    "hip_line_tilt": "Hip Line Tilt",
    "base_width_ratio": "Base Width / Leg Length",
    "stride_length_ratio": "Ankle Separation / Leg Length",
    "head_offset_front_ankle": "Head Offset vs Front Ankle (torso units)",
    "head_offset_hip": "Head Offset vs Hip Centre (torso units)",
    "balance_offset": "Hip Centre vs Base Midpoint (torso units)",
    "front_wrist_height": "Front Wrist Height vs Shoulder (torso units)",
}
FEATURE_UNIT = {
    k: ("degrees" if k.endswith(("flexion", "angle", "inclination", "tilt")) else "ratio")
    for k in FEATURE_DISPLAY
}
FEATURE_UNIT["front_wrist_height"] = "ratio"

# keypoints each feature needs (as side-resolved names; F_=front, B_=back)
_REQ = {
    "front_knee_flexion": ["F_hip", "F_knee", "F_ankle"],
    "back_knee_flexion": ["B_hip", "B_knee", "B_ankle"],
    "front_elbow_angle": ["F_shoulder", "F_elbow", "F_wrist"],
    "back_elbow_angle": ["B_shoulder", "B_elbow", "B_wrist"],
    "front_shoulder_angle": ["F_elbow", "F_shoulder", "F_hip"],
    "back_shoulder_angle": ["B_elbow", "B_shoulder", "B_hip"],
    "front_hip_angle": ["F_shoulder", "F_hip", "F_knee"],
    "back_hip_angle": ["B_shoulder", "B_hip", "B_knee"],
    "trunk_inclination": ["left_shoulder", "right_shoulder", "left_hip", "right_hip"],
    "shoulder_line_tilt": ["left_shoulder", "right_shoulder"],
    "hip_line_tilt": ["left_hip", "right_hip"],
    "base_width_ratio": ["left_ankle", "right_ankle", "left_hip", "left_knee", "right_hip", "right_knee"],
    "stride_length_ratio": ["left_ankle", "right_ankle", "left_hip", "left_knee", "right_hip", "right_knee"],
    "head_offset_front_ankle": ["nose", "F_ankle", "left_shoulder", "right_shoulder", "left_hip", "right_hip"],
    "head_offset_hip": ["nose", "left_shoulder", "right_shoulder", "left_hip", "right_hip"],
    "balance_offset": ["left_ankle", "right_ankle", "left_hip", "right_hip", "left_shoulder", "right_shoulder"],
    "front_wrist_height": ["F_wrist", "F_shoulder", "left_hip", "right_hip"],
}
ALL_FEATURES = list(_REQ.keys())


def side_map(handedness: str) -> dict[str, str]:
    """Front = left body side for RIGHT-handers (and UNKNOWN); mirrored for LEFT-handers."""
    front, back = ("right", "left") if handedness == "LEFT" else ("left", "right")
    return {"F": front, "B": back}


def frame_to_array(frame: dict, width: float, height: float) -> tuple[np.ndarray, np.ndarray]:
    """Return (17,2) aspect-correct coords and (17,) confidences; low-confidence -> NaN."""
    xy = np.full((17, 2), np.nan)
    conf = np.zeros(17)
    for kp in frame.get("keypoints", []):
        i = COCO_17_INDEX.get(kp["name"])
        if i is None:
            continue
        conf[i] = kp.get("confidence", 0.0)
        if kp.get("occluded", False) or conf[i] < CONF_MIN:
            continue
        xy[i] = (kp["x_norm"] * width, kp["y_norm"] * height)
    return xy, conf


def _angle(a, b, c) -> float | None:
    v1, v2 = a - b, c - b
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-9 or n2 < 1e-9:
        return None
    cosv = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return math.degrees(math.acos(cosv))


def _line_tilt(a, b) -> float:
    """Signed deviation (deg) of line a->b from horizontal, in [-90, 90]."""
    d = b - a
    ang = math.degrees(math.atan2(d[1], d[0]))
    while ang > 90:
        ang -= 180
    while ang < -90:
        ang += 180
    return ang


def compute_frame_features(
    xy: np.ndarray, conf: np.ndarray, handedness: str, torso_ref: float | None = None
) -> tuple[dict[str, float | None], dict[str, float]]:
    """
    Compute all features for one frame.
    Returns (features, feature_confidence). `torso_ref` is a stable torso height for the clip;
    if None the frame's own torso height is used.
    """
    sm = side_map(handedness)

    def idx(name: str) -> int:
        if name[:2] in ("F_", "B_"):
            name = f"{sm[name[0]]}_{name[2:]}"
        return COCO_17_INDEX[name]

    def pt(name):
        return xy[idx(name)]

    feats: dict[str, float | None] = {}
    fconf: dict[str, float] = {}

    def has(names):
        return all(not np.isnan(pt(n)[0]) for n in names)

    # body-size references
    sh_mid = hip_mid = None
    torso = torso_ref
    if has(["left_shoulder", "right_shoulder", "left_hip", "right_hip"]):
        sh_mid = (pt("left_shoulder") + pt("right_shoulder")) / 2
        hip_mid = (pt("left_hip") + pt("right_hip")) / 2
        if torso is None:
            torso = float(np.linalg.norm(sh_mid - hip_mid)) or None

    leg = None
    if has(["left_hip", "left_knee", "left_ankle", "right_hip", "right_knee", "right_ankle"]):
        legs = [
            np.linalg.norm(pt(f"{s}_hip") - pt(f"{s}_knee")) + np.linalg.norm(pt(f"{s}_knee") - pt(f"{s}_ankle"))
            for s in ("left", "right")
        ]
        leg = float(np.mean(legs)) or None

    for feat, req in _REQ.items():
        if not has(req):
            feats[feat] = None
            fconf[feat] = 0.0
            continue
        fconf[feat] = float(min(conf[idx(n)] for n in req))
        val: float | None = None
        if feat.endswith("_flexion") or feat.endswith("_elbow_angle") or feat.endswith("_shoulder_angle") or feat.endswith("_hip_angle"):
            a, b, c = (pt(n) for n in req)
            val = _angle(a, b, c)
        elif feat == "trunk_inclination":
            v = sh_mid - hip_mid
            val = math.degrees(math.atan2(abs(v[0]), -v[1])) if np.linalg.norm(v) > 1e-9 else None
            if val is not None and v[1] > 0:  # upside-down torso -> flag invalid
                val = None
        elif feat == "shoulder_line_tilt":
            val = _line_tilt(pt("left_shoulder"), pt("right_shoulder"))
        elif feat == "hip_line_tilt":
            val = _line_tilt(pt("left_hip"), pt("right_hip"))
        elif feat in ("base_width_ratio", "stride_length_ratio") and leg:
            val = float(abs(pt("left_ankle")[0] - pt("right_ankle")[0]) / leg) if feat == "base_width_ratio" \
                else float(np.linalg.norm(pt("left_ankle") - pt("right_ankle")) / leg)
        elif feat == "head_offset_front_ankle" and torso:
            val = float((pt("nose")[0] - pt("F_ankle")[0]) / torso)
        elif feat == "head_offset_hip" and torso:
            val = float((pt("nose")[0] - hip_mid[0]) / torso)
        elif feat == "balance_offset" and torso:
            base_mid = (pt("left_ankle")[0] + pt("right_ankle")[0]) / 2
            val = float((hip_mid[0] - base_mid) / torso)
        elif feat == "front_wrist_height" and torso:
            # positive = wrist above shoulder
            val = float((pt("F_shoulder")[1] - pt("F_wrist")[1]) / torso)
        feats[feat] = None if val is None or math.isnan(val) else round(float(val), 4)
        if feats[feat] is None:
            fconf[feat] = 0.0
    return feats, fconf


def robust_torso_height(frames: list[dict], width: float, height: float) -> float | None:
    """Median torso height over valid frames (stable across the clip)."""
    vals = []
    for f in frames:
        xy, _ = frame_to_array(f, width, height)
        if np.isnan(xy[[5, 6, 11, 12]]).any():
            continue
        vals.append(float(np.linalg.norm(xy[[5, 6]].mean(0) - xy[[11, 12]].mean(0))))
    return float(np.median(vals)) if vals else None


def smooth_series(values: list[float | None], window: int = 5) -> np.ndarray:
    """Interpolate gaps and moving-average smooth. Returns NaN-array if all missing."""
    arr = np.array([np.nan if v is None else v for v in values], dtype=float)
    ok = ~np.isnan(arr)
    if ok.sum() < 2:
        return arr
    arr = np.interp(np.arange(len(arr)), np.flatnonzero(ok), arr[ok])
    if window > 1 and len(arr) >= window:
        kernel = np.ones(window) / window
        pad = window // 2
        padded = np.pad(arr, pad, mode="edge")
        arr = np.convolve(padded, kernel, mode="valid")[: len(arr)]
    return arr


def compute_clip_features(pose_result: dict[str, Any], handedness: str) -> dict[str, Any]:
    """Per-frame features for the whole clip + torso reference."""
    w = float(pose_result.get("frame_width", 1.0))
    h = float(pose_result.get("frame_height", 1.0))
    frames = pose_result.get("frames", [])
    torso = robust_torso_height(frames, w, h)
    per_frame = []
    for f in frames:
        xy, conf = frame_to_array(f, w, h)
        feats, fconf = compute_frame_features(xy, conf, handedness, torso)
        per_frame.append({
            "frame_index": f["frame_index"],
            "timestamp_ms": f["timestamp_ms"],
            "features": feats,
            "confidence": fconf,
        })
    return {"torso_reference": torso, "frame_width": w, "frame_height": h, "frames": per_frame}
