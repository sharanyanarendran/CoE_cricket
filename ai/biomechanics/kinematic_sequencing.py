"""
Kinematic Sequencing (Proximal-to-Distal Timing Lag) Engine.

Measures the kinetic chain timing order across a batting stroke:
  1. Front-Foot Plant (front ankle deceleration / stabilisation)
  2. Hip / Pelvis Shift (peak hip-centre translational velocity)
  3. Trunk Acceleration (peak shoulder-to-hip angular velocity)
  4. Peak Wrist Speed (distal bat-swing acceleration peak)

An ideal power-transfer sequence fires proximally-to-distally:
  Front-Foot Plant -> Hip Shift -> Trunk -> Wrists.
Early hands (wrists peaking before hips/trunk) or disconnected timing show up clearly
in the lag profile even when static impact-frame angles look acceptable.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ai.biomechanics.features import frame_to_array, robust_torso_height, smooth_series


def _speed_series(points: np.ndarray, fps: float, torso: float) -> np.ndarray:
    n = len(points)
    if n < 3:
        return np.zeros(n)
    cols = []
    for k in range(2):
        s = smooth_series(list(points[:, k]), 3)
        if np.isnan(s).all():
            return np.zeros(n)
        cols.append(s)
    sm = np.stack(cols, axis=1)
    sp = np.linalg.norm(np.diff(sm, axis=0, prepend=sm[:1]), axis=1) * fps / max(torso, 1e-6)
    return np.nan_to_num(sp, nan=0.0)


def compute_kinematic_sequencing(
    pose_result: dict[str, Any],
    phase_segmentation: dict[str, Any],
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute proximal-to-distal kinetic chain timing peaks and inter-segment lags."""
    frames = pose_result.get("frames", [])
    fps = float(pose_result.get("fps") or (context or {}).get("fps") or 30.0)
    n = len(frames)
    if n < 8:
        return {
            "valid": False,
            "pattern": "INSUFFICIENT_FRAMES",
            "sequencing_score": None,
            "summary": "Clip too short to measure kinetic-chain sequencing.",
            "events": [],
            "lags_ms": {},
        }

    w = float(pose_result.get("frame_width", 1.0))
    h = float(pose_result.get("frame_height", 1.0))
    torso = robust_torso_height(frames, w, h)
    if not torso:
        return {
            "valid": False,
            "pattern": "MISSING_TORSO",
            "sequencing_score": None,
            "summary": "Torso keypoints unavailable for kinematic sequencing.",
            "events": [],
            "lags_ms": {},
        }

    handed = (context or {}).get("batsman_handedness", "RIGHT")
    front_ankle_idx = 16 if handed == "LEFT" else 15  # COCO-17: 15=left_ankle, 16=right_ankle

    ankle_xy = np.full((n, 2), np.nan)
    hip_xy = np.full((n, 2), np.nan)
    trunk_angle = np.full(n, np.nan)
    wrist_xy = np.full((n, 2), np.nan)

    for i, f in enumerate(frames):
        xy, _ = frame_to_array(f, w, h)
        ankle_xy[i] = xy[front_ankle_idx]
        if not np.isnan(xy[[11, 12]]).any():
            hip_xy[i] = xy[[11, 12]].mean(0)
        if not np.isnan(xy[[5, 6, 11, 12]]).any():
            sh = xy[[5, 6]].mean(0)
            hp = xy[[11, 12]].mean(0)
            v = sh - hp
            trunk_angle[i] = float(np.degrees(np.arctan2(v[0], -v[1])))
        wrists = [xy[idx] for idx in (9, 10) if not np.isnan(xy[idx]).any()]
        if wrists:
            wrist_xy[i] = np.mean(wrists, axis=0)

    ar = phase_segmentation.get("analysed_frame_range") or [0, n - 1]
    a = max(0, int(ar[0]))
    b = min(n - 1, int(ar[1]))
    if b - a < 6:
        a, b = 0, n - 1

    ankle_sp = _speed_series(ankle_xy[a:b + 1], fps, torso)
    hip_sp = _speed_series(hip_xy[a:b + 1], fps, torso)
    wrist_sp = _speed_series(wrist_xy[a:b + 1], fps, torso)

    ta_sm = smooth_series(list(trunk_angle[a:b + 1]), 3)
    trunk_vel = np.abs(np.diff(np.nan_to_num(ta_sm, nan=0.0), prepend=np.nan_to_num(ta_sm[:1], nan=0.0))) * fps

    wrist_peak_local = int(np.argmax(wrist_sp))
    # Search proximal segments up to slightly past wrist peak so early-hands errors are still detected
    search_end = min(len(wrist_sp), wrist_peak_local + max(2, int(0.15 * fps)))

    hip_peak_local = int(np.argmax(hip_sp[:search_end])) if search_end > 0 else 0
    trunk_peak_local = int(np.argmax(trunk_vel[:search_end])) if search_end > 0 else 0

    # Front-foot plant: peak front-ankle speed prior to (or around) hip shift, then settling
    ankle_peak_local = int(np.argmax(ankle_sp[:max(1, min(len(ankle_sp), wrist_peak_local + 1))]))

    def to_event(key: str, label: str, local_idx: int, peak_val: float, unit: str) -> dict[str, Any]:
        g_idx = a + local_idx
        ts = round(g_idx / fps * 1000.0, 1)
        return {
            "segment": key,
            "label": label,
            "frame_index": int(g_idx),
            "timestamp_ms": ts,
            "peak_velocity": round(float(peak_val), 2),
            "unit": unit,
        }

    events = [
        to_event("front_foot_plant", "Front-Foot Drive", ankle_peak_local, float(ankle_sp[ankle_peak_local]), "torso/s"),
        to_event("hip_shift", "Pelvis / Hip Shift", hip_peak_local, float(hip_sp[hip_peak_local]), "torso/s"),
        to_event("trunk_rotation", "Trunk Acceleration", trunk_peak_local, float(trunk_vel[trunk_peak_local]), "deg/s"),
        to_event("wrist_whip", "Peak Wrist Speed", wrist_peak_local, float(wrist_sp[wrist_peak_local]), "torso/s"),
    ]

    t_foot = events[0]["timestamp_ms"]
    t_hip = events[1]["timestamp_ms"]
    t_trunk = events[2]["timestamp_ms"]
    t_wrist = events[3]["timestamp_ms"]

    lags = {
        "foot_to_hip_ms": round(t_hip - t_foot, 1),
        "hip_to_trunk_ms": round(t_trunk - t_hip, 1),
        "trunk_to_wrist_ms": round(t_wrist - t_trunk, 1),
        "hip_to_wrist_ms": round(t_wrist - t_hip, 1),
        "foot_to_wrist_ms": round(t_wrist - t_foot, 1),
    }

    # Evaluate proximal-to-distal sequencing quality
    ordered_pairs = [
        (t_foot <= t_hip + 35.0, 25.0),
        (t_hip <= t_trunk + 35.0, 25.0),
        (t_trunk <= t_wrist + 25.0, 25.0),
        (20.0 <= (t_wrist - t_hip) <= 280.0, 25.0),
    ]
    score = sum(pts for ok, pts in ordered_pairs if ok)
    # Continuous bonus/penalty for hip-to-wrist lag smoothness
    if t_wrist < t_hip - 20.0:
        pattern = "EARLY_HANDS"
        summary = (
            f"Hands peaked {abs(lags['hip_to_wrist_ms']):.0f} ms BEFORE pelvis shift — "
            "casting the bat early reduces power transfer and opens an outside-edge gap."
        )
    elif t_wrist - t_hip > 300.0:
        pattern = "DISCONNECTED_TIMING"
        summary = (
            f"Long {lags['hip_to_wrist_ms']:.0f} ms delay between hip shift and wrist acceleration — "
            "lower-body momentum dissipates before bat impact."
        )
    elif score >= 75.0:
        pattern = "IDEAL_PROXIMAL_TO_DISTAL"
        summary = (
            f"Efficient proximal-to-distal kinetic chain: hips lead wrists by {max(0.0, lags['hip_to_wrist_ms']):.0f} ms "
            "with clean ground-up energy transfer."
        )
    else:
        pattern = "PARTIAL_SEQUENCE"
        summary = (
            f"Segments fired in slightly compressed order (hip-to-wrist lag {lags['hip_to_wrist_ms']:.0f} ms); "
            "focus on planting the front foot before releasing the hands."
        )

    return {
        "valid": True,
        "pattern": pattern,
        "sequencing_score": round(float(score), 1),
        "summary": summary,
        "events": events,
        "lags_ms": lags,
    }
