"""
FullBiomechanicsCalculator: phase-aware 2D biomechanics over the whole clip.

For every phase and every feature a representative value (median over valid frames in the phase)
is emitted with confidence and an evidence frame. Metric ids are `<feature>__<PHASE>`; two legacy
ids used by the frozen rules (front_elbow_angle_at_execution, front_knee_flexion_at_stride)
are emitted as aliases so existing contract consumers keep working.
Per-frame feature JSON is attached under `per_frame_features`.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ai.biomechanics.calculator import DIMENSIONALITY_NOTICE
from ai.biomechanics.features import (
    ALL_FEATURES, FEATURE_DISPLAY, FEATURE_UNIT, compute_clip_features,
)
from ai.interfaces import IBiomechanicsService

LEGACY_ALIASES = {
    "front_elbow_angle__SHOT_EXECUTION": "front_elbow_angle_at_execution",
    "front_knee_flexion__STRIDE": "front_knee_flexion_at_stride",
}
MIN_FRAME_CONF = 0.3
MIN_VALID_FRAMES_IN_PHASE = 2
CAMERA_OK_FOR_ANGLES = {"SIDE_ON_OFF_SIDE", "SIDE_ON_LEG_SIDE", "OBLIQUE_45", "UNSPECIFIED"}


def compute_head_stability_index(
    pose_result: dict[str, Any],
    phase_segmentation: dict[str, Any],
    torso_ref_px: float | None,
) -> dict[str, Any]:
    """Detrended vertical head stillness (normalized RMS) across STRIDE -> SHOT_EXECUTION.

    Lower values indicate a quieter, more level head through contact (ideal < 0.06).
    """
    base = {
        "metric_id": "head_stability_index__STRIDE",
        "feature": "head_stability_index",
        "display_name": "Head Stability Index (Stride → Impact)",
        "unit": "normalized_rms",
        "dimensionality_class": "MEASURABLE_2D",
        "phase_measured": "STRIDE",
    }
    frames = pose_result.get("frames", [])
    h = float(pose_result.get("frame_height", 1.0) or 1.0)
    if not frames or not torso_ref_px or torso_ref_px <= 1e-3:
        return {**base, "value": None, "confidence": 0.0, "valid": False,
                "invalidity_reason": "Torso reference or frames unavailable for head stability."}

    phases = {p["phase_name"]: p for p in phase_segmentation.get("phases", []) if p.get("phase_valid")}
    stride_p = phases.get("STRIDE")
    exec_p = phases.get("SHOT_EXECUTION")
    if stride_p and exec_p:
        s_idx, e_idx = int(stride_p["start_frame"]), int(exec_p["end_frame"])
    elif exec_p:
        s_idx, e_idx = int(exec_p["start_frame"]), int(exec_p["end_frame"])
    elif stride_p:
        s_idx, e_idx = int(stride_p["start_frame"]), int(stride_p["end_frame"])
    else:
        return {**base, "value": None, "confidence": 0.0, "valid": False,
                "invalidity_reason": "Stride/execution phase unavailable for head stability."}

    by_idx = {f["frame_index"]: f for f in frames}
    ys: list[float] = []
    confs: list[float] = []
    for idx in range(s_idx, e_idx + 1):
        f = by_idx.get(idx)
        if not f:
            continue
        nose = next((k for k in f.get("keypoints", []) if k.get("name") == "nose"), None)
        if nose and not nose.get("occluded") and float(nose.get("confidence", 0.0)) >= 0.25:
            ys.append(float(nose["y_norm"]) * h)
            confs.append(float(nose["confidence"]))

    if len(ys) < 3:
        return {**base, "value": None, "confidence": 0.0, "valid": False,
                "invalidity_reason": "Head keypoint missing across stride-to-impact window."}

    y_arr = np.array(ys, dtype=np.float64)
    t = np.linspace(0.0, 1.0, len(y_arr))
    slope, intercept = np.polyfit(t, y_arr, 1)
    residuals = y_arr - (slope * t + intercept)
    rms_px = float(np.sqrt(np.mean(residuals ** 2)))
    norm_rms = rms_px / float(torso_ref_px)
    return {
        **base,
        "value": round(norm_rms, 4),
        "confidence": round(float(np.mean(confs)), 3),
        "valid": True,
        "frames_used": len(ys),
        "notes": "Lower is steadier (ideal < 0.06 torso units).",
    }


class FullBiomechanicsCalculator(IBiomechanicsService):
    def calculate(
        self,
        pose_result: dict[str, Any],
        phase_segmentation: dict[str, Any],
        context: dict[str, Any],
    ) -> dict[str, Any]:
        handedness = context.get("batsman_handedness", "UNKNOWN")
        camera_view = context.get("camera_view", "UNSPECIFIED")
        clip = compute_clip_features(pose_result, handedness)
        per_frame = clip["frames"]
        by_index = {f["frame_index"]: f for f in per_frame}

        metrics: list[dict[str, Any]] = []
        camera_note = None
        if camera_view == "FRONT_ON":
            camera_note = "Front-on view: sagittal-plane angles (knee/hip/trunk lean) are unreliable."

        for phase in phase_segmentation.get("phases", []):
            if not phase.get("phase_valid", False):
                continue
            s, e = phase["start_frame"], phase["end_frame"]
            window = [by_index[i] for i in range(s, e + 1) if i in by_index]
            for feat in ALL_FEATURES:
                vals = [
                    (f["features"][feat], f["confidence"][feat], f["frame_index"])
                    for f in window
                    if f["features"].get(feat) is not None and f["confidence"][feat] >= MIN_FRAME_CONF
                ]
                metric_id = f"{feat}__{phase['phase_name']}"
                base = {
                    "metric_id": metric_id,
                    "feature": feat,
                    "display_name": f"{FEATURE_DISPLAY[feat]} ({phase['phase_name'].replace('_', ' ').title()})",
                    "unit": FEATURE_UNIT[feat],
                    "dimensionality_class": (
                        "ESTIMATED_PROJECTION" if camera_view == "FRONT_ON" or feat.endswith("tilt")
                        else "MEASURABLE_2D"
                    ),
                    "phase_measured": phase["phase_name"],
                }
                if len(vals) < MIN_VALID_FRAMES_IN_PHASE:
                    metrics.append({
                        **base, "value": None, "confidence": 0.0, "valid": False,
                        "invalidity_reason": "Required keypoints not visible with sufficient confidence in this phase.",
                    })
                    continue
                arr = np.array([v[0] for v in vals])
                median = float(np.median(arr))
                ev = min(vals, key=lambda v: abs(v[0] - median))
                metric = {
                    **base,
                    "value": round(median, 2),
                    "min_value": round(float(arr.min()), 2),
                    "max_value": round(float(arr.max()), 2),
                    "confidence": round(float(np.mean([v[1] for v in vals])), 3),
                    "valid": True,
                    "evidence_frame_index": int(ev[2]),
                    "evidence_timestamp_ms": by_index[ev[2]]["timestamp_ms"],
                    "frames_used": len(vals),
                }
                if camera_note and base["dimensionality_class"] == "ESTIMATED_PROJECTION":
                    metric["notes"] = camera_note
                metrics.append(metric)
                alias = LEGACY_ALIASES.get(metric_id)
                if alias:
                    metrics.append({**metric, "metric_id": alias})

        # Add CCVR Head Stability Index (additive, preserves all existing metrics & aliases)
        head_stab = compute_head_stability_index(pose_result, phase_segmentation, clip.get("torso_reference"))
        metrics.append(head_stab)

        return {
            "dimensionality_notice": DIMENSIONALITY_NOTICE,
            "measurement_basis": "NORMALIZED_LIMB_RATIOS",
            "normalization_reference": {
                "type": "TORSO_HEIGHT",
                "pixel_length": round(float(clip["torso_reference"] or 1.0), 3),
                "frame_index_used": -1,
            },
            "batsman_handedness": handedness,
            "camera_view": camera_view,
            "metrics": metrics,
            "player_calibration": {
                "height_cm": context.get("player_height_cm"),
                "weight_kg": context.get("player_weight_kg"),
                "note": "Ratios are normalised by torso/leg length; height recorded for cohort analysis only.",
            },
            "per_frame_features": per_frame,
        }
