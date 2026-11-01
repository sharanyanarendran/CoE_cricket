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
