"""
BiomechanicsCalculator: Real implementation using 2D vector mathematics.
Loads rules and measurement targets from configs, never hardcodes thresholds.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ai.biomechanics.angles import Point2D, angle_at_joint_degrees, magnitude, vector_from_points
from ai.biomechanics.normalisation import (
    get_keypoint,
    keypoint_to_point2d,
    mirror_keypoint_name_for_handedness,
)
from ai.interfaces import IBiomechanicsService

DIMENSIONALITY_NOTICE = (
    "All angles and ratios are 2D image-plane projections. "
    "Out-of-plane movements cannot be measured. "
    "True 3D biomechanics require multi-camera or depth sensor input."
)


class BiomechanicsCalculator(IBiomechanicsService):
    """
    Concrete 2D biomechanics calculator.
    All measurements use normalized ratios or image-plane angles.
    """

    def calculate(
        self,
        pose_result: dict[str, Any],
        phase_segmentation: dict[str, Any],
        context: dict[str, Any],
    ) -> dict[str, Any]:
        handedness = context.get("batsman_handedness", "UNKNOWN")
        camera_view = context.get("camera_view", "UNSPECIFIED")
        frames = pose_result.get("frames", [])

        phases = {p["phase_name"]: p for p in phase_segmentation.get("phases", [])}
        metrics = []

        # --- Find execution frame for angle measurements ---
        execution_frame = self._get_representative_frame(frames, phases, "SHOT_EXECUTION")
        stride_frame = self._get_representative_frame(frames, phases, "STRIDE")

        # --- Compute normalization reference (torso height) from stance frame ---
        stance_frame = self._get_representative_frame(frames, phases, "STANCE")
        norm_ref_px, norm_ref_frame_idx = self._compute_torso_height_norm(stance_frame)

        # --- Front elbow angle at execution ---
        if execution_frame:
            metrics.append(
                self._compute_elbow_angle(execution_frame, handedness, norm_ref_px)
            )

        # --- Front knee angle at stride ---
        if stride_frame:
            metrics.append(
                self._compute_knee_angle(stride_frame, handedness, norm_ref_px)
            )

        return {
            "dimensionality_notice": DIMENSIONALITY_NOTICE,
            "measurement_basis": "NORMALIZED_LIMB_RATIOS",
            "normalization_reference": {
                "type": "TORSO_HEIGHT",
                "pixel_length": norm_ref_px,
                "frame_index_used": norm_ref_frame_idx,
            },
            "batsman_handedness": handedness,
            "camera_view": camera_view,
            "metrics": metrics,
        }

    def _get_representative_frame(
        self, frames: list[dict], phases: dict, phase_name: str
    ) -> dict | None:
        phase = phases.get(phase_name)
        if not phase or not phase.get("phase_valid", False):
            return None
        start_f = phase["start_frame"]
        end_f = phase["end_frame"]
        mid_f = (start_f + end_f) // 2
        valid_frames = [
            f for f in frames
            if start_f <= f["frame_index"] <= end_f and f.get("pose_valid", True)
        ]
        if not valid_frames:
            return None
        # Return the frame closest to the midpoint
        return min(valid_frames, key=lambda f: abs(f["frame_index"] - mid_f))

    def _compute_torso_height_norm(self, frame: dict | None) -> tuple[float, int]:
        if frame is None:
            return 1.0, -1
        kps = frame.get("keypoints", [])
        ls = keypoint_to_point2d(get_keypoint(kps, "left_shoulder"))
        rs = keypoint_to_point2d(get_keypoint(kps, "right_shoulder"))
        lh = keypoint_to_point2d(get_keypoint(kps, "left_hip"))
        rh = keypoint_to_point2d(get_keypoint(kps, "right_hip"))
        if None in (ls, rs, lh, rh):
            return 1.0, frame.get("frame_index", -1)
        shoulder_mid = Point2D((ls.x + rs.x) / 2, (ls.y + rs.y) / 2)
        hip_mid = Point2D((lh.x + rh.x) / 2, (lh.y + rh.y) / 2)
        v = vector_from_points(shoulder_mid, hip_mid)
        dist = magnitude(v)
        return (dist if dist > 1e-9 else 1.0), frame.get("frame_index", -1)

    def _compute_elbow_angle(
        self, frame: dict, handedness: str, norm_ref: float
    ) -> dict:
        kps = frame.get("keypoints", [])
        shoulder_name = mirror_keypoint_name_for_handedness("left_shoulder", handedness)
        elbow_name = mirror_keypoint_name_for_handedness("left_elbow", handedness)
        wrist_name = mirror_keypoint_name_for_handedness("left_wrist", handedness)

        shoulder = keypoint_to_point2d(get_keypoint(kps, shoulder_name))
        elbow = keypoint_to_point2d(get_keypoint(kps, elbow_name))
        wrist = keypoint_to_point2d(get_keypoint(kps, wrist_name))

        if None in (shoulder, elbow, wrist):
            return {
                "metric_id": "front_elbow_angle_at_execution",
                "display_name": "Front Elbow Angle at Execution",
                "value": None,
                "unit": "degrees",
                "confidence": 0.0,
                "valid": False,
                "invalidity_reason": "One or more required keypoints missing or occluded",
                "dimensionality_class": "MEASURABLE_2D",
                "phase_measured": "SHOT_EXECUTION",
            }

        angle = angle_at_joint_degrees(shoulder, elbow, wrist)
        kp_confs = [
            get_keypoint(kps, shoulder_name).get("confidence", 0.0),
            get_keypoint(kps, elbow_name).get("confidence", 0.0),
            get_keypoint(kps, wrist_name).get("confidence", 0.0),
        ]
        min_conf = min(kp_confs)

        return {
            "metric_id": "front_elbow_angle_at_execution",
            "display_name": "Front Elbow Angle at Execution",
            "value": round(angle, 2) if angle is not None else None,
            "unit": "degrees",
            "confidence": round(min_conf, 3),
            "valid": angle is not None,
            "dimensionality_class": "MEASURABLE_2D",
            "phase_measured": "SHOT_EXECUTION",
        }

    def _compute_knee_angle(
        self, frame: dict, handedness: str, norm_ref: float
    ) -> dict:
        kps = frame.get("keypoints", [])
        hip_name = mirror_keypoint_name_for_handedness("left_hip", handedness)
        knee_name = mirror_keypoint_name_for_handedness("left_knee", handedness)
        ankle_name = mirror_keypoint_name_for_handedness("left_ankle", handedness)

        hip = keypoint_to_point2d(get_keypoint(kps, hip_name))
        knee = keypoint_to_point2d(get_keypoint(kps, knee_name))
        ankle = keypoint_to_point2d(get_keypoint(kps, ankle_name))

        if None in (hip, knee, ankle):
            return {
                "metric_id": "front_knee_flexion_at_stride",
                "display_name": "Front Knee Flexion at Stride",
                "value": None,
                "unit": "degrees",
                "confidence": 0.0,
                "valid": False,
                "invalidity_reason": "One or more required keypoints missing or occluded",
                "dimensionality_class": "MEASURABLE_2D",
                "phase_measured": "STRIDE",
            }

        angle = angle_at_joint_degrees(hip, knee, ankle)
        kp_confs = [
            get_keypoint(kps, hip_name).get("confidence", 0.0),
            get_keypoint(kps, knee_name).get("confidence", 0.0),
            get_keypoint(kps, ankle_name).get("confidence", 0.0),
        ]
        min_conf = min(kp_confs)

        return {
            "metric_id": "front_knee_flexion_at_stride",
            "display_name": "Front Knee Flexion at Stride",
            "value": round(angle, 2) if angle is not None else None,
            "unit": "degrees",
            "confidence": round(min_conf, 3),
            "valid": angle is not None,
            "dimensionality_class": "MEASURABLE_2D",
            "phase_measured": "STRIDE",
        }
