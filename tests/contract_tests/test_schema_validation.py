"""
Contract Tests: Validates JSON schemas against synthetic sample outputs and model payloads.
Ensures zero schema drift between backend, mobile, and AI modules.
"""

from __future__ import annotations

import json
from pathlib import Path
import pytest
import jsonschema

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CONTRACTS_DIR = PROJECT_ROOT / "contracts"


def load_schema(name: str) -> dict:
    with open(CONTRACTS_DIR / name, "r", encoding="utf-8") as f:
        return json.load(f)


def validate_payload(instance: dict, schema_filename: str):
    schema = load_schema(schema_filename)
    jsonschema.validate(instance=instance, schema=schema)


class TestVideoContract:
    def test_valid_video_metadata(self):
        instance = {
            "video_id": "550e8400-e29b-41d4-a716-446655440000",
            "filename": "cover_drive_front_foot.mp4",
            "mime_type": "video/mp4",
            "fps": 60,
            "duration_seconds": 4.5,
            "resolution": {"width": 1920, "height": 1080},
            "file_size_bytes": 12500000,
            "camera_view": "SIDE_ON_OFF_SIDE",
            "batsman_handedness": "RIGHT",
            "submitted_at": "2026-10-31T09:30:00Z",
            "device_model": "iPhone 15 Pro",
        }
        validate_payload(instance, "video.schema.json")

    def test_invalid_fps_rejected(self):
        instance = {
            "video_id": "550e8400-e29b-41d4-a716-446655440000",
            "filename": "cover_drive.mp4",
            "mime_type": "video/mp4",
            "fps": 24,  # Only 30, 60, 120 allowed
            "duration_seconds": 4.5,
            "resolution": {"width": 1920, "height": 1080},
            "submitted_at": "2026-10-31T09:30:00Z",
        }
        with pytest.raises(jsonschema.ValidationError):
            validate_payload(instance, "video.schema.json")


class TestShotResultContract:
    def test_recognized_shot_valid(self):
        instance = {
            "status": "RECOGNIZED",
            "shot_id": "cover_drive",
            "display_name": "Cover Drive",
            "confidence": 0.94,
            "top_predictions": [
                {"shot_id": "cover_drive", "confidence": 0.94},
                {"shot_id": "straight_drive", "confidence": 0.04},
            ],
            "coverage_status": "WELL_REPRESENTED",
            "inference_mode": "MOCK",
        }
        validate_payload(instance, "shot_result.schema.json")

    def test_abstain_result_valid(self):
        instance = {
            "status": "ABSTAIN",
            "abstain_reason": "INSUFFICIENT_TRAINING_DATA_COVERAGE",
            "abstain_detail": "Sample count for reverse sweep is below confidence floor.",
            "coverage_status": "LOW_DATA_EXPERIMENTAL",
            "inference_mode": "MOCK",
        }
        validate_payload(instance, "shot_result.schema.json")


class TestPoseResultContract:
    def test_coco_17_topology_enforced(self):
        from ai.biomechanics.normalisation import COCO_17_NAMES

        kps = [
            {"name": name, "x_norm": 0.5, "y_norm": 0.5, "confidence": 0.9, "occluded": False}
            for name in COCO_17_NAMES
        ]
        instance = {
            "keypoint_schema": "COCO_17",
            "keypoint_names": COCO_17_NAMES,
            "frames": [
                {
                    "frame_index": 0,
                    "timestamp_ms": 0.0,
                    "pose_confidence": 0.92,
                    "pose_valid": True,
                    "keypoints": kps,
                }
            ],
            "inference_mode": "MOCK",
        }
        validate_payload(instance, "pose_result.schema.json")


class TestPhaseSegmentationContract:
    def test_phases_valid(self):
        instance = {
            "total_frames": 90,
            "fps": 60.0,
            "segmentation_valid": True,
            "contact_detection_status": "PROXY_ESTIMATED_NO_BALL_BAT_TRACKING",
            "phases": [
                {
                    "phase_name": "STANCE",
                    "start_frame": 0,
                    "end_frame": 17,
                    "start_timestamp_ms": 0.0,
                    "end_timestamp_ms": 283.33,
                    "phase_confidence": 0.9,
                    "phase_valid": True,
                },
                {
                    "phase_name": "BACKLIFT",
                    "start_frame": 18,
                    "end_frame": 29,
                    "start_timestamp_ms": 300.0,
                    "end_timestamp_ms": 483.33,
                    "phase_confidence": 0.88,
                    "phase_valid": True,
                },
                {
                    "phase_name": "STRIDE",
                    "start_frame": 30,
                    "end_frame": 44,
                    "start_timestamp_ms": 500.0,
                    "end_timestamp_ms": 733.33,
                    "phase_confidence": 0.86,
                    "phase_valid": True,
                },
                {
                    "phase_name": "SHOT_EXECUTION",
                    "start_frame": 45,
                    "end_frame": 59,
                    "start_timestamp_ms": 750.0,
                    "end_timestamp_ms": 983.33,
                    "phase_confidence": 0.92,
                    "phase_valid": True,
                },
                {
                    "phase_name": "FOLLOW_THROUGH",
                    "start_frame": 60,
                    "end_frame": 89,
                    "start_timestamp_ms": 1000.0,
                    "end_timestamp_ms": 1483.33,
                    "phase_confidence": 0.85,
                    "phase_valid": True,
                },
            ],
        }
        validate_payload(instance, "phase_segmentation.schema.json")


class TestBiomechanicsContract:
    def test_dimensionality_notice_required(self):
        instance = {
            "dimensionality_notice": (
                "All angles and ratios are 2D image-plane projections. "
                "Out-of-plane movements cannot be measured. "
                "True 3D biomechanics require multi-camera or depth sensor input."
            ),
            "measurement_basis": "NORMALIZED_LIMB_RATIOS",
            "normalization_reference": {
                "type": "TORSO_HEIGHT",
                "pixel_length": 185.4,
                "frame_index_used": 10,
            },
            "batsman_handedness": "RIGHT",
            "camera_view": "SIDE_ON_OFF_SIDE",
            "metrics": [
                {
                    "metric_id": "front_elbow_angle_at_execution",
                    "display_name": "Front Elbow Angle at Execution",
                    "value": 104.2,
                    "unit": "degrees",
                    "confidence": 0.89,
                    "valid": True,
                    "dimensionality_class": "MEASURABLE_2D",
                    "phase_measured": "SHOT_EXECUTION",
                }
            ],
        }
        validate_payload(instance, "biomechanics.schema.json")


class TestAssessmentContract:
    def test_unvalidated_status_and_optional_score(self):
        instance = {
            "shot_id": "cover_drive",
            "overall_status": "ASSESSED",
            "technique_score": None,
            "technique_score_disclaimer": (
                "Technique score is null until a validated scoring methodology is "
                "established and approved by a qualified cricket coach."
            ),
            "rules_version": "v1.0.0",
            "rule_evaluations": [
                {
                    "rule_id": "front_elbow_angle_at_execution",
                    "display_name": "Front Elbow Angle at Execution",
                    "status": "PASS",
                    "measured_value": 104.2,
                    "expected_range": {"min": 80, "max": 140},
                    "validation_status": "UNVALIDATED_PLACEHOLDER",
                    "source_reference": "Placeholder pending qualified coach review.",
                    "evidence_notes": "Estimated initial bounds.",
                    "last_reviewed_by": None,
                }
            ],
        }
        validate_payload(instance, "assessment.schema.json")


class TestFeedbackContract:
    def test_feedback_mode_declared(self):
        instance = {
            "feedback_mode": "DETERMINISTIC_RULE_FALLBACK",
            "fallback_reason": "GEMINI_API_KEY not provided.",
            "summary": "Analysis complete for cover drive.",
            "strengths": ["Front elbow angle is within expected range."],
            "areas_for_improvement": [],
            "drills": [],
            "technique_score_disclaimer": (
                "Technique score is null until a validated scoring methodology is "
                "established and approved by a qualified cricket coach."
            ),
            "unvalidated_rules_disclaimer": (
                "Technique rules used in this analysis are unvalidated placeholders."
            ),
        }
        validate_payload(instance, "feedback.schema.json")

