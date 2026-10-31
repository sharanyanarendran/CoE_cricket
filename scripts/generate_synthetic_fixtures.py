#!/usr/bin/env python3
"""
CricLens Synthetic Fixture Generator
====================================
Generates deterministic synthetic fixtures:
- Video metadata sample (iPhone 15 Pro, 60 FPS and 120 FPS)
- Mock analysis response for Cover Drive (Recognized)
- Mock analysis response for Pull Shot (Recognized)
- Mock analysis response for Low Confidence / Low Data (Abstained)

Saves payloads to tests/fixtures/.
"""

from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIXTURES_DIR = PROJECT_ROOT / "tests" / "fixtures"


def generate_fixtures():
    FIXTURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Video Metadata Fixtures
    video_60fps = {
        "video_id": "9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d",
        "filename": "cover_drive_right_handed_60fps.mp4",
        "mime_type": "video/mp4",
        "fps": 60,
        "duration_seconds": 4.2,
        "resolution": {"width": 1920, "height": 1080},
        "file_size_bytes": 14200000,
        "camera_view": "SIDE_ON_OFF_SIDE",
        "batsman_handedness": "RIGHT",
        "submitted_at": "2026-10-31T09:30:00Z",
        "device_model": "iPhone 15 Pro",
    }
    with open(FIXTURES_DIR / "sample_video_60fps.json", "w") as f:
        json.dump(video_60fps, f, indent=2)

    video_120fps = {
        "video_id": "c3a9f0e4-18e3-4c91-a1d2-0f56789abcde",
        "filename": "pull_shot_high_speed_120fps.mov",
        "mime_type": "video/quicktime",
        "fps": 120,
        "duration_seconds": 3.5,
        "resolution": {"width": 1920, "height": 1080},
        "file_size_bytes": 28400000,
        "camera_view": "SIDE_ON_OFF_SIDE",
        "batsman_handedness": "RIGHT",
        "submitted_at": "2026-10-31T09:35:00Z",
        "device_model": "iPhone 15 Pro Max",
    }
    with open(FIXTURES_DIR / "sample_video_120fps.json", "w") as f:
        json.dump(video_120fps, f, indent=2)

    # 2. Cover Drive Mock Analysis (Recognized)
    cover_drive_analysis = {
        "shot_result": {
            "status": "RECOGNIZED",
            "shot_id": "cover_drive",
            "display_name": "Cover Drive",
            "confidence": 0.94,
            "top_predictions": [
                {"shot_id": "cover_drive", "confidence": 0.94},
                {"shot_id": "straight_drive", "confidence": 0.04},
                {"shot_id": "forward_defensive", "confidence": 0.02},
            ],
            "coverage_status": "WELL_REPRESENTED",
            "inference_mode": "MOCK",
        },
        "phase_segmentation": {
            "total_frames": 90,
            "fps": 60.0,
            "segmentation_valid": True,
            "contact_detection_status": "PROXY_ESTIMATED_NO_BALL_BAT_TRACKING",
            "phases": [
                {"phase_name": "STANCE", "start_frame": 0, "end_frame": 17, "start_timestamp_ms": 0.0, "end_timestamp_ms": 283.33, "phase_confidence": 0.92, "phase_valid": True},
                {"phase_name": "BACKLIFT", "start_frame": 18, "end_frame": 29, "start_timestamp_ms": 300.0, "end_timestamp_ms": 483.33, "phase_confidence": 0.89, "phase_valid": True},
                {"phase_name": "STRIDE", "start_frame": 30, "end_frame": 44, "start_timestamp_ms": 500.0, "end_timestamp_ms": 733.33, "phase_confidence": 0.88, "phase_valid": True},
                {"phase_name": "SHOT_EXECUTION", "start_frame": 45, "end_frame": 59, "start_timestamp_ms": 750.0, "end_timestamp_ms": 983.33, "phase_confidence": 0.94, "phase_valid": True},
                {"phase_name": "FOLLOW_THROUGH", "start_frame": 60, "end_frame": 89, "start_timestamp_ms": 1000.0, "end_timestamp_ms": 1483.33, "phase_confidence": 0.86, "phase_valid": True},
            ],
        },
        "biomechanics": {
            "dimensionality_notice": (
                "All angles and ratios are 2D image-plane projections. "
                "Out-of-plane movements cannot be measured. "
                "True 3D biomechanics require multi-camera or depth sensor input."
            ),
            "measurement_basis": "NORMALIZED_LIMB_RATIOS",
            "normalization_reference": {
                "type": "TORSO_HEIGHT",
                "pixel_length": 182.5,
                "frame_index_used": 8,
            },
            "batsman_handedness": "RIGHT",
            "camera_view": "SIDE_ON_OFF_SIDE",
            "metrics": [
                {
                    "metric_id": "front_elbow_angle_at_execution",
                    "display_name": "Front Elbow Angle at Execution",
                    "value": 106.4,
                    "unit": "degrees",
                    "confidence": 0.91,
                    "valid": True,
                    "dimensionality_class": "MEASURABLE_2D",
                    "phase_measured": "SHOT_EXECUTION",
                },
                {
                    "metric_id": "front_knee_flexion_at_stride",
                    "display_name": "Front Knee Flexion at Stride",
                    "value": 148.2,
                    "unit": "degrees",
                    "confidence": 0.89,
                    "valid": True,
                    "dimensionality_class": "MEASURABLE_2D",
                    "phase_measured": "STRIDE",
                },
            ],
        },
        "assessment": {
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
                    "measured_value": 106.4,
                    "expected_range": {"min": 80, "max": 140},
                    "validation_status": "UNVALIDATED_PLACEHOLDER",
                    "source_reference": "Placeholder pending qualified coach review.",
                    "evidence_notes": "Range of 80-140 degrees is an initial estimate.",
                    "last_reviewed_by": None,
                },
                {
                    "rule_id": "front_knee_flexion_at_stride",
                    "display_name": "Front Knee Flexion at Stride",
                    "status": "PASS",
                    "measured_value": 148.2,
                    "expected_range": {"min": 130, "max": 170},
                    "validation_status": "UNVALIDATED_PLACEHOLDER",
                    "source_reference": "Placeholder pending qualified coach review.",
                    "evidence_notes": "Placeholder range.",
                    "last_reviewed_by": None,
                },
            ],
        },
        "feedback": {
            "feedback_mode": "DETERMINISTIC_RULE_FALLBACK",
            "fallback_reason": "GEMINI_API_KEY not configured. Deterministic rules engine active.",
            "summary": "Analysis complete for cover drive. 2 technique checks passed, 0 require attention.",
            "strengths": [
                "Front Elbow Angle at Execution is within expected range.",
                "Front Knee Flexion at Stride is within expected range.",
            ],
            "areas_for_improvement": [],
            "drills": [],
            "technique_score_disclaimer": "Technique score is null until a validated scoring methodology is established.",
            "unvalidated_rules_disclaimer": (
                "Technique rules used in this analysis are unvalidated placeholders. "
                "They have not been reviewed by a qualified cricket coach."
            ),
        },
        "inference_mode": "MOCK",
    }
    with open(FIXTURES_DIR / "sample_cover_drive_analysis.json", "w") as f:
        json.dump(cover_drive_analysis, f, indent=2)

    # 3. Abstain Analysis (Low Data / Confidence)
    abstain_analysis = {
        "shot_result": {
            "status": "ABSTAIN",
            "shot_id": None,
            "confidence": 0.42,
            "abstain_reason": "INSUFFICIENT_TRAINING_DATA_COVERAGE",
            "abstain_detail": "Reverse sweep has zero training samples; prediction abstained.",
            "coverage_status": "UNSUPPORTED_ZERO_SHOT",
            "inference_mode": "MOCK",
        },
        "phase_segmentation": {
            "total_frames": 90,
            "fps": 60.0,
            "segmentation_valid": True,
            "contact_detection_status": "PROXY_ESTIMATED_NO_BALL_BAT_TRACKING",
            "phases": [],
        },
        "biomechanics": {
            "dimensionality_notice": (
                "All angles and ratios are 2D image-plane projections. "
                "Out-of-plane movements cannot be measured."
            ),
            "measurement_basis": "NORMALIZED_LIMB_RATIOS",
            "normalization_reference": {
                "type": "TORSO_HEIGHT",
                "pixel_length": 180.0,
                "frame_index_used": 0,
            },
            "batsman_handedness": "RIGHT",
            "camera_view": "SIDE_ON_OFF_SIDE",
            "metrics": [],
        },
        "assessment": {
            "shot_id": None,
            "overall_status": "ABSTAINED",
            "technique_score": None,
            "technique_score_disclaimer": (
                "Technique score is null until a validated scoring methodology is "
                "established and approved by a qualified cricket coach."
            ),
            "rules_version": "v1.0.0",
            "rule_evaluations": [],
        },
        "feedback": {
            "feedback_mode": "ABSTAINED_NO_ASSESSMENT",
            "summary": "Shot prediction was uncertain due to insufficient training data coverage.",
            "strengths": [],
            "areas_for_improvement": [],
            "drills": [],
            "technique_score_disclaimer": "Technique score is null.",
            "unvalidated_rules_disclaimer": "Technique rules are unvalidated placeholders.",
        },
        "inference_mode": "MOCK",
    }
    with open(FIXTURES_DIR / "sample_abstained_analysis.json", "w") as f:
        json.dump(abstain_analysis, f, indent=2)

    print("[+] All synthetic fixtures generated in tests/fixtures/")


if __name__ == "__main__":
    generate_fixtures()

