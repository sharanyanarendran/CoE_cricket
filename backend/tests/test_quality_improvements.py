"""Regression & Quality tests for phase segmentation, biomechanical reporting, and assessment."""

import pytest
import numpy as np
from ai.assessment.evaluator import AssessmentEvaluator, compute_summary_counts, select_primary_issue
from ai.phase_segmentation.kinematic import KinematicPhaseSegmentationService, validate_phase_ordering
from backend.app.services.gemini_feedback_service import _build_deterministic_fallback, build_rule_drills


class TestTechniqueRulesAndSummaryCounts:
    """Tests summary counts and insufficient-data guarantees."""

    def test_summary_counts_match_evaluations_exactly(self):
        evals = [
            {"status": "PASS"},
            {"status": "PASS"},
            {"status": "WARN"},
            {"status": "FAIL"},
            {"status": "INSUFFICIENT_DATA"},
            {"status": "INSUFFICIENT_DATA"},
            {"status": "INSUFFICIENT_DATA"},
        ]
        counts = compute_summary_counts(evals)
        assert counts["PASS"] == 2
        assert counts["WARN"] == 1
        assert counts["FAIL"] == 1
        assert counts["INSUFFICIENT_DATA"] == 3
        assert counts["total"] == 7
        assert sum(counts[k] for k in ("PASS", "WARN", "FAIL", "INSUFFICIENT_DATA", "SKIPPED")) == 7

    def test_insufficient_data_never_has_measured_value(self):
        evaluator = AssessmentEvaluator()
        # Simulated low-confidence metric
        bio = {
            "metrics": [
                {
                    "metric_id": "front_knee_flexion__STRIDE",
                    "valid": True,
                    "value": 135.0,
                    "confidence": 0.2,  # below 0.5 requirement
                    "unit": "degrees",
                }
            ]
        }
        res = evaluator.assess({"shot_id": "cover_drive"}, bio, {"batsman_handedness": "RIGHT"})
        rule_eval = next(r for r in res["rule_evaluations"] if r["rule_id"] == "front_knee_flexion__STRIDE")
        assert rule_eval["status"] == "INSUFFICIENT_DATA"
        assert rule_eval["measured_value"] is None
        assert rule_eval["observed_value"] == 135.0
        assert rule_eval["confidence"] == 0.2
        assert "below required" in rule_eval["reason"]


class TestPhaseSegmentationCorrectness:
    """Tests 5-phase temporal segmentation ordering, boundaries, and short phase handling."""

    def test_validate_phase_ordering_detects_overlaps(self):
        bad_phases = [
            {"phase_name": "STANCE", "start_frame": 0, "end_frame": 15, "start_timestamp_ms": 0, "end_timestamp_ms": 500, "phase_valid": True},
            {"phase_name": "BACKLIFT", "start_frame": 12, "end_frame": 20, "start_timestamp_ms": 400, "end_timestamp_ms": 666, "phase_valid": True},  # overlap!
        ]
        problems = validate_phase_ordering(bad_phases)
        assert len(problems) > 0
        assert "overlaps" in problems[0]

    def test_validate_phase_ordering_passes_valid_phases(self):
        good_phases = [
            {"phase_name": "STANCE", "start_frame": 0, "end_frame": 10, "start_timestamp_ms": 0, "end_timestamp_ms": 333, "phase_valid": True},
            {"phase_name": "BACKLIFT", "start_frame": 11, "end_frame": 20, "start_timestamp_ms": 366, "end_timestamp_ms": 666, "phase_valid": True},
            {"phase_name": "STRIDE", "start_frame": 21, "end_frame": 30, "start_timestamp_ms": 700, "end_timestamp_ms": 1000, "phase_valid": True},
            {"phase_name": "SHOT_EXECUTION", "start_frame": 31, "end_frame": 45, "start_timestamp_ms": 1033, "end_timestamp_ms": 1500, "phase_valid": True},
            {"phase_name": "FOLLOW_THROUGH", "start_frame": 46, "end_frame": 60, "start_timestamp_ms": 1533, "end_timestamp_ms": 2000, "phase_valid": True},
        ]
        problems = validate_phase_ordering(good_phases)
        assert problems == []

    def test_short_or_missing_phases_are_marked_invalid_not_fabricated(self):
        # Generate minimal frames (only 15 frames) with rapid wrist motion
        n = 15
        frames = []
        for i in range(n):
            # Synthetic core joints
            kps = [
                {"name": "left_shoulder", "x_norm": 0.5, "y_norm": 0.3, "confidence": 0.9, "occluded": False},
                {"name": "right_shoulder", "x_norm": 0.55, "y_norm": 0.3, "confidence": 0.9, "occluded": False},
                {"name": "left_hip", "x_norm": 0.5, "y_norm": 0.6, "confidence": 0.9, "occluded": False},
                {"name": "right_hip", "x_norm": 0.55, "y_norm": 0.6, "confidence": 0.9, "occluded": False},
                {"name": "left_wrist", "x_norm": 0.5 + 0.05 * i, "y_norm": 0.4, "confidence": 0.9, "occluded": False},
                {"name": "right_wrist", "x_norm": 0.5 + 0.05 * i, "y_norm": 0.4, "confidence": 0.9, "occluded": False},
            ]
            frames.append({"frame_index": i, "timestamp_ms": i * 33.3, "keypoints": kps, "pose_valid": True})

        pose_result = {"frames": frames, "fps": 30.0, "frame_width": 640, "frame_height": 480}
        seg_service = KinematicPhaseSegmentationService(min_frames=12)
        res = seg_service.segment(pose_result, {})

        # Boundaries must be ordered and valid must accurately reflect evidence
        ordering_issues = validate_phase_ordering(res["phases"])
        assert ordering_issues == []
        # Pre-execution window is too brief in a 15-frame clip to separate backlift & stride
        backlift = next(p for p in res["phases"] if p["phase_name"] == "BACKLIFT")
        assert backlift["phase_valid"] is False
        assert "invalidity_reason" in backlift


class TestDrillsAndFallbackGeneration:
    """Tests drill generation and fallback mapping."""

    def test_every_failed_rule_maps_to_valid_drill(self):
        evals = [
            {
                "rule_id": "front_elbow_angle__SHOT_EXECUTION",
                "display_name": "Front Elbow Angle at Execution",
                "status": "FAIL",
                "coaching_hint": "Lead with front elbow through the ball.",
                "phase": "SHOT_EXECUTION",
            },
            {
                "rule_id": "trunk_inclination__SHOT_EXECUTION",
                "display_name": "Trunk Inclination",
                "status": "WARN",
                "coaching_hint": "Keep your balance.",
                "phase": "SHOT_EXECUTION",
            },
            {
                "rule_id": "front_knee_flexion__STRIDE",
                "display_name": "Front Knee Flexion",
                "status": "PASS",
                "phase": "STRIDE",
            },
        ]

        drills = build_rule_drills(evals, "cover drive")
        assert len(drills) == 2
        for d in drills:
            assert "drill_name" in d and d["drill_name"]
            assert "description" in d and d["description"]
            assert "undefined" not in d["drill_name"].lower()
            assert "undefined" not in d["description"].lower()

    def test_deterministic_fallback_matches_summary_counts(self):
        assessment = {
            "shot_id": "straight_drive",
            "overall_status": "PARTIALLY_ASSESSED",
            "rule_evaluations": [
                {"rule_id": "r1", "display_name": "Check 1", "status": "PASS", "measured_value": 100},
                {"rule_id": "r2", "display_name": "Check 2", "status": "WARN", "measured_value": 80, "expected_range": {"min": 90, "max": 120}},
                {"rule_id": "r3", "display_name": "Check 3", "status": "FAIL", "measured_value": 50, "expected_range": {"min": 90, "max": 120}},
                {"rule_id": "r4", "display_name": "Check 4", "status": "INSUFFICIENT_DATA", "measured_value": None},
            ]
        }
        fallback = _build_deterministic_fallback(assessment, "Test fallback")
        counts = fallback["summary_counts"]
        assert counts["PASS"] == 1
        assert counts["WARN"] == 1
        assert counts["FAIL"] == 1
        assert counts["INSUFFICIENT_DATA"] == 1
        assert "1 passed, 1 borderline, 1 failed, 1 could not be assessed" in fallback["summary"]
