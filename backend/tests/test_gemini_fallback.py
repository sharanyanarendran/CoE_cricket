"""Tests for Gemini feedback service fallback behaviour."""

from __future__ import annotations

import asyncio
import pytest

from backend.app.services.gemini_feedback_service import GeminiFeedbackService


SAMPLE_ASSESSMENT = {
    "shot_id": "cover_drive",
    "overall_status": "ASSESSED",
    "technique_score": None,
    "rules_version": "v1.0.0",
    "rule_evaluations": [
        {
            "rule_id": "front_elbow_angle_at_execution",
            "display_name": "Front Elbow Angle at Execution",
            "status": "PASS",
            "measured_value": 110.0,
            "expected_range": {"min": 80.0, "max": 140.0},
            "validation_status": "UNVALIDATED_PLACEHOLDER",
            "source_reference": "No validated source.",
            "evidence_notes": "",
            "last_reviewed_by": None,
        }
    ],
}


class TestGeminiFeedbackServiceFallback:
    @pytest.mark.asyncio
    async def test_returns_fallback_when_no_api_key(self):
        svc = GeminiFeedbackService(api_key=None)
        result = await svc.generate_feedback(SAMPLE_ASSESSMENT, {"batsman_handedness": "RIGHT"})
        assert result["feedback_mode"] == "DETERMINISTIC_RULE_FALLBACK"
        assert "fallback_reason" in result
        assert "summary" in result
        assert "unvalidated_rules_disclaimer" in result

    @pytest.mark.asyncio
    async def test_fallback_contains_disclaimer(self):
        svc = GeminiFeedbackService(api_key=None)
        result = await svc.generate_feedback(SAMPLE_ASSESSMENT, {})
        assert result["unvalidated_rules_disclaimer"] != ""

    @pytest.mark.asyncio
    async def test_fallback_identifies_passing_rules_as_strengths(self):
        svc = GeminiFeedbackService(api_key=None)
        result = await svc.generate_feedback(SAMPLE_ASSESSMENT, {})
        assert any("Front Elbow" in s for s in result["strengths"])

    def test_gemini_not_available_without_api_key(self):
        svc = GeminiFeedbackService(api_key=None)
        assert svc.is_gemini_available is False

