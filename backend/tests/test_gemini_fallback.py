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

    @pytest.mark.asyncio
    async def test_enrich_vulnerability_fallback_without_api_key(self):
        svc = GeminiFeedbackService(api_key=None)
        mock_vuln = {
            "overall_exposure": "HIGH",
            "threat_zones": [{"zone_id": "off_stump_corridor", "risk_level": "HIGH", "risk_score": 75}],
            "scouting_dossier": {
                "tactical_summary": "Base tactical plan",
                "primary_bowler_archetypes": ["Right-arm fast outswing"],
                "over_by_over_blueprint": [{"ball": 1, "intent": "Test leave"}],
            },
        }
        res = await svc.enrich_vulnerability_with_scouting(SAMPLE_ASSESSMENT, mock_vuln, {})
        assert res["analysis_mode"] == "DETERMINISTIC_TACTICAL_ENGINE"
        assert "fallback_reason" in res
        assert res["scouting_dossier"]["tactical_summary"] == "Base tactical plan"
        assert len(res["scouting_dossier"]["over_by_over_blueprint"]) == 1

    @pytest.mark.asyncio
    async def test_enrich_vulnerability_with_mock_gemini_client(self):
        class MockModelResponse:
            text = (
                '{"tactical_summary": "Target the 4th stump outswinger to draw a loose drive.", '
                '"primary_bowler_archetypes": ["Right-arm Fast-Medium Outswing (Jimmy Anderson)"], '
                '"over_by_over_blueprint": [{"ball": 1, "line": "4th stump", "length": "Good", "movement": "Outswing", "intent": "Set the channel"}], '
                '"pitch_condition_threats": {"green_seam": "High risk of outside edge"}, '
                '"field_strategy": "2 slips and a gully", '
                '"batter_neutralization_plan": {"mental_cue": "Wait for the ball", "trigger_adjustment": "Stay upright", "bat_path_adjustment": "Play under eyes"}}'
            )

        class MockModels:
            async def generate_content(self, *args, **kwargs):
                return MockModelResponse()

        class MockAio:
            models = MockModels()

        class MockClient:
            aio = MockAio()

        svc = GeminiFeedbackService(api_key="mock_key", client=MockClient())
        assert svc.is_gemini_available is True

        mock_vuln = {
            "overall_exposure": "HIGH",
            "threat_zones": [{"zone_id": "off_stump_corridor", "risk_level": "HIGH", "risk_score": 75}],
            "scouting_dossier": {},
        }
        res = await svc.enrich_vulnerability_with_scouting(SAMPLE_ASSESSMENT, mock_vuln, {})
        assert res["analysis_mode"] == "GEMINI_TACTICAL_DOSSIER"
        assert res["model"] == "gemini-2.5-flash"
        assert "Target the 4th stump" in res["scouting_dossier"]["tactical_summary"]
        assert len(res["scouting_dossier"]["over_by_over_blueprint"]) == 1
        assert res["scouting_dossier"]["batter_neutralization_plan"]["mental_cue"] == "Wait for the ball"


