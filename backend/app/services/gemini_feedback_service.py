"""
GeminiFeedbackService: Generates coaching feedback using Google Gemini API.

GEMINI_API_KEY is loaded exclusively from server-side environment variables.
It is NEVER sent to the mobile client.

Fallback behaviour:
- If GEMINI_API_KEY is not set: returns DETERMINISTIC_RULE_FALLBACK immediately.
- If Gemini request fails (network error, rate limit, etc.): returns DETERMINISTIC_RULE_FALLBACK.
- Fabricated AI feedback is NEVER returned. Fallback mode is always clearly declared.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

UNVALIDATED_RULES_DISCLAIMER = (
    "Technique rules used in this analysis are unvalidated placeholders. "
    "They have not been reviewed by a qualified cricket coach and should not "
    "be treated as authoritative coaching advice."
)

TECHNIQUE_SCORE_DISCLAIMER = (
    "Technique score is null until a validated scoring methodology is "
    "established and approved by a qualified cricket coach."
)


def _build_deterministic_fallback(
    assessment_result: dict[str, Any],
    fallback_reason: str,
) -> dict[str, Any]:
    """
    Build a deterministic, rule-based coaching feedback response.
    Used when Gemini is unavailable or not configured.
    This is verified coaching text derived directly from the assessment — never fabricated.
    """
    shot_id = assessment_result.get("shot_id", "unknown shot")
    evaluations = assessment_result.get("rule_evaluations", [])

    passes = [e for e in evaluations if e.get("status") == "PASS"]
    fails = [e for e in evaluations if e.get("status") == "FAIL"]
    warns = [e for e in evaluations if e.get("status") == "WARN"]

    strengths = [f"{e['display_name']} is within expected range." for e in passes]
    improvements = []
    drills = []

    for e in fails + warns:
        measured = e.get("measured_value")
        expected = e.get("expected_range", {})
        detail = ""
        if measured is not None and expected:
            detail = f" Measured: {measured:.1f}, expected {expected.get('min')}–{expected.get('max')}."
        improvements.append(f"{e['display_name']} requires attention.{detail}")
        drills.append({
            "drill_name": f"Focus Drill: {e['display_name']}",
            "description": (
                f"Practice {shot_id.replace('_', ' ')} focusing specifically on "
                f"{e['display_name'].lower()}. Consult a qualified coach for personalized guidance."
            ),
        })

    if not strengths and not improvements:
        summary = (
            f"Analysis complete for {shot_id.replace('_', ' ')}. "
            "Insufficient biomechanical data was available for a detailed assessment."
        )
    else:
        summary = (
            f"Analysis complete for {shot_id.replace('_', ' ')}. "
            f"{len(passes)} technique checks passed, {len(fails)} require attention."
        )

    return {
        "feedback_mode": "DETERMINISTIC_RULE_FALLBACK",
        "fallback_reason": fallback_reason,
        "summary": summary,
        "strengths": strengths,
        "areas_for_improvement": improvements,
        "drills": drills,
        "technique_score_disclaimer": TECHNIQUE_SCORE_DISCLAIMER,
        "unvalidated_rules_disclaimer": UNVALIDATED_RULES_DISCLAIMER,
    }


class GeminiFeedbackService:
    """
    Generates personalised cricket coaching feedback using Gemini.
    Falls back to deterministic rule-based text on any failure.
    """

    def __init__(self, api_key: str | None, model: str = "gemini-1.5-flash"):
        self._api_key = api_key
        self._model = model
        self._gemini_available = False

        if api_key:
            try:
                import google.generativeai as genai
                genai.configure(api_key=api_key)
                self._genai = genai
                self._gemini_available = True
                logger.info(f"GeminiFeedbackService initialized with model {model}.")
            except ImportError:
                logger.warning(
                    "google-generativeai package not installed. "
                    "Install it with: pip install google-generativeai. "
                    "Falling back to deterministic feedback."
                )
        else:
            logger.warning(
                "GEMINI_API_KEY not configured. "
                "GeminiFeedbackService will use DETERMINISTIC_RULE_FALLBACK for all requests."
            )

    @property
    def is_gemini_available(self) -> bool:
        return self._gemini_available

    async def generate_feedback(
        self,
        assessment_result: dict[str, Any],
        context: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Generate coaching feedback from a structured assessment result.
        Returns DETERMINISTIC_RULE_FALLBACK if Gemini is unavailable or fails.
        """
        if not self._gemini_available:
            return _build_deterministic_fallback(
                assessment_result,
                fallback_reason="GEMINI_API_KEY not configured or google-generativeai package not installed.",
            )

        try:
            prompt = self._build_prompt(assessment_result, context)
            model = self._genai.GenerativeModel(self._model)
            response = model.generate_content(prompt)
            feedback_text = response.text

            shot_id = assessment_result.get("shot_id", "")
            evaluations = assessment_result.get("rule_evaluations", [])

            return {
                "feedback_mode": "LLM_GENERATED",
                "summary": feedback_text[:500] if feedback_text else "No feedback generated.",
                "strengths": [e["display_name"] for e in evaluations if e.get("status") == "PASS"],
                "areas_for_improvement": [
                    e["display_name"] for e in evaluations if e.get("status") in ("FAIL", "WARN")
                ],
                "drills": [],
                "technique_score_disclaimer": TECHNIQUE_SCORE_DISCLAIMER,
                "unvalidated_rules_disclaimer": UNVALIDATED_RULES_DISCLAIMER,
            }

        except Exception as exc:
            logger.error(f"Gemini API call failed: {exc!r}. Using deterministic fallback.")
            return _build_deterministic_fallback(
                assessment_result,
                fallback_reason=f"Gemini API error: {type(exc).__name__}",
            )

    def _build_prompt(self, assessment: dict[str, Any], context: dict[str, Any]) -> str:
        shot = assessment.get("shot_id", "batting shot").replace("_", " ")
        handedness = context.get("batsman_handedness", "UNKNOWN")
        evals = assessment.get("rule_evaluations", [])

        eval_lines = []
        for e in evals:
            status = e.get("status", "UNKNOWN")
            measured = e.get("measured_value")
            expected = e.get("expected_range", {})
            line = f"- {e['display_name']}: {status}"
            if measured is not None:
                line += f" (measured={measured:.1f}"
                if expected:
                    line += f", expected {expected.get('min')}–{expected.get('max')}"
                line += ")"
            eval_lines.append(line)

        eval_text = "\n".join(eval_lines) if eval_lines else "No measurements available."

        return f"""You are an expert cricket batting coach. Provide specific, constructive coaching feedback.

Shot: {shot}
Batter handedness: {handedness}

Biomechanical assessment (2D image-plane measurements, unvalidated thresholds):
{eval_text}

IMPORTANT: 
- These measurements are 2D projections from a single camera. Do not make claims about 3D body mechanics.
- Technique thresholds used are unvalidated placeholders and have not been reviewed by a qualified coach.
- Focus on actionable, encouraging advice.
- Keep feedback to 3-4 sentences maximum.

Provide a brief coaching summary:"""
