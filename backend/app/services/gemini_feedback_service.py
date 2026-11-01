"""
GeminiFeedbackService: converts a *structured assessment* into coaching feedback.

Safety design
 * Gemini never computes biomechanics. It receives only the assessment engine's findings.
 * The API key lives only on the server (GEMINI_API_KEY).
 * Output is requested as JSON; every number in the generated text must appear in the supplied facts
   (numeric guard) otherwise the response is rejected and the deterministic fallback is used.
 * Any failure (no key, SDK missing, timeout, bad JSON, guard rejection) -> DETERMINISTIC_RULE_FALLBACK,
   always declared in `feedback_mode`. LLM feedback is never fabricated.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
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
LIMITATIONS = (
    "Measurements are 2D image-plane estimates from one camera (YOLO-Pose, COCO-17); they cannot capture "
    "out-of-plane movement or bat/ball contact. Reference ranges are unvalidated placeholders."
)

SYSTEM_INSTRUCTION = (
    "You are an expert cricket batting coach writing for a player. You are given VERIFIED FACTS produced by a "
    "biomechanics assessment engine. Rules: (1) use only the facts provided; never invent measurements, angles, "
    "ideal values or outcomes; (2) never contradict a status (PASS/WARN/FAIL/INSUFFICIENT_DATA); (3) for "
    "INSUFFICIENT_DATA say the item could not be assessed; (4) do not diagnose injuries or give medical advice; "
    "(5) mention uncertainty when shot confidence or measurement confidence is low; (6) be encouraging and concrete; "
    "(7) respond as JSON only."
)

RESPONSE_SHAPE = {
    "summary": "string, 2-3 sentences: identified shot + overall technique summary",
    "strengths": ["string"],
    "areas_for_improvement": ["string"],
    "joint_angle_observations": ["string, cite only supplied measured values"],
    "phase_recommendations": [{"phase": "string", "recommendation": "string"}],
    "drills": [{"drill_name": "string", "description": "string"}],
    "confidence_and_limitations": "string",
}

_NUM = re.compile(r"-?\d+(?:\.\d+)?")


def _allowed_numbers(facts: dict[str, Any]) -> set[str]:
    nums: set[str] = set()

    def walk(o: Any) -> None:
        if isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
        elif isinstance(o, (int, float)) and not isinstance(o, bool):
            for fmt in ("{:.0f}", "{:.1f}", "{:.2f}", "{:g}"):
                nums.add(fmt.format(o))
            nums.add(fmt.format(abs(o)))
            nums.add("{:.0f}".format(abs(o)))
            nums.add("{:.0f}".format(abs(o) * 100))  # percentages
        elif isinstance(o, str):
            nums.update(_NUM.findall(o))

    walk(facts)
    nums.update({"1", "2", "3", "2D", "17"})
    return nums


def numeric_guard(generated: dict[str, Any], facts: dict[str, Any]) -> list[str]:
    """Return list of numbers in generated text that are not grounded in `facts`."""
    allowed = _allowed_numbers(facts)
    text = json.dumps({k: v for k, v in generated.items() if k != "drills"}, ensure_ascii=False)
    bad = [n for n in _NUM.findall(text) if n not in allowed and n.lstrip("-") not in allowed]
    return bad


def build_facts(assessment: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    shot = context.get("shot_result", {}) or {}
    evals = []
    for e in assessment.get("rule_evaluations", []):
        evals.append({
            "check": e.get("display_name"),
            "phase": e.get("phase"),
            "status": e.get("status"),
            "measured_value": e.get("measured_value"),
            "unit": e.get("unit"),
            "reference_range": e.get("expected_range"),
            "deviation": e.get("deviation"),
            "measurement_confidence": e.get("confidence"),
            "reference_validation": e.get("validation_status"),
            "hint": e.get("coaching_hint"),
        })
    return {
        "shot": assessment.get("shot_id"),
        "shot_display_name": shot.get("display_name"),
        "shot_confidence": shot.get("confidence"),
        "batter_handedness": context.get("batsman_handedness"),
        "camera_view": context.get("camera_view"),
        "overall_assessment_status": assessment.get("overall_status"),
        "checks": evals,
    }


def _build_deterministic_fallback(assessment_result: dict[str, Any], fallback_reason: str) -> dict[str, Any]:
    """Deterministic, rule-derived coaching text. Never fabricated."""
    shot_id = assessment_result.get("shot_id", "unknown shot")
    shot_name = str(shot_id).replace("_", " ")
    evaluations = assessment_result.get("rule_evaluations", [])
    passes = [e for e in evaluations if e.get("status") == "PASS"]
    fails = [e for e in evaluations if e.get("status") == "FAIL"]
    warns = [e for e in evaluations if e.get("status") == "WARN"]
    unknown = [e for e in evaluations if e.get("status") == "INSUFFICIENT_DATA"]

    strengths = [f"{e['display_name']} is within the reference range." for e in passes]
    improvements, drills, obs, phase_recs = [], [], [], []
    for e in fails + warns:
        measured, expected = e.get("measured_value"), e.get("expected_range") or {}
        detail = ""
        if measured is not None and expected:
            detail = f" Measured: {measured:.1f}, reference {expected.get('min')}–{expected.get('max')}."
        sev = "needs attention" if e.get("status") == "FAIL" else "is slightly outside the reference range"
        improvements.append(f"{e['display_name']} {sev}.{detail}")
        drills.append({
            "drill_name": f"Focus Drill: {e['display_name']}",
            "description": e.get("coaching_hint") or (
                f"Practise the {shot_name} focusing on {e['display_name'].lower()}. "
                "Consult a qualified coach for personalised guidance."),
        })
        if e.get("phase"):
            phase_recs.append({"phase": e["phase"], "recommendation": e.get("coaching_hint") or
                               f"Review {e['display_name'].lower()} in this phase."})
    for e in passes + fails + warns:
        if e.get("measured_value") is not None:
            obs.append(f"{e['display_name']}: {e['measured_value']:.1f} ({e['status']}).")
    if unknown:
        improvements.append(f"{len(unknown)} check(s) could not be assessed because joints were not clearly visible.")

    if not strengths and not improvements:
        summary = f"Analysis complete for {shot_name}. Insufficient biomechanical data was available for a detailed assessment."
    else:
        summary = (f"Analysis complete for {shot_name}. {len(passes)} technique checks passed, "
                   f"{len(warns)} slightly outside range, {len(fails)} need attention.")
    return {
        "feedback_mode": "DETERMINISTIC_RULE_FALLBACK",
        "fallback_reason": fallback_reason,
        "summary": summary,
        "strengths": strengths,
        "areas_for_improvement": improvements,
        "joint_angle_observations": obs,
        "phase_recommendations": phase_recs,
        "drills": drills,
        "confidence_and_limitations": LIMITATIONS,
        "technique_score_disclaimer": TECHNIQUE_SCORE_DISCLAIMER,
        "unvalidated_rules_disclaimer": UNVALIDATED_RULES_DISCLAIMER,
    }


class GeminiFeedbackService:
    def __init__(self, api_key: str | None, model: str = "gemini-2.5-flash", timeout_seconds: float = 30.0,
                 client: Any | None = None):
        self._api_key = api_key
        self._model = model
        self._timeout = timeout_seconds
        self._client = client
        self._gemini_available = client is not None
        if client is None and api_key:
            try:
                from google import genai

                self._client = genai.Client(api_key=api_key)
                self._gemini_available = True
                logger.info("GeminiFeedbackService initialised (model=%s).", model)
            except ImportError:
                logger.warning("google-genai not installed; using deterministic fallback.")
        elif client is None:
            logger.warning("GEMINI_API_KEY not configured; using DETERMINISTIC_RULE_FALLBACK.")

    @property
    def is_gemini_available(self) -> bool:
        return self._gemini_available

    async def generate_feedback(self, assessment_result: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        if assessment_result.get("overall_status") == "ABSTAINED":
            return {
                "feedback_mode": "ABSTAINED_NO_ASSESSMENT",
                "summary": "The shot could not be recognised with enough confidence, so no technique feedback is given.",
                "strengths": [], "areas_for_improvement": [], "drills": [],
                "confidence_and_limitations": LIMITATIONS,
                "technique_score_disclaimer": TECHNIQUE_SCORE_DISCLAIMER,
                "unvalidated_rules_disclaimer": UNVALIDATED_RULES_DISCLAIMER,
            }
        if not self._gemini_available:
            return _build_deterministic_fallback(
                assessment_result, "GEMINI_API_KEY not configured or google-genai package not installed.")

        facts = build_facts(assessment_result, context)
        try:
            raw = await asyncio.wait_for(self._call_model(facts), timeout=self._timeout)
            data = json.loads(raw)
            if not isinstance(data, dict) or "summary" not in data:
                raise ValueError("Gemini JSON missing required fields")
            bad = numeric_guard(data, facts)
            if bad:
                raise ValueError(f"numeric guard rejected ungrounded numbers {bad[:5]}")
            return {
                "feedback_mode": "LLM_GENERATED",
                "summary": str(data.get("summary", "")),
                "strengths": [str(s) for s in data.get("strengths", [])],
                "areas_for_improvement": [str(s) for s in data.get("areas_for_improvement", [])],
                "joint_angle_observations": [str(s) for s in data.get("joint_angle_observations", [])],
                "phase_recommendations": [r for r in data.get("phase_recommendations", []) if isinstance(r, dict)],
                "drills": [d for d in data.get("drills", []) if isinstance(d, dict) and "drill_name" in d
                           and "description" in d],
                "confidence_and_limitations": str(data.get("confidence_and_limitations") or LIMITATIONS),
                "model": self._model,
                "technique_score_disclaimer": TECHNIQUE_SCORE_DISCLAIMER,
                "unvalidated_rules_disclaimer": UNVALIDATED_RULES_DISCLAIMER,
            }
        except Exception as exc:  # noqa: BLE001
            logger.error("Gemini feedback failed (%r); using deterministic fallback.", exc)
            return _build_deterministic_fallback(assessment_result, f"Gemini error: {type(exc).__name__}: {exc}"[:200])

    async def _call_model(self, facts: dict[str, Any]) -> str:
        from google.genai import types

        prompt = (
            "VERIFIED FACTS (JSON):\n" + json.dumps(facts, indent=2, default=str) +
            "\n\nReturn JSON with exactly this shape:\n" + json.dumps(RESPONSE_SHAPE, indent=2) +
            "\nGive 2-3 actionable drills at most. Do not repeat the JSON of the facts."
        )
        resp = await self._client.aio.models.generate_content(
            model=self._model, contents=prompt,
            config=types.GenerateContentConfig(system_instruction=SYSTEM_INSTRUCTION, temperature=0.3,
                                               response_mime_type="application/json"))
        return resp.text
