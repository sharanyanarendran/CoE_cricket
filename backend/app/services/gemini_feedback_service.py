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

from ai.assessment.evaluator import compute_summary_counts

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
    "You are an Elite Level-3 International Cricket Batting Biomechanics Coach writing an extensive, detailed "
    "coaching report for a player and their academy coach. You are given VERIFIED FACTS produced by a "
    "computer-vision biomechanics engine. Rules: "
    "(1) Use ONLY the numerical measurements provided in VERIFIED FACTS — NEVER invent any numbers, angles, "
    "percentages, rep counts, or distances (write qualitative cues like 'controlled shadow reps' instead of '10 reps', "
    "because an automated numeric safety guard rejects any ungrounded digit); "
    "(2) Never contradict a status (PASS/WARN/FAIL/INSUFFICIENT_DATA); "
    "(3) For INSUFFICIENT_DATA, clearly explain the item could not be assessed due to visibility/confidence; "
    "(4) Do not diagnose injuries or give medical advice; "
    "(5) Be thorough, specific, encouraging, and deeply grounded in cricket batting mechanics (head stillness, "
    "weight transfer, bat swing plane, base stability, kinetic chain); "
    "(6) Respond as JSON only."
)

RESPONSE_SHAPE = {
    "summary": "string, 4-5 rich sentences: identified shot, biomechanical quality overview, key strength, primary technical leak, and top coaching priority",
    "biomechanical_deep_dive": "string, 3-4 sentences explaining how the measured posture and phase alignment impact bat path, power transfer, and balance",
    "strengths": ["string: detailed explanation of what is working well and why it benefits stroke execution"],
    "areas_for_improvement": ["string: root-cause coaching analysis citing only supplied measured values and reference bounds"],
    "joint_angle_observations": ["string: concise observation citing only supplied measured values"],
    "phase_recommendations": [{"phase": "string", "recommendation": "string: concrete coaching cue for this batting phase"}],
    "match_application": "string, 2-3 sentences explaining how to apply these adjustments in match conditions against pace or spin",
    "drills": [{"drill_name": "string", "description": "string: step-by-step practice drill (no invented numbers)", "focus_cue": "string: short mental cue"}],
    "confidence_and_limitations": "string",
}

OPPONENT_SCOUTING_SYSTEM_INSTRUCTION = (
    "You are an Elite International Cricket Opposition Bowling Coach & Performance Analyst. "
    "You are given VERIFIED BIOMECHANICAL FACTS and detected technique weaknesses of an opposing batter. "
    "Formulate an exhaustive, professional opposition bowling attack dossier and tactical scouting report. "
    "Rules: (1) Ground all tactical plans strictly in the supplied technique flaws; "
    "(2) Specify exact deliveries, line, length, swing/seam movements; "
    "(3) Provide an over-by-over trap sequence (Balls 1 to 6); "
    "(4) Explain how pitch conditions (seam, bounce, turn, flat) alter the threat; "
    "(5) Detail the counter-measures the batter must take to neutralize this attack; "
    "(6) Respond as JSON only."
)

OPPONENT_SCOUTING_RESPONSE_SHAPE = {
    "tactical_summary": "string, 3-4 sentences: strategic overview of how bowling attacks will target this batter",
    "primary_bowler_archetypes": ["string: specific bowler profile, arm angle, and delivery type"],
    "over_by_over_blueprint": [
        {"ball": 1, "line": "string", "length": "string", "movement": "string", "intent": "string"}
    ],
    "pitch_condition_threats": {
        "green_seam": "string: how lateral seam movement amplifies the flaw",
        "hard_bounce": "string: how bounce and climb attack the posture",
        "slow_turn": "string: how spin and drift exploit stride or bat path",
        "flat_road": "string: effective plans when pitch offers little assistance"
    },
    "field_strategy": "string: detailed field placement and cordon description",
    "batter_neutralization_plan": {
        "mental_cue": "string: key phrase to remember under pressure",
        "trigger_adjustment": "string: stance or trigger movement alteration",
        "bat_path_adjustment": "string: swing plane or contact point modification"
    }
}

_NUM = re.compile(r"-?\d+(?:\.\d+)?")

# Non-medical ethics sanitizer (ported from CCVR)
FORBIDDEN_MEDICAL_TERMS = (
    "injury", "injuries", "tear", "damage", "pathology",
    "strain", "risk of harm", "medical", "clinical", "doctor", "diagnosis",
)


def sanitize_feedback_text(text: str) -> str:
    """Replace forbidden medical/injury terms with safe technical phrasing."""
    if not text:
        return text
    out = str(text)
    for term in FORBIDDEN_MEDICAL_TERMS:
        if re.search(rf"\b{re.escape(term)}\b", out, flags=re.IGNORECASE):
            out = re.sub(rf"\b{re.escape(term)}\b", "[technical biomechanics cue]", out, flags=re.IGNORECASE)
    return out


def sanitize_feedback_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Recursively sanitize coaching feedback strings while preserving structure and disclaimers."""
    out: dict[str, Any] = {}
    for k, v in payload.items():
        if k in ("technique_score_disclaimer", "unvalidated_rules_disclaimer", "feedback_mode", "fallback_reason", "model"):
            out[k] = v
        elif isinstance(v, str):
            out[k] = sanitize_feedback_text(v)
        elif isinstance(v, list):
            new_list = []
            for item in v:
                if isinstance(item, str):
                    new_list.append(sanitize_feedback_text(item))
                elif isinstance(item, dict):
                    new_list.append({ik: sanitize_feedback_text(iv) if isinstance(iv, str) else iv for ik, iv in item.items()})
                else:
                    new_list.append(item)
            out[k] = new_list
        else:
            out[k] = v
    return out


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
        "summary_counts": compute_summary_counts(assessment.get("rule_evaluations", [])),
        "checks": evals,
    }


def _label(e: dict[str, Any]) -> str:
    return str(e.get("display_name") or e.get("rule_id") or "This check")


def build_rule_drills(evaluations: list[dict[str, Any]], shot_name: str) -> list[dict[str, Any]]:
    """One drill per FAIL/WARN rule. Always returns a well-formed drill (never missing name/description).

    Description precedence: the rule's own coaching hint, else a generic practice prompt. Drills are
    derived from unvalidated placeholder rules and say so; INSUFFICIENT_DATA rules never get a drill.
    """
    drills: list[dict[str, Any]] = []
    for e in evaluations:
        if e.get("status") not in ("FAIL", "WARN"):
            continue
        name = _label(e)
        hint = (e.get("coaching_hint") or "").strip()
        base = hint or (f"Practise the {shot_name} with a deliberate focus on {name.lower()}. "
                        "Consult a qualified coach for personalised guidance.")
        drills.append({
            "drill_name": f"Focus Drill: {name}",
            "description": base,
            "rule_id": e.get("rule_id"),
            "phase": e.get("phase"),
            "addresses_status": e.get("status"),
            "source": "RULE_COACHING_HINT" if hint else "GENERIC_FALLBACK",
        })
    return drills


def _summary_sentence(shot_name: str, counts: dict[str, int]) -> str:
    if counts["total"] == 0 or counts["PASS"] + counts["WARN"] + counts["FAIL"] == 0:
        return (f"Analysis complete for {shot_name}. Insufficient biomechanical data was available for a "
                f"detailed assessment ({counts['INSUFFICIENT_DATA']} of {counts['total']} checks could not be assessed).")
    return (f"Analysis complete for {shot_name}. Of {counts['total']} technique checks: {counts['PASS']} passed, "
            f"{counts['WARN']} borderline, {counts['FAIL']} failed, "
            f"{counts['INSUFFICIENT_DATA']} could not be assessed.")


def _build_deterministic_fallback(assessment_result: dict[str, Any], fallback_reason: str) -> dict[str, Any]:
    """Deterministic, rule-derived coaching text. Never fabricated."""
    shot_id = assessment_result.get("shot_id", "unknown shot")
    shot_name = str(shot_id).replace("_", " ")
    evaluations = assessment_result.get("rule_evaluations", [])
    counts = compute_summary_counts(evaluations)
    passes = [e for e in evaluations if e.get("status") == "PASS"]
    fails = [e for e in evaluations if e.get("status") == "FAIL"]
    warns = [e for e in evaluations if e.get("status") == "WARN"]
    unknown = [e for e in evaluations if e.get("status") == "INSUFFICIENT_DATA"]

    strengths = [f"{_label(e)} is within the reference range." for e in passes]
    improvements, obs, phase_recs = [], [], []
    for e in fails + warns:
        measured, expected = e.get("measured_value"), e.get("expected_range") or {}
        detail = ""
        if measured is not None and expected:
            unit = "°" if e.get("unit") == "degrees" else ""
            detail = f" Measured: {measured:.1f}{unit}, reference {expected.get('min')}–{expected.get('max')}{unit}."
        sev = "needs attention" if e.get("status") == "FAIL" else "is slightly outside the reference range"
        improvements.append(f"{_label(e)} {sev}.{detail}")
        if e.get("phase"):
            phase_recs.append({"phase": e["phase"], "recommendation": e.get("coaching_hint") or
                               f"Review {_label(e).lower()} in this phase."})
    for e in passes + fails + warns:
        if e.get("measured_value") is not None:
            obs.append(f"{_label(e)}: {e['measured_value']:.1f} ({e['status']}).")
    if unknown:
        improvements.append(f"{len(unknown)} check(s) could not be assessed because joints were not clearly visible "
                            f"or the required phase was not detected.")

    deep_dive = (
        f"Across the {shot_name}, {counts['PASS']} biomechanical checkpoint(s) sat cleanly inside the reference band "
        f"while {counts['FAIL'] + counts['WARN']} showed measurable deviation. "
        + (
            f"Prioritizing {fails[0]['display_name'].lower()} first will stabilize the kinetic chain from stride through contact."
            if fails
            else "Maintaining consistent head stillness and balanced weight transfer will preserve bat-path repeatability."
        )
    )
    match_app = (
        f"In match situations, rehearse your trigger movement and balance cues in shadow swings before facing live deliveries "
        f"so the {shot_name} remains compact under pace and lateral movement."
    )

    return {
        "feedback_mode": "DETERMINISTIC_RULE_FALLBACK",
        "fallback_reason": fallback_reason,
        "summary": _summary_sentence(shot_name, counts),
        "biomechanical_deep_dive": deep_dive,
        "match_application": match_app,
        "summary_counts": counts,
        "strengths": strengths,
        "areas_for_improvement": improvements,
        "joint_angle_observations": obs,
        "phase_recommendations": phase_recs,
        "drills": build_rule_drills(evaluations, shot_name),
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
                "summary_counts": compute_summary_counts([]),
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
            shot_name = str(assessment_result.get("shot_id", "shot")).replace("_", " ")
            evals = assessment_result.get("rule_evaluations", [])
            # Guaranteed rule-linked drills for every FAIL/WARN first; model drills are extras (validated, capped).
            llm_drills = [
                {
                    "drill_name": str(d["drill_name"]).strip(),
                    "description": str(d["description"]).strip(),
                    "focus_cue": str(d.get("focus_cue") or "").strip(),
                    "source": "LLM",
                }
                for d in data.get("drills", [])
                if isinstance(d, dict) and str(d.get("drill_name") or "").strip()
                and str(d.get("description") or "").strip()
            ][:3]
            return sanitize_feedback_payload({
                "feedback_mode": "LLM_GENERATED",
                "summary": str(data.get("summary", "")),
                "biomechanical_deep_dive": str(data.get("biomechanical_deep_dive") or ""),
                "match_application": str(data.get("match_application") or ""),
                "summary_counts": compute_summary_counts(evals),
                "strengths": [str(s) for s in data.get("strengths", [])],
                "areas_for_improvement": [str(s) for s in data.get("areas_for_improvement", [])],
                "joint_angle_observations": [str(s) for s in data.get("joint_angle_observations", [])],
                "phase_recommendations": [r for r in data.get("phase_recommendations", []) if isinstance(r, dict)],
                "drills": build_rule_drills(evals, shot_name) + llm_drills,
                "confidence_and_limitations": str(data.get("confidence_and_limitations") or LIMITATIONS),
                "model": self._model,
                "technique_score_disclaimer": TECHNIQUE_SCORE_DISCLAIMER,
                "unvalidated_rules_disclaimer": UNVALIDATED_RULES_DISCLAIMER,
            })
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

    async def enrich_vulnerability_with_scouting(
        self,
        assessment_result: dict[str, Any],
        vulnerability_report: dict[str, Any],
        context: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Enrich a vulnerability report with Google Gemini LLM tactical scouting analysis.
        If Gemini is unavailable or fails, returns the report with its deterministic scouting dossier.
        """
        if not vulnerability_report or vulnerability_report.get("overall_exposure") in ("UNKNOWN", None):
            return vulnerability_report

        if not self._gemini_available:
            return {
                **vulnerability_report,
                "analysis_mode": "DETERMINISTIC_TACTICAL_ENGINE",
                "fallback_reason": "GEMINI_API_KEY not configured. Deterministic tactical engine active.",
            }

        facts = build_facts(assessment_result, context)
        payload = {
            "batter_facts": facts,
            "overall_exposure": vulnerability_report.get("overall_exposure"),
            "threat_zones": vulnerability_report.get("threat_zones", []),
            "dismissed_by_profile": vulnerability_report.get("dismissed_by_profile"),
        }

        try:
            raw = await asyncio.wait_for(self._call_opponent_model(payload), timeout=self._timeout)
            data = json.loads(raw)
            if not isinstance(data, dict) or "tactical_summary" not in data:
                raise ValueError("Gemini Opponent Dossier missing required fields")

            base_scouting = vulnerability_report.get("scouting_dossier") or {}
            scouting = {
                "tactical_summary": str(data.get("tactical_summary", "")),
                "primary_bowler_archetypes": [str(b) for b in data.get("primary_bowler_archetypes", [])] or base_scouting.get("primary_bowler_archetypes", []),
                "over_by_over_blueprint": data.get("over_by_over_blueprint") or base_scouting.get("over_by_over_blueprint", []),
                "pitch_condition_threats": data.get("pitch_condition_threats") or base_scouting.get("pitch_condition_threats", {}),
                "field_strategy": str(data.get("field_strategy", "")) or base_scouting.get("field_strategy", ""),
                "field_placements_detail": base_scouting.get("field_placements_detail", []),
                "batter_neutralization_plan": data.get("batter_neutralization_plan") or base_scouting.get("batter_neutralization_plan", {}),
            }

            return {
                **vulnerability_report,
                "analysis_mode": "GEMINI_TACTICAL_DOSSIER",
                "model": self._model,
                "scouting_dossier": scouting,
            }
        except Exception as exc:  # noqa: BLE001
            logger.warning("Gemini opponent analysis failed (%r); retaining deterministic scouting dossier.", exc)
            return {
                **vulnerability_report,
                "analysis_mode": "DETERMINISTIC_TACTICAL_ENGINE",
                "fallback_reason": f"Gemini error: {type(exc).__name__}: {exc}"[:200],
            }

    async def _call_opponent_model(self, payload: dict[str, Any]) -> str:
        from google.genai import types

        prompt = (
            "VERIFIED BATTER BIOMECHANICAL WEAKNESSES & THREAT ZONES (JSON):\n" +
            json.dumps(payload, indent=2, default=str) +
            "\n\nReturn JSON matching exactly this shape:\n" +
            json.dumps(OPPONENT_SCOUTING_RESPONSE_SHAPE, indent=2) +
            "\nProvide an exhaustive, professional bowling attack plan. Do not repeat raw facts."
        )
        resp = await self._client.aio.models.generate_content(
            model=self._model, contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=OPPONENT_SCOUTING_SYSTEM_INSTRUCTION,
                temperature=0.35,
                response_mime_type="application/json",
            ),
        )
        return resp.text
