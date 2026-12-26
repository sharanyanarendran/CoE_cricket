"""
Technique Assessment Evaluator (no LLM dependency).

Rules are loaded from a versioned config (default: configs/technique_rules.v1.json).
Each rule may declare:
  rule_id, metric_id (defaults to rule_id), display_name, applicable_shots, applicable_handedness,
  phase_measured, expected_range {min_*/max_*}, minor_tolerance, confidence_requirement,
  validation_status, source_reference, evidence_notes, coaching_hint.

Status semantics
  PASS               value inside expected range
  WARN               outside range by <= minor tolerance   (minor deviation)
  FAIL               outside range by  > minor tolerance   (significant deviation)
  INSUFFICIENT_DATA  required joints not visible / confidence below requirement (unable to assess)

Technique score is always None until a coach-approved scoring methodology exists.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from ai.interfaces import IAssessmentService

TECHNIQUE_SCORE_DISCLAIMER = (
    "Technique score is null until a validated scoring methodology is "
    "established and approved by a qualified cricket coach."
)
PHASE_CRITICALITY_WEIGHTS = {
    "SHOT_EXECUTION": 1.35,
    "STRIDE": 1.20,
    "BACKLIFT": 1.00,
    "STANCE": 0.85,
    "FOLLOW_THROUGH": 0.80,
}


def compute_biomechanical_index(rule_evaluations: list[dict[str, Any]]) -> dict[str, Any]:
    """Continuous severity-weighted biomechanical index (0-100) weighted by phase criticality & confidence."""
    assessed = [
        e for e in rule_evaluations
        if e.get("status") in ("PASS", "WARN", "FAIL") and e.get("rule_score") is not None
    ]
    total = len(rule_evaluations)
    if not assessed:
        return {
            "score": None,
            "grade": "N/A",
            "coverage_ratio": 0.0,
            "assessed_rules": 0,
            "total_rules": total,
            "method": "CONTINUOUS_SEVERITY_WEIGHTED_V1",
        }
    weighted_sum = 0.0
    weight_total = 0.0
    for e in assessed:
        phase_w = PHASE_CRITICALITY_WEIGHTS.get(str(e.get("phase") or ""), 1.0)
        conf_w = max(0.5, float(e.get("confidence") or 0.7))
        w = phase_w * conf_w
        weighted_sum += w * float(e["rule_score"])
        weight_total += w
    score = round(weighted_sum / max(weight_total, 1e-6), 1)
    if score >= 88:
        grade = "A"
    elif score >= 76:
        grade = "B"
    elif score >= 62:
        grade = "C"
    elif score >= 48:
        grade = "D"
    else:
        grade = "F"
    return {
        "score": score,
        "grade": grade,
        "coverage_ratio": round(len(assessed) / max(total, 1), 3),
        "assessed_rules": len(assessed),
        "total_rules": total,
        "method": "CONTINUOUS_SEVERITY_WEIGHTED_V1",
    }


def compute_pillar_scores(
    rule_evaluations: list[dict[str, Any]],
    biomechanics_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """3-Pillar coaching breakdown (Head & Balance 30%, Lower Body Drive 35%, Swing & Timing 35%)."""
    def _avg(scores: list[float]) -> float | None:
        return round(sum(scores) / len(scores), 1) if scores else None

    head_scores: list[float] = []
    lower_scores: list[float] = []
    swing_scores: list[float] = []

    for e in rule_evaluations:
        rs = e.get("rule_score")
        if e.get("status") not in ("PASS", "WARN", "FAIL") or rs is None:
            continue
        rid = str(e.get("rule_id") or "")
        if any(k in rid for k in ("head_", "trunk_", "balance_")):
            head_scores.append(float(rs))
        elif any(k in rid for k in ("knee_", "base_width", "stride_", "foot_")):
            lower_scores.append(float(rs))
        elif any(k in rid for k in ("elbow_", "wrist_", "bat_")):
            swing_scores.append(float(rs))
        else:
            swing_scores.append(float(rs))

    # Fold in CCVR Head Stability Index if valid
    hs_val = None
    if biomechanics_result:
        hs = next(
            (m for m in biomechanics_result.get("metrics", []) if m.get("metric_id") == "head_stability_index__STRIDE" and m.get("valid")),
            None,
        )
        if hs and hs.get("value") is not None:
            hs_val = float(hs["value"])
            # Ideal < 0.06 -> 100; decays smoothly above 0.06
            hs_score = 100.0 if hs_val <= 0.06 else max(15.0, 100.0 - ((hs_val - 0.06) / 0.18) * 65.0)
            head_scores.append(hs_score)

    return {
        "head_and_balance": _avg(head_scores),
        "lower_body_drive": _avg(lower_scores),
        "swing_and_timing": _avg(swing_scores),
        "head_stability_rms": round(hs_val, 4) if hs_val is not None else None,
        "weights": {"head_and_balance": 0.30, "lower_body_drive": 0.35, "swing_and_timing": 0.35},
    }

PROJECT_ROOT = Path(__file__).parent.parent.parent
DEFAULT_MIN_CONFIDENCE = 0.5


def _bound(expected: dict, kind: str) -> float | None:
    for key in (f"{kind}_degrees", f"{kind}_ratio", kind):
        if expected.get(key) is not None:
            return float(expected[key])
    return None


STATUSES = ("PASS", "WARN", "FAIL", "INSUFFICIENT_DATA", "SKIPPED")
HIGH_RELIABILITY_CONFIDENCE = 0.8  # keypoint-model confidence band, not a coaching threshold


def compute_summary_counts(rule_evaluations: list[dict[str, Any]]) -> dict[str, int]:
    """Counts derived directly from the checklist so they can never disagree with it.

    Invariant: sum of the per-status counts == ``total`` == len(rule_evaluations).
    Statuses outside the known set are counted under their own key.
    """
    counts: dict[str, int] = {s: 0 for s in STATUSES}
    for e in rule_evaluations:
        s = e.get("status") or "UNKNOWN"
        counts[s] = counts.get(s, 0) + 1
    counts["total"] = len(rule_evaluations)
    return counts


def _unit_from_range(expected: dict) -> str | None:
    if any(k.endswith("_degrees") for k in expected):
        return "degrees"
    if any(k.endswith("_ratio") for k in expected):
        return "ratio"
    return None


def _reliability(confidence: float | None, min_conf: float, has_value: bool) -> str:
    if not has_value:
        return "UNAVAILABLE"
    c = confidence or 0.0
    if c >= HIGH_RELIABILITY_CONFIDENCE:
        return "HIGH"
    return "MEDIUM" if c >= min_conf else "LOW"


def select_primary_issue(rule_evaluations: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Most important *assessed* issue: FAILs before WARNs, then largest deviation relative to the
    reference-range width. INSUFFICIENT_DATA entries are never candidates. Returns None if nothing failed."""
    def rel(e: dict[str, Any]) -> float:
        r = e.get("expected_range") or {}
        lo, hi = r.get("min"), r.get("max")
        width = (hi - lo) if lo is not None and hi is not None else abs(hi if hi is not None else (lo or 1.0))
        return abs(e.get("deviation") or 0.0) / (width or 1.0)

    for status in ("FAIL", "WARN"):
        cands = [e for e in rule_evaluations if e.get("status") == status and e.get("measured_value") is not None]
        if cands:
            e = max(cands, key=lambda x: (rel(x), x.get("confidence") or 0.0))
            return {
                "rule_id": e["rule_id"], "display_name": e["display_name"], "status": status,
                "phase": e.get("phase"), "measured_value": e["measured_value"], "unit": e.get("unit"),
                "deviation": e.get("deviation"), "relative_deviation": round(rel(e), 3),
                "expected_range": e.get("expected_range"), "confidence": e.get("confidence"),
                "coaching_hint": e.get("coaching_hint"),
                "basis": "Largest deviation from an UNVALIDATED placeholder reference range, relative to range width.",
            }
    return None


class AssessmentEvaluator(IAssessmentService):
    def __init__(self, rules_path: Path | None = None):
        if rules_path is None:
            rules_path = PROJECT_ROOT / "configs" / "technique_rules.v1.json"
        with open(rules_path) as f:
            self._rules_data = json.load(f)
        self._rules_version = self._rules_data["rules_version"]
        self._rules = {r["rule_id"]: r for r in self._rules_data["rules"]}

    def assess(
        self,
        shot_result: dict[str, Any],
        biomechanics_result: dict[str, Any],
        context: dict[str, Any],
    ) -> dict[str, Any]:
        shot_id = shot_result.get("shot_id")
        handedness = context.get("batsman_handedness", "UNKNOWN")

        if shot_result.get("status") == "ABSTAIN" or not shot_id:
            return {
                "shot_id": shot_id or "unknown",
                "overall_status": "ABSTAINED",
                "technique_score": None,
                "technique_score_disclaimer": TECHNIQUE_SCORE_DISCLAIMER,
                "rules_version": self._rules_version,
                "rule_evaluations": [],
                "summary_counts": compute_summary_counts([]),
            }

        metrics_by_id = {m["metric_id"]: m for m in biomechanics_result.get("metrics", [])}

        rule_evaluations = []
        for rule in self._rules.values():
            if shot_id not in rule.get("applicable_shots", []):
                continue
            if handedness not in rule.get("applicable_handedness", ["RIGHT", "LEFT", "UNKNOWN"]):
                continue
            rule_evaluations.append(self._evaluate_rule(rule, metrics_by_id, context))

        assessed = sum(1 for e in rule_evaluations if e["status"] in ("PASS", "FAIL", "WARN"))
        if not rule_evaluations:
            overall = "INSUFFICIENT_DATA"
        elif assessed == 0:
            overall = "INSUFFICIENT_DATA"
        elif assessed < len(rule_evaluations):
            overall = "PARTIALLY_ASSESSED"
        else:
            overall = "ASSESSED"

        return {
            "shot_id": shot_id,
            "overall_status": overall,
            "technique_score": None,
            "technique_score_disclaimer": TECHNIQUE_SCORE_DISCLAIMER,
            "biomechanical_index": compute_biomechanical_index(rule_evaluations),
            "pillar_scores": compute_pillar_scores(rule_evaluations, biomechanics_result),
            "rules_version": self._rules_version,
            "rule_evaluations": rule_evaluations,
            "summary_counts": compute_summary_counts(rule_evaluations),
            "primary_issue": select_primary_issue(rule_evaluations),
        }

    def _evaluate_rule(self, rule: dict, metrics_by_id: dict, context: dict[str, Any] | None = None) -> dict:
        ctx = context or {}
        rule_id = rule["rule_id"]
        metric = metrics_by_id.get(rule.get("metric_id", rule_id))
        expected = rule.get("expected_range", {})
        lo, hi = _bound(expected, "min"), _bound(expected, "max")
        min_conf = float(rule.get("confidence_requirement", DEFAULT_MIN_CONFIDENCE))
        unit = (metric or {}).get("unit") or _unit_from_range(expected)

        # Anthropometric normalization for ratio-based stance/stride bounds when height is known
        anthro_adjusted = False
        height_cm = ctx.get("player_height_cm")
        if height_cm is not None and unit == "ratio" and lo is not None and hi is not None:
            try:
                h_scale = max(0.85, min(1.15, float(height_cm) / 175.0))
                if abs(h_scale - 1.0) >= 0.04:
                    pad = 0.05 * abs(hi - lo) * abs(h_scale - 1.0) * 5.0
                    lo = round(lo - pad, 3)
                    hi = round(hi + pad, 3)
                    anthro_adjusted = True
            except (TypeError, ValueError):
                pass

        base = {
            "rule_id": rule_id,
            "display_name": rule["display_name"],
            "phase": rule.get("phase_measured"),
            "feature": (metric or {}).get("feature"),
            "unit": unit,
            "measurement_basis": "2D_IMAGE_PLANE_ESTIMATE",
            "validation_status": rule["validation_status"],
            "source_reference": rule["source_reference"],
            "evidence_notes": rule.get("evidence_notes", ""),
            "last_reviewed_by": rule.get("last_reviewed_by"),
            "coaching_hint": rule.get("coaching_hint"),
            "expected_range": {"min": lo, "max": hi},
            "min_confidence_required": min_conf,
            "anthropometric_adjusted": anthro_adjusted,
        }
        raw_value = (metric or {}).get("value")
        raw_conf = float((metric or {}).get("confidence", 0.0) or 0.0)

        def insufficient(reason: str, observed: float | None, conf: float) -> dict:
            # Never expose a measured_value here: an unassessed reading must not look like a pass/fail.
            return {**base, "status": "INSUFFICIENT_DATA", "measured_value": None, "observed_value": observed,
                    "confidence": conf, "deviation": None, "rule_score": None, "reason": reason,
                    "attribution": f"Abstained: {reason}",
                    "reliability": _reliability(conf, min_conf, False),
                    "frames_used": (metric or {}).get("frames_used", 0)}

        if metric is None or not metric.get("valid", False) or raw_value is None:
            why = (metric or {}).get("invalidity_reason") or "Required joints not sufficiently visible."
            return insufficient(why, None, 0.0)
        if raw_conf < min_conf:
            return insufficient(
                f"Keypoint confidence {raw_conf:.2f} below required {min_conf:.2f}; reading not assessed.",
                float(raw_value), raw_conf)
        if lo is None and hi is None:
            return insufficient("Rule has no numeric criterion.", float(raw_value), raw_conf)

        value = float(raw_value)
        below = (lo - value) if lo is not None and value < lo else 0.0
        above = (value - hi) if hi is not None and value > hi else 0.0
        deviation = round(above - below if above else -below, 3)
        magnitude = max(below, above)
        width = max(1e-6, (hi - lo) if (lo is not None and hi is not None) else abs(hi if hi is not None else lo))
        tolerance = float(rule.get("minor_tolerance", 0.15 * width))

        if magnitude == 0:
            status = "PASS"
            if lo is not None and hi is not None:
                center = 0.5 * (lo + hi)
                dist_norm = min(1.0, abs(value - center) / max(0.5 * width, 1e-6))
                rule_score = round(100.0 - 14.0 * (dist_norm ** 1.6), 1)
            else:
                rule_score = 95.0
        else:
            status = "WARN" if magnitude <= tolerance else "FAIL"
            rule_score = round(max(15.0, 85.0 * math.exp(-1.55 * (magnitude / width))), 1)

        frames_used = metric.get("frames_used", 0)
        phase_lbl = str(rule.get("phase_measured") or "clip").replace("_", " ").title()
        attribution = f"Scored ({rule_score:.0f}/100) at {raw_conf * 100:.0f}% joint confidence across {frames_used} frame(s) in {phase_lbl}."
        if anthro_adjusted:
            attribution += f" Bounds calibrated for {height_cm:.0f} cm height."

        return {
            **base,
            "status": status,
            "measured_value": value,
            "deviation": deviation,
            "rule_score": rule_score,
            "confidence": raw_conf,
            "reliability": _reliability(raw_conf, min_conf, True),
            "attribution": attribution,
            "frames_used": frames_used,
            "evidence_frame_index": metric.get("evidence_frame_index"),
            "evidence_timestamp_ms": metric.get("evidence_timestamp_ms"),
        }
