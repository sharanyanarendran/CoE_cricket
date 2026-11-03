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
from pathlib import Path
from typing import Any

from ai.interfaces import IAssessmentService

TECHNIQUE_SCORE_DISCLAIMER = (
    "Technique score is null until a validated scoring methodology is "
    "established and approved by a qualified cricket coach."
)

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
            rule_evaluations.append(self._evaluate_rule(rule, metrics_by_id))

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
            "rules_version": self._rules_version,
            "rule_evaluations": rule_evaluations,
            "summary_counts": compute_summary_counts(rule_evaluations),
            "primary_issue": select_primary_issue(rule_evaluations),
        }

    def _evaluate_rule(self, rule: dict, metrics_by_id: dict) -> dict:
        rule_id = rule["rule_id"]
        metric = metrics_by_id.get(rule.get("metric_id", rule_id))
        expected = rule.get("expected_range", {})
        lo, hi = _bound(expected, "min"), _bound(expected, "max")
        min_conf = float(rule.get("confidence_requirement", DEFAULT_MIN_CONFIDENCE))

        base = {
            "rule_id": rule_id,
            "display_name": rule["display_name"],
            "phase": rule.get("phase_measured"),
            "feature": (metric or {}).get("feature"),
            "unit": (metric or {}).get("unit") or _unit_from_range(expected),
            "measurement_basis": "2D_IMAGE_PLANE_ESTIMATE",
            "validation_status": rule["validation_status"],
            "source_reference": rule["source_reference"],
            "evidence_notes": rule.get("evidence_notes", ""),
            "last_reviewed_by": rule.get("last_reviewed_by"),
            "coaching_hint": rule.get("coaching_hint"),
            "expected_range": {"min": lo, "max": hi},
            "min_confidence_required": min_conf,
        }
        raw_value = (metric or {}).get("value")
        raw_conf = float((metric or {}).get("confidence", 0.0) or 0.0)

        def insufficient(reason: str, observed: float | None, conf: float) -> dict:
            # Never expose a measured_value here: an unassessed reading must not look like a pass/fail.
            return {**base, "status": "INSUFFICIENT_DATA", "measured_value": None, "observed_value": observed,
                    "confidence": conf, "deviation": None, "reason": reason,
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
        width = (hi - lo) if (lo is not None and hi is not None) else abs(hi if hi is not None else lo)
        tolerance = float(rule.get("minor_tolerance", 0.15 * width))

        if magnitude == 0:
            status = "PASS"
        elif magnitude <= tolerance:
            status = "WARN"
        else:
            status = "FAIL"

        return {
            **base,
            "status": status,
            "measured_value": value,
            "deviation": deviation,
            "confidence": raw_conf,
            "reliability": _reliability(raw_conf, min_conf, True),
            "frames_used": metric.get("frames_used"),
            "evidence_frame_index": metric.get("evidence_frame_index"),
            "evidence_timestamp_ms": metric.get("evidence_timestamp_ms"),
        }
