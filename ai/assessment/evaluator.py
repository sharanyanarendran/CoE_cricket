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
            "summary_counts": {
                s: sum(1 for e in rule_evaluations if e["status"] == s)
                for s in ("PASS", "WARN", "FAIL", "INSUFFICIENT_DATA")
            },
        }

    def _evaluate_rule(self, rule: dict, metrics_by_id: dict) -> dict:
        rule_id = rule["rule_id"]
        metric = metrics_by_id.get(rule.get("metric_id", rule_id))
        expected = rule.get("expected_range", {})
        lo, hi = _bound(expected, "min"), _bound(expected, "max")

        base = {
            "rule_id": rule_id,
            "display_name": rule["display_name"],
            "phase": rule.get("phase_measured"),
            "feature": (metric or {}).get("feature"),
            "unit": (metric or {}).get("unit"),
            "validation_status": rule["validation_status"],
            "source_reference": rule["source_reference"],
            "evidence_notes": rule.get("evidence_notes", ""),
            "last_reviewed_by": rule.get("last_reviewed_by"),
            "coaching_hint": rule.get("coaching_hint"),
            "expected_range": {"min": lo, "max": hi},
        }
        min_conf = float(rule.get("confidence_requirement", DEFAULT_MIN_CONFIDENCE))

        if metric is None or not metric.get("valid", False) or metric.get("value") is None:
            return {**base, "status": "INSUFFICIENT_DATA", "measured_value": None, "confidence": 0.0,
                    "deviation": None, "reason": "Required joints not sufficiently visible."}
        if metric.get("confidence", 0.0) < min_conf:
            return {**base, "status": "INSUFFICIENT_DATA", "measured_value": None,
                    "confidence": metric.get("confidence", 0.0), "deviation": None,
                    "reason": f"Keypoint confidence {metric.get('confidence', 0.0):.2f} below required {min_conf:.2f}."}
        if lo is None and hi is None:
            return {**base, "status": "INSUFFICIENT_DATA", "measured_value": metric["value"],
                    "confidence": metric["confidence"], "deviation": None,
                    "reason": "Rule has no numeric criterion."}

        value = float(metric["value"])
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
            "confidence": metric["confidence"],
            "evidence_frame_index": metric.get("evidence_frame_index"),
            "evidence_timestamp_ms": metric.get("evidence_timestamp_ms"),
        }
