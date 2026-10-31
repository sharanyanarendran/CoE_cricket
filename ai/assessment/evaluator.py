"""
Technique Assessment Evaluator.
Loads rules from configs/technique_rules.v1.json.
All rules carry validation_status and source_reference.
Technique score is None by default until a validated methodology exists.
No Gemini or LLM dependency.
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
                "shot_id": shot_id,
                "overall_status": "ABSTAINED",
                "technique_score": None,
                "technique_score_disclaimer": TECHNIQUE_SCORE_DISCLAIMER,
                "rules_version": self._rules_version,
                "rule_evaluations": [],
            }

        metrics_by_id = {
            m["metric_id"]: m for m in biomechanics_result.get("metrics", [])
        }

        rule_evaluations = []
        for rule_id, rule in self._rules.items():
            # Filter by applicable shots
            if shot_id not in rule.get("applicable_shots", []):
                continue
            # Filter by applicable handedness
            if handedness not in rule.get("applicable_handedness", ["RIGHT", "LEFT", "UNKNOWN"]):
                continue

            evaluation = self._evaluate_rule(rule, metrics_by_id, handedness)
            rule_evaluations.append(evaluation)

        assessed_count = sum(
            1 for e in rule_evaluations if e["status"] in ("PASS", "FAIL", "WARN")
        )
        overall = (
            "ASSESSED" if assessed_count > 0
            else "INSUFFICIENT_DATA" if rule_evaluations
            else "PARTIALLY_ASSESSED"
        )

        return {
            "shot_id": shot_id,
            "overall_status": overall,
            "technique_score": None,  # Always None until validated methodology exists
            "technique_score_disclaimer": TECHNIQUE_SCORE_DISCLAIMER,
            "rules_version": self._rules_version,
            "rule_evaluations": rule_evaluations,
        }

    def _evaluate_rule(
        self, rule: dict, metrics_by_id: dict, handedness: str
    ) -> dict:
        rule_id = rule["rule_id"]
        metric = metrics_by_id.get(rule_id)

        base = {
            "rule_id": rule_id,
            "display_name": rule["display_name"],
            "validation_status": rule["validation_status"],
            "source_reference": rule["source_reference"],
            "evidence_notes": rule.get("evidence_notes", ""),
            "last_reviewed_by": rule.get("last_reviewed_by"),
        }

        if metric is None or not metric.get("valid", False) or metric.get("value") is None:
            return {**base, "status": "INSUFFICIENT_DATA", "measured_value": None, "expected_range": None}

        value = metric["value"]
        expected = rule.get("expected_range", {})
        min_val = expected.get("min_degrees") or expected.get("min_ratio")
        max_val = expected.get("max_degrees") or expected.get("max_ratio")

        base["measured_value"] = value
        base["expected_range"] = {"min": min_val, "max": max_val}

        if min_val is not None and max_val is not None:
            if min_val <= value <= max_val:
                return {**base, "status": "PASS"}
            elif (value < min_val * 0.85) or (value > max_val * 1.15):
                return {**base, "status": "FAIL"}
            else:
                return {**base, "status": "WARN"}

        return {**base, "status": "INSUFFICIENT_DATA"}
