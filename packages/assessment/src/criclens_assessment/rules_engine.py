"""Spec-driven rules engine reading specs/errors/*.yaml."""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional
import yaml

from criclens_contracts.models import (
    AssessmentError,
    CaptureMetadata,
    FeatureBundle,
    PhaseName,
)

logger = logging.getLogger(__name__)


class RuleDefinition:
    """Parsed error rule from YAML spec."""

    def __init__(self, data: Dict[str, Any]) -> None:
        self.id: str = data["id"]
        self.name: str = data["name"]
        self.phase: PhaseName = data.get("phase", "impact")
        self.description: str = data.get("description", "")
        self.linked_feature_ids: List[str] = data.get("linked_feature_ids", [])
        self.feedback_template: str = data.get("feedback_template", "")
        self.severity: str = data.get("severity", "medium")
        self.coaching_cue: str = data.get("coaching_cue", "")

        tref = data.get("threshold_reference", {})
        self.threshold_feature: str = tref.get("feature_id", self.linked_feature_ids[0] if self.linked_feature_ids else "")
        self.operator: str = tref.get("operator", ">")
        self.threshold_value: float = float(tref.get("threshold_value", 0.0))
        self.units: str = tref.get("units", "")
        self.confidence_min: float = float(tref.get("confidence_min", 0.50))


class RulesEngine:
    """Evaluates FeatureBundle against specs/errors/*.yaml error specifications."""

    def __init__(self, specs_dir: Optional[str] = None) -> None:
        if specs_dir is None:
            # Locate repo specs/errors relative to this package
            root = Path(__file__).resolve().parents[4]
            specs_dir = str(root / "specs" / "errors")

        self.specs_dir = Path(specs_dir)
        self.rules: Dict[str, RuleDefinition] = self._load_rules()

    def _load_rules(self) -> Dict[str, RuleDefinition]:
        rules: Dict[str, RuleDefinition] = {}
        if not self.specs_dir.exists():
            logger.warning("Specs directory %s does not exist.", self.specs_dir)
            return rules

        for yaml_path in self.specs_dir.glob("*.yaml"):
            try:
                data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
                rule = RuleDefinition(data)
                rules[rule.id] = rule
                logger.debug("Loaded error rule: %s from %s", rule.id, yaml_path.name)
            except Exception as e:
                logger.error("Failed loading spec %s: %s", yaml_path, e)

        return rules

    def evaluate_rule(
        self, rule: RuleDefinition, bundle: FeatureBundle
    ) -> AssessmentError:
        """Evaluates an individual error rule against features in bundle."""
        feature = bundle.features.get(rule.threshold_feature)
        measured_values: Dict[str, float] = {}

        for fid in rule.linked_feature_ids:
            if fid in bundle.features and bundle.features[fid].valid:
                measured_values[fid] = bundle.features[fid].value

        if not feature or not feature.valid:
            return AssessmentError(
                error_id=rule.id,
                name=rule.name,
                phase=rule.phase,
                probability=0.5,
                detected=False,
                abstained=True,
                abstain_reason=f"Feature '{rule.threshold_feature}' was invalid or unmeasurable",
                confidence=0.0,
                supporting_feature_ids=rule.linked_feature_ids,
                measured_values=measured_values,
                threshold_description=f"{rule.operator} {rule.threshold_value} {rule.units}",
            )

        val = feature.value
        conf = feature.confidence

        # Check confidence gating
        if conf < rule.confidence_min:
            return AssessmentError(
                error_id=rule.id,
                name=rule.name,
                phase=rule.phase,
                probability=0.5,
                detected=False,
                abstained=True,
                abstain_reason=(
                    f"Feature confidence ({conf:.2f}) below rubric threshold ({rule.confidence_min:.2f})"
                ),
                confidence=conf,
                supporting_feature_ids=rule.linked_feature_ids,
                measured_values=measured_values,
                threshold_description=f"{rule.operator} {rule.threshold_value} {rule.units}",
            )

        # Threshold test
        if rule.operator == ">":
            detected = val > rule.threshold_value
            margin = (val - rule.threshold_value) / max(abs(rule.threshold_value), 1.0)
        elif rule.operator == "<":
            detected = val < rule.threshold_value
            margin = (rule.threshold_value - val) / max(abs(rule.threshold_value), 1.0)
        elif rule.operator == ">=":
            detected = val >= rule.threshold_value
            margin = (val - rule.threshold_value) / max(abs(rule.threshold_value), 1.0)
        elif rule.operator == "<=":
            detected = val <= rule.threshold_value
            margin = (rule.threshold_value - val) / max(abs(rule.threshold_value), 1.0)
        else:
            detected = val == rule.threshold_value
            margin = 0.0

        # Calculate calibrated probability based on margin
        if detected:
            prob = 0.5 + 0.45 * min(1.0, max(0.1, margin + 0.2))
        else:
            prob = 0.5 - 0.45 * min(1.0, max(0.1, abs(margin) + 0.2))

        return AssessmentError(
            error_id=rule.id,
            name=rule.name,
            phase=rule.phase,
            probability=round(float(prob), 3),
            detected=detected,
            abstained=False,
            abstain_reason=None,
            confidence=round(float(conf), 3),
            supporting_feature_ids=rule.linked_feature_ids,
            measured_values=measured_values,
            threshold_description=f"{rule.operator} {rule.threshold_value} {rule.units}",
        )

    def evaluate_all(self, bundle: FeatureBundle) -> List[AssessmentError]:
        """Evaluates all loaded error specs."""
        return [self.evaluate_rule(rule, bundle) for rule in self.rules.values()]
