"""Spec-driven rules baseline model."""

from typing import Dict

from criclens_assessment.models.base import BaseAssessmentModel
from criclens_assessment.models.registry import register_model
from criclens_assessment.rules_engine import RulesEngine
from criclens_contracts.models import FeatureBundle


class RulesAssessmentModel(BaseAssessmentModel):
    """Assessment model that predicts error probabilities directly via biomechanical specs."""

    model_id: str = "rules_baseline"
    name: str = "Spec-Driven Biomechanical Rules Baseline"

    def __init__(self, specs_dir: str | None = None) -> None:
        self.engine = RulesEngine(specs_dir=specs_dir)

    def predict_proba(self, bundle: FeatureBundle) -> Dict[str, float]:
        errors = self.engine.evaluate_all(bundle)
        return {e.error_id: e.probability for e in errors}


register_model(RulesAssessmentModel)
