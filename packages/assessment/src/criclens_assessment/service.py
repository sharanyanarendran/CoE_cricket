"""Implementation of AssessmentService protocol for CricLens (Team B)."""

import logging
from typing import Optional, Tuple

from criclens_assessment.calibration import ConfidenceCalibrator
from criclens_assessment.feedback import FeedbackGenerator
from criclens_assessment.models.registry import get_model
from criclens_assessment.rules_engine import RulesEngine
from criclens_contracts.models import (
    AssessmentError,
    AssessmentResult,
    CaptureMetadata,
    FeatureBundle,
    FeedbackReport,
)
from criclens_contracts.protocols import AssessmentService

logger = logging.getLogger(__name__)


class AssessmentPipeline:
    """Production assessment pipeline implementing AssessmentService protocol."""

    def __init__(
        self,
        model_name: str = "xgboost",
        specs_dir: Optional[str] = None,
        min_feature_confidence: float = 0.55,
    ) -> None:
        self.model_name = model_name
        self.rules_engine = RulesEngine(specs_dir=specs_dir)
        self.calibrator = ConfidenceCalibrator(
            min_feature_confidence=min_feature_confidence
        )
        self.feedback_generator = FeedbackGenerator(
            rules_dict=self.rules_engine.rules
        )

        try:
            self.model = get_model(model_name)
        except Exception as e:
            logger.warning(
                "Model '%s' failed to load: %s. Falling back to 'rules_baseline'.",
                model_name,
                e,
            )
            self.model = get_model("rules_baseline")

    def assess(
        self, feature_bundle: FeatureBundle, metadata: CaptureMetadata
    ) -> Tuple[AssessmentResult, FeedbackReport]:
        """Assesses extracted biomechanical features and produces explainable feedback."""
        logger.info(
            "Running AssessmentPipeline (model=%s, height=%s, age=%s)",
            self.model_name,
            metadata.height_cm,
            metadata.age_band,
        )

        # 1. Evaluate baseline error rules
        raw_errors = self.rules_engine.evaluate_all(feature_bundle)

        # 2. Query model probabilities
        model_probs = self.model.predict_proba(feature_bundle)

        # 3. Calibrate and enforce abstention
        calibrated_errors = []
        detected_count = 0
        abstained_count = 0

        for raw_err in raw_errors:
            prob = model_probs.get(raw_err.error_id, raw_err.probability)
            calibrated = self.calibrator.calibrate_and_decide(
                raw_err, feature_bundle, model_prob=prob
            )
            calibrated_errors.append(calibrated)
            if calibrated.detected:
                detected_count += 1
            if calibrated.abstained:
                abstained_count += 1

        total = len(calibrated_errors)
        overall_abstained = (abstained_count == total)

        # 4. Overall technique score (0 to 100)
        # 100 base, subtract penalty per detected fault weighted by severity
        score = 100.0 - (detected_count * 18.0)
        score = max(20.0, min(100.0, score))

        summary = (
            f"Evaluated {total} technical checkpoints. "
            f"{detected_count} technical adjustments identified. "
            f"Overall biomechanical score: {score:.1f}/100."
        )

        assessment_result = AssessmentResult(
            errors=calibrated_errors,
            overall_score=score,
            abstained=overall_abstained,
            summary=summary,
        )

        # 5. Generate User-Facing Feedback Report
        feedback_report = self.feedback_generator.generate_report(
            assessment_result=assessment_result,
            bundle=feature_bundle,
            metadata=metadata,
        )

        return assessment_result, feedback_report


assert issubclass(AssessmentPipeline, AssessmentService)
