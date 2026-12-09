"""Probability calibration and decision abstention logic."""

import logging
from typing import Dict, List, Optional, Tuple

from criclens_contracts.models import AssessmentError, FeatureBundle

logger = logging.getLogger(__name__)


class ConfidenceCalibrator:
    """Calibrates model outputs and enforces abstention on uncertain or low-confidence samples."""

    def __init__(
        self,
        abstain_lower: float = 0.40,
        abstain_upper: float = 0.60,
        min_feature_confidence: float = 0.55,
    ) -> None:
        self.abstain_lower = abstain_lower
        self.abstain_upper = abstain_upper
        self.min_feature_confidence = min_feature_confidence

    def calibrate_and_decide(
        self,
        raw_error: AssessmentError,
        bundle: FeatureBundle,
        model_prob: Optional[float] = None,
    ) -> AssessmentError:
        """Applies calibration and abstention gate to an assessment error."""
        prob = model_prob if model_prob is not None else raw_error.probability

        # 1. Feature Confidence Check
        supporting_confs: List[float] = []
        for fid in raw_error.supporting_feature_ids:
            f = bundle.features.get(fid)
            if f and f.valid:
                supporting_confs.append(f.confidence)

        mean_feat_conf = (
            sum(supporting_confs) / len(supporting_confs) if supporting_confs else raw_error.confidence
        )

        if mean_feat_conf < self.min_feature_confidence:
            return AssessmentError(
                error_id=raw_error.error_id,
                name=raw_error.name,
                phase=raw_error.phase,
                probability=prob,
                detected=False,
                abstained=True,
                abstain_reason=(
                    f"Abstained: keypoint tracking confidence ({mean_feat_conf:.2f}) "
                    f"below minimum reliability threshold ({self.min_feature_confidence:.2f})"
                ),
                confidence=round(mean_feat_conf, 3),
                supporting_feature_ids=raw_error.supporting_feature_ids,
                measured_values=raw_error.measured_values,
                threshold_description=raw_error.threshold_description,
            )

        # 2. Probability Ambiguity Zone Check (Abstain zone)
        if self.abstain_lower <= prob <= self.abstain_upper:
            return AssessmentError(
                error_id=raw_error.error_id,
                name=raw_error.name,
                phase=raw_error.phase,
                probability=prob,
                detected=False,
                abstained=True,
                abstain_reason=(
                    f"Abstained: model prediction probability ({prob:.2f}) is in the "
                    f"ambiguous confidence band [{self.abstain_lower:.2f}, {self.abstain_upper:.2f}]"
                ),
                confidence=round(mean_feat_conf, 3),
                supporting_feature_ids=raw_error.supporting_feature_ids,
                measured_values=raw_error.measured_values,
                threshold_description=raw_error.threshold_description,
            )

        # 3. Confident Decision
        detected = prob > self.abstain_upper
        decision_conf = max(prob, 1.0 - prob) * mean_feat_conf

        return AssessmentError(
            error_id=raw_error.error_id,
            name=raw_error.name,
            phase=raw_error.phase,
            probability=round(prob, 3),
            detected=detected,
            abstained=False,
            abstain_reason=None,
            confidence=round(decision_conf, 3),
            supporting_feature_ids=raw_error.supporting_feature_ids,
            measured_values=raw_error.measured_values,
            threshold_description=raw_error.threshold_description,
        )
