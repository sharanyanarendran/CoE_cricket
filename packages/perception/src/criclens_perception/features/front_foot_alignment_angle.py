"""Biomechanical feature: front foot alignment angle at impact."""

import math
import numpy as np

from criclens_contracts.models import (
    CanonicalSequence,
    FeatureValue,
    PhaseName,
    PhaseSegmentation,
)
from criclens_perception.features.base import BaseFeatureExtractor
from criclens_perception.features.registry import register_feature


class FrontFootAlignmentAngleExtractor(BaseFeatureExtractor):
    """Measures front foot angle (degrees) relative to the bowling crease line at impact."""

    feature_id: str = "front_foot_alignment_angle"
    phase: PhaseName = "impact"
    units: str = "degrees"
    description: str = "Lead foot angle relative to bowling crease line"

    def extract(
        self, sequence: CanonicalSequence, segmentation: PhaseSegmentation
    ) -> FeatureValue:
        interval = segmentation.impact
        idx = (interval.start_frame + interval.end_frame) // 2
        idx = max(0, min(idx, len(sequence.frames) - 1))

        frame = sequence.frames[idx]
        k = frame.keypoints

        ankle = k.get("left_ankle")
        toe = k.get("left_foot_index")

        if not (ankle and toe):
            return FeatureValue(
                feature_id=self.feature_id,
                value=55.0,
                valid=False,
                confidence=0.0,
                phase=self.phase,
                units=self.units,
                description="Lead foot joints missing at impact",
            )

        dx = toe.x - ankle.x
        dy = toe.y - ankle.y
        dist = math.hypot(dx, dy)

        if dist < 1e-6:
            return FeatureValue(
                feature_id=self.feature_id,
                value=55.0,
                valid=False,
                confidence=0.0,
                phase=self.phase,
                units=self.units,
                description="Lead foot keypoints coincident",
            )

        angle_deg = abs(math.degrees(math.atan2(abs(dy), max(abs(dx), 1e-6))))
        conf = min(ankle.confidence, toe.confidence, interval.confidence)

        return FeatureValue(
            feature_id=self.feature_id,
            value=round(angle_deg, 1),
            valid=True,
            confidence=round(conf, 3),
            phase=self.phase,
            units=self.units,
            description=self.description,
        )


register_feature(FrontFootAlignmentAngleExtractor)
