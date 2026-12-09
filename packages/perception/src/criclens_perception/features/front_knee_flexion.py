"""Biomechanical feature: front knee flexion angle at impact."""

import math
from typing import Optional
import numpy as np

from criclens_contracts.models import (
    CanonicalSequence,
    FeatureValue,
    PhaseName,
    PhaseSegmentation,
)
from criclens_perception.features.base import BaseFeatureExtractor
from criclens_perception.features.registry import register_feature


class FrontKneeFlexionExtractor(BaseFeatureExtractor):
    """Measures lead knee interior angle (degrees) during impact phase."""

    feature_id: str = "front_knee_flexion"
    phase: PhaseName = "impact"
    units: str = "degrees"
    description: str = "Interior angle of lead knee at impact (hip-knee-ankle)"

    def extract(
        self, sequence: CanonicalSequence, segmentation: PhaseSegmentation
    ) -> FeatureValue:
        interval = segmentation.impact
        # Sample middle of impact phase
        impact_idx = (interval.start_frame + interval.end_frame) // 2
        impact_idx = max(0, min(impact_idx, len(sequence.frames) - 1))

        frame = sequence.frames[impact_idx]
        k = frame.keypoints

        hip = k.get("left_hip")
        knee = k.get("left_knee")
        ankle = k.get("left_ankle")

        if not (hip and knee and ankle):
            return FeatureValue(
                feature_id=self.feature_id,
                value=120.0,
                valid=False,
                confidence=0.0,
                phase=self.phase,
                units=self.units,
                description="Lead leg joints missing in impact frame",
            )

        # Vectors: knee to hip and knee to ankle
        v1 = np.array([hip.x - knee.x, hip.y - knee.y], dtype=np.float64)
        v2 = np.array([ankle.x - knee.x, ankle.y - knee.y], dtype=np.float64)

        norm1 = np.linalg.norm(v1)
        norm2 = np.linalg.norm(v2)

        if norm1 < 1e-6 or norm2 < 1e-6:
            return FeatureValue(
                feature_id=self.feature_id,
                value=120.0,
                valid=False,
                confidence=0.0,
                phase=self.phase,
                units=self.units,
                description="Degenerate zero-length vector in lead leg",
            )

        cosine = float(np.dot(v1, v2) / (norm1 * norm2))
        cosine = max(-1.0, min(1.0, cosine))
        angle_deg = float(math.degrees(math.acos(cosine)))

        min_conf = min(hip.confidence, knee.confidence, ankle.confidence, interval.confidence)

        return FeatureValue(
            feature_id=self.feature_id,
            value=round(angle_deg, 2),
            valid=True,
            confidence=round(min_conf, 3),
            phase=self.phase,
            units=self.units,
            description=self.description,
        )


register_feature(FrontKneeFlexionExtractor)
