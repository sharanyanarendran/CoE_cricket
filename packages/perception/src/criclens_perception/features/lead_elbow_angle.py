"""Biomechanical feature: lead elbow elevation / interior angle at impact."""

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


class LeadElbowAngleExtractor(BaseFeatureExtractor):
    """Measures lead arm elbow angle (degrees) during impact phase."""

    feature_id: str = "lead_elbow_angle"
    phase: PhaseName = "impact"
    units: str = "degrees"
    description: str = "Interior angle of lead elbow (shoulder-elbow-wrist)"

    def extract(
        self, sequence: CanonicalSequence, segmentation: PhaseSegmentation
    ) -> FeatureValue:
        interval = segmentation.impact
        idx = (interval.start_frame + interval.end_frame) // 2
        idx = max(0, min(idx, len(sequence.frames) - 1))

        frame = sequence.frames[idx]
        k = frame.keypoints

        shoulder = k.get("left_shoulder")
        elbow = k.get("left_elbow")
        wrist = k.get("left_wrist")

        if not (shoulder and elbow and wrist):
            return FeatureValue(
                feature_id=self.feature_id,
                value=85.0,
                valid=False,
                confidence=0.0,
                phase=self.phase,
                units=self.units,
                description="Lead arm joints missing in impact frame",
            )

        v1 = np.array([shoulder.x - elbow.x, shoulder.y - elbow.y], dtype=np.float64)
        v2 = np.array([wrist.x - elbow.x, wrist.y - elbow.y], dtype=np.float64)

        norm1 = np.linalg.norm(v1)
        norm2 = np.linalg.norm(v2)

        if norm1 < 1e-6 or norm2 < 1e-6:
            return FeatureValue(
                feature_id=self.feature_id,
                value=85.0,
                valid=False,
                confidence=0.0,
                phase=self.phase,
                units=self.units,
                description="Degenerate lead arm vector length",
            )

        cosine = float(np.dot(v1, v2) / (norm1 * norm2))
        cosine = max(-1.0, min(1.0, cosine))
        angle_deg = float(math.degrees(math.acos(cosine)))

        min_conf = min(shoulder.confidence, elbow.confidence, wrist.confidence, interval.confidence)

        return FeatureValue(
            feature_id=self.feature_id,
            value=round(angle_deg, 2),
            valid=True,
            confidence=round(min_conf, 3),
            phase=self.phase,
            units=self.units,
            description=self.description,
        )


register_feature(LeadElbowAngleExtractor)
