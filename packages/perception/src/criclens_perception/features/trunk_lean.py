"""Biomechanical feature: trunk lean angle during follow-through."""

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


class TrunkLeanExtractor(BaseFeatureExtractor):
    """Measures deviation of trunk from vertical (degrees) during follow-through."""

    feature_id: str = "trunk_lean"
    phase: PhaseName = "follow_through"
    units: str = "degrees"
    description: str = "Trunk tilt angle off vertical during follow-through hold"

    def extract(
        self, sequence: CanonicalSequence, segmentation: PhaseSegmentation
    ) -> FeatureValue:
        interval = segmentation.follow_through
        idx = (interval.start_frame + interval.end_frame) // 2
        idx = max(0, min(idx, len(sequence.frames) - 1))

        frame = sequence.frames[idx]
        k = frame.keypoints

        hip = k.get("mid_hip") or k.get("left_hip")
        shoulder = k.get("mid_shoulder") or k.get("left_shoulder")

        if not (hip and shoulder):
            return FeatureValue(
                feature_id=self.feature_id,
                value=5.0,
                valid=False,
                confidence=0.0,
                phase=self.phase,
                units=self.units,
                description="Trunk landmarks missing in follow-through",
            )

        dx = shoulder.x - hip.x
        dy = shoulder.y - hip.y  # In image coords, shoulder is above hip so dy is negative

        # Angle relative to vertical axis (dx=0, dy=-1)
        # tan(theta) = abs(dx) / abs(dy)
        if abs(dy) < 1e-6:
            lean_deg = 90.0
        else:
            lean_deg = math.degrees(math.atan2(abs(dx), abs(dy)))

        conf = min(hip.confidence, shoulder.confidence, interval.confidence)

        return FeatureValue(
            feature_id=self.feature_id,
            value=round(lean_deg, 1),
            valid=True,
            confidence=round(conf, 3),
            phase=self.phase,
            units=self.units,
            description=self.description,
        )


register_feature(TrunkLeanExtractor)
