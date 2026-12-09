"""Biomechanical feature: stride length divided by leg length."""

from criclens_contracts.models import (
    CanonicalSequence,
    FeatureValue,
    PhaseName,
    PhaseSegmentation,
)
from criclens_perception.features.base import BaseFeatureExtractor
from criclens_perception.features.registry import register_feature


class StrideLengthOverLegLengthExtractor(BaseFeatureExtractor):
    """Measures horizontal distance between lead and rear ankle normalized by leg length."""

    feature_id: str = "stride_length_over_leg_length"
    phase: PhaseName = "stride"
    units: str = "ratio"
    description: str = "Ratio of forward stride length to anatomical leg length"

    def extract(
        self, sequence: CanonicalSequence, segmentation: PhaseSegmentation
    ) -> FeatureValue:
        interval = segmentation.stride
        idx = interval.end_frame
        idx = max(0, min(idx, len(sequence.frames) - 1))

        frame = sequence.frames[idx]
        k = frame.keypoints

        lead_ankle = k.get("left_ankle")
        rear_ankle = k.get("right_ankle")

        if not (lead_ankle and rear_ankle):
            return FeatureValue(
                feature_id=self.feature_id,
                value=0.85,
                valid=False,
                confidence=0.0,
                phase=self.phase,
                units=self.units,
                description="Ankle landmarks missing at stride plant",
            )

        stride_dist = abs(lead_ankle.x - rear_ankle.x)
        leg_ref = sequence.leg_length_ref if sequence.leg_length_ref > 0.0 else 0.55
        ratio = stride_dist / leg_ref

        conf = min(lead_ankle.confidence, rear_ankle.confidence, interval.confidence)

        return FeatureValue(
            feature_id=self.feature_id,
            value=round(float(ratio), 2),
            valid=True,
            confidence=round(float(conf), 3),
            phase=self.phase,
            units=self.units,
            description=self.description,
        )


register_feature(StrideLengthOverLegLengthExtractor)
