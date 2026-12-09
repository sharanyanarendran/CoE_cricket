"""Biomechanical feature: normalized horizontal offset between head and front knee at impact."""

from criclens_contracts.models import (
    CanonicalSequence,
    FeatureValue,
    PhaseName,
    PhaseSegmentation,
)
from criclens_perception.features.base import BaseFeatureExtractor
from criclens_perception.features.registry import register_feature


class HeadOverFrontKneeOffsetExtractor(BaseFeatureExtractor):
    """Measures horizontal offset (knee_x - head_x) normalized by torso length at impact."""

    feature_id: str = "head_over_front_knee_offset_norm"
    phase: PhaseName = "impact"
    units: str = "normalized_torso_units"
    description: str = "Horizontal offset of head relative to front knee normalized by torso length"

    def extract(
        self, sequence: CanonicalSequence, segmentation: PhaseSegmentation
    ) -> FeatureValue:
        interval = segmentation.impact
        idx = (interval.start_frame + interval.end_frame) // 2
        idx = max(0, min(idx, len(sequence.frames) - 1))

        frame = sequence.frames[idx]
        k = frame.keypoints

        head = k.get("nose")
        knee = k.get("left_knee")  # lead knee in canonical frame

        if not (head and knee):
            return FeatureValue(
                feature_id=self.feature_id,
                value=0.0,
                valid=False,
                confidence=0.0,
                phase=self.phase,
                units=self.units,
                description="Head or lead knee missing at impact",
            )

        # In canonical frame, drive moves toward +X.
        # Positive value indicates head is lagging behind the lead knee (fault).
        raw_offset = knee.x - head.x
        torso_ref = sequence.torso_length_ref if sequence.torso_length_ref > 0.0 else 0.4
        normalized_offset = raw_offset / torso_ref

        conf = min(head.confidence, knee.confidence, interval.confidence)

        return FeatureValue(
            feature_id=self.feature_id,
            value=round(float(normalized_offset), 3),
            valid=True,
            confidence=round(float(conf), 3),
            phase=self.phase,
            units=self.units,
            description=self.description,
        )


register_feature(HeadOverFrontKneeOffsetExtractor)
