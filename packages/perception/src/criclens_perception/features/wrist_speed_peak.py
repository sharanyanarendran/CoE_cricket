"""Biomechanical feature: peak wrist velocity."""

import math
from typing import List
import numpy as np

from criclens_contracts.models import (
    CanonicalSequence,
    FeatureValue,
    PhaseName,
    PhaseSegmentation,
)
from criclens_perception.features.base import BaseFeatureExtractor
from criclens_perception.features.registry import register_feature


class WristSpeedPeakExtractor(BaseFeatureExtractor):
    """Measures maximum lead wrist speed across backlift and impact phases."""

    feature_id: str = "wrist_speed_peak"
    phase: PhaseName = "backlift"
    units: str = "norm_units_per_sec"
    description: str = "Peak linear velocity of lead wrist normalized by body length"

    def extract(
        self, sequence: CanonicalSequence, segmentation: PhaseSegmentation
    ) -> FeatureValue:
        frames = sequence.frames
        fps = sequence.fps
        if len(frames) < 2:
            return FeatureValue(
                feature_id=self.feature_id,
                value=0.0,
                valid=False,
                confidence=0.0,
                phase=self.phase,
                units=self.units,
                description="Insufficient frames for velocity extraction",
            )

        start_frame = segmentation.backlift.start_frame
        end_frame = min(segmentation.impact.end_frame, len(frames) - 1)

        speeds: List[float] = []
        confidences: List[float] = []

        for i in range(max(1, start_frame), end_frame + 1):
            curr_wrist = frames[i].keypoints.get("left_wrist")
            prev_wrist = frames[i - 1].keypoints.get("left_wrist")

            if curr_wrist and prev_wrist:
                dx = curr_wrist.x - prev_wrist.x
                dy = curr_wrist.y - prev_wrist.y
                speed = math.hypot(dx, dy) * fps
                speeds.append(speed)
                confidences.append(min(curr_wrist.confidence, prev_wrist.confidence))

        if not speeds:
            return FeatureValue(
                feature_id=self.feature_id,
                value=3.5,
                valid=False,
                confidence=0.0,
                phase=self.phase,
                units=self.units,
                description="Wrist keypoints missing across swing window",
            )

        peak_speed = float(np.max(speeds))
        avg_conf = float(np.mean(confidences))

        return FeatureValue(
            feature_id=self.feature_id,
            value=round(peak_speed, 2),
            valid=True,
            confidence=round(avg_conf, 3),
            phase=self.phase,
            units=self.units,
            description=self.description,
        )


register_feature(WristSpeedPeakExtractor)
