"""Biomechanical canonicalisation: hip-centered, scale-invariant, and handedness-invariant."""

import logging
import math
from typing import Dict, List, Tuple
import numpy as np

from criclens_contracts.models import (
    CanonicalSequence,
    CaptureMetadata,
    Joint,
    PoseFrame,
    PoseSequence,
)

logger = logging.getLogger(__name__)

SWAP_PAIRS = [
    ("left_shoulder", "right_shoulder"),
    ("left_elbow", "right_elbow"),
    ("left_wrist", "right_wrist"),
    ("left_hip", "right_hip"),
    ("left_knee", "right_knee"),
    ("left_ankle", "right_ankle"),
    ("left_heel", "right_heel"),
    ("left_foot_index", "right_foot_index"),
]


class PoseCanonicaliser:
    """Canonicalises pose sequences into a scale, position, and handedness invariant representation."""

    def __init__(self, target_unit_scale: float = 1.0) -> None:
        self.target_unit_scale = target_unit_scale

    def _dist(self, j1: Joint, j2: Joint) -> float:
        dx = j1.x - j2.x
        dy = j1.y - j2.y
        dz = (j1.z or 0.0) - (j2.z or 0.0)
        return float(math.sqrt(dx * dx + dy * dy + dz * dz))

    def _compute_reference_lengths(self, sequence: PoseSequence) -> Tuple[float, float]:
        torso_lengths: List[float] = []
        leg_lengths: List[float] = []

        for frame in sequence.frames:
            k = frame.keypoints

            # Torso length
            if "mid_shoulder" in k and "mid_hip" in k:
                torso_lengths.append(self._dist(k["mid_shoulder"], k["mid_hip"]))
            elif "left_shoulder" in k and "left_hip" in k:
                torso_lengths.append(self._dist(k["left_shoulder"], k["left_hip"]))

            # Leg length (hip to knee + knee to ankle) using lead leg
            is_left = sequence.metadata.handedness == "left"
            lead_h = "right_hip" if is_left else "left_hip"
            lead_k = "right_knee" if is_left else "left_knee"
            lead_a = "right_ankle" if is_left else "left_ankle"

            if lead_h in k and lead_k in k and lead_a in k:
                l1 = self._dist(k[lead_h], k[lead_k])
                l2 = self._dist(k[lead_k], k[lead_a])
                leg_lengths.append(l1 + l2)
            elif "left_hip" in k and "left_knee" in k and "left_ankle" in k:
                l1 = self._dist(k["left_hip"], k["left_knee"])
                l2 = self._dist(k["left_knee"], k["left_ankle"])
                leg_lengths.append(l1 + l2)

        torso_ref = float(np.median(torso_lengths)) if torso_lengths else 100.0
        leg_ref = float(np.median(leg_lengths)) if leg_lengths else 150.0

        if torso_ref <= 0.0:
            torso_ref = 100.0
        if leg_ref <= 0.0:
            leg_ref = 150.0

        return torso_ref, leg_ref

    def canonicalise(self, sequence: PoseSequence) -> CanonicalSequence:
        """Transforms sequence into standard canonical frame."""
        torso_ref, leg_ref = self._compute_reference_lengths(sequence)
        total_body_scale = torso_ref + leg_ref
        norm_torso = torso_ref / total_body_scale
        norm_leg = leg_ref / total_body_scale

        is_left_handed = sequence.metadata.handedness == "left"
        canonical_frames: List[PoseFrame] = []

        for frame in sequence.frames:
            k = frame.keypoints
            # Origin: mid-hip
            if "mid_hip" in k:
                ox = k["mid_hip"].x
                oy = k["mid_hip"].y
                oz = k["mid_hip"].z or 0.0
            elif "left_hip" in k and "right_hip" in k:
                ox = (k["left_hip"].x + k["right_hip"].x) / 2.0
                oy = (k["left_hip"].y + k["right_hip"].y) / 2.0
                oz = ((k["left_hip"].z or 0.0) + (k["right_hip"].z or 0.0)) / 2.0
            else:
                ox, oy, oz = 0.0, 0.0, 0.0

            normalized_kpts: Dict[str, Joint] = {}
            for name, j in k.items():
                # Translation and scale normalization (unit body scale)
                nx = (j.x - ox) / total_body_scale
                ny = (j.y - oy) / total_body_scale
                nz = ((j.z or 0.0) - oz) / total_body_scale

                # Mirror left handers horizontally
                if is_left_handed:
                    nx = -nx

                normalized_kpts[name] = Joint(
                    name=name,
                    x=float(nx),
                    y=float(ny),
                    z=float(nz),
                    confidence=j.confidence,
                )

            # Swap bilateral joint names for left-handers so downstream code always sees standard lead/rear
            if is_left_handed:
                for left_name, right_name in SWAP_PAIRS:
                    left_val = normalized_kpts.get(left_name)
                    right_val = normalized_kpts.get(right_name)
                    if left_val is not None and right_val is not None:
                        normalized_kpts[left_name] = Joint(
                            name=left_name,
                            x=right_val.x,
                            y=right_val.y,
                            z=right_val.z,
                            confidence=right_val.confidence,
                        )
                        normalized_kpts[right_name] = Joint(
                            name=right_name,
                            x=left_val.x,
                            y=left_val.y,
                            z=left_val.z,
                            confidence=left_val.confidence,
                        )

            canonical_frames.append(
                PoseFrame(
                    frame_index=frame.frame_index,
                    timestamp_sec=frame.timestamp_sec,
                    keypoints=normalized_kpts,
                )
            )

        return CanonicalSequence(
            frames=canonical_frames,
            torso_length_ref=norm_torso,
            leg_length_ref=norm_leg,
            is_mirrored=is_left_handed,
            fps=sequence.fps,
        )
