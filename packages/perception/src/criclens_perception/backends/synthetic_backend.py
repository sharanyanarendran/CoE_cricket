"""Deterministic synthetic pose backend for testing and development."""

import logging
from typing import Optional

from criclens_contracts.models import CaptureMetadata, PoseSequence
from criclens_perception.backends.base import BasePoseBackend
from criclens_perception.backends.registry import register_backend
from fixtures.synthetic_generator import SyntheticSwingGenerator

logger = logging.getLogger(__name__)


class SyntheticPoseBackend(BasePoseBackend):
    """Generates synthetic deterministic cover drive poses matching requested metadata."""

    name: str = "synthetic"

    def __init__(self, seed: int = 42, noise_std: float = 0.0) -> None:
        self.seed = seed
        self.noise_std = noise_std

    def estimate_poses(
        self, video_path: str, metadata: CaptureMetadata
    ) -> PoseSequence:
        """Generates synthetic pose sequence."""
        height = metadata.height_cm if metadata.height_cm is not None else 175.0
        generator = SyntheticSwingGenerator(
            height_cm=height,
            distance_m=5.0,
            handedness=metadata.handedness,
            fps=metadata.fps,
            total_frames=60,
            seed=self.seed,
        )
        logger.info(
            "Synthesizing deterministic swing for height=%.1fcm, handedness=%s",
            height,
            metadata.handedness,
        )
        return generator.generate_sequence(noise_std=self.noise_std)


register_backend("synthetic", SyntheticPoseBackend)
