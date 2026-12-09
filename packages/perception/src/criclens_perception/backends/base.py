"""Base interface for pose estimation backends."""

from abc import ABC, abstractmethod
from typing import Optional

from criclens_contracts.models import CaptureMetadata, PoseSequence


class BasePoseBackend(ABC):
    """Abstract base class for pose estimation backends."""

    name: str

    @abstractmethod
    def estimate_poses(
        self, video_path: str, metadata: CaptureMetadata
    ) -> PoseSequence:
        """Extract pose keypoints from a video file.

        Args:
            video_path: Path to input MP4 video.
            metadata: Capture conditions.

        Returns:
            PoseSequence with frames and detected keypoints.
        """
        pass
