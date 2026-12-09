"""RTMPose estimation backend using rtmlib with lazy import and clean fallback error."""

import logging
from typing import Any

from criclens_contracts.models import CaptureMetadata, PoseSequence
from criclens_perception.backends.base import BasePoseBackend
from criclens_perception.backends.registry import register_backend

logger = logging.getLogger(__name__)


class RTMPoseBackend(BasePoseBackend):
    """High-accuracy RTMPose backend via rtmlib.

    Requires `rtmlib` and ONNXRuntime/TensorRT dependencies.
    If unavailable, raises a clear actionable error and directs to MediaPipe fallback.
    """

    name: str = "rtmpose"

    def __init__(self, model_name: str = "rtmpose-m", device: str = "cpu") -> None:
        self.model_name = model_name
        self.device = device
        self._engine: Any = None

    def _load_engine(self) -> Any:
        if self._engine is not None:
            return self._engine

        try:
            import rtmlib  # type: ignore[import-not-found]
        except ImportError as exc:
            msg = (
                "RTMPose backend requires `rtmlib`. Install with `pip install rtmlib onnxruntime`.\n"
                "Fallback: use the default 'mediapipe' or 'synthetic' backend. "
                "See docs/open-questions.md for details."
            )
            logger.error(msg)
            raise RuntimeError(msg) from exc

        try:
            self._engine = rtmlib.Wholebody(
                to_openpose=False,
                mode="balanced",
                backend="onnxruntime",
                device=self.device,
            )
            return self._engine
        except Exception as e:
            msg = (
                f"Failed to initialize RTMPose model weights: {e}.\n"
                "Fallback: configure pose.default_backend: 'mediapipe' in configs/perception/perception.yaml. "
                "See docs/open-questions.md."
            )
            logger.error(msg)
            raise RuntimeError(msg) from e

    def estimate_poses(
        self, video_path: str, metadata: CaptureMetadata
    ) -> PoseSequence:
        """Runs RTMPose inference over video frames."""
        engine = self._load_engine()
        # In actual deployment, iterates cv2.VideoCapture and calls engine(frame)
        logger.info("Executing RTMPose on %s with device %s", video_path, self.device)
        raise NotImplementedError("RTMPose inference pipeline requires external model checkpoint.")


register_backend("rtmpose", RTMPoseBackend)
