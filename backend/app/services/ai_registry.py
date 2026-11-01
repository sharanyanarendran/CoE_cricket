"""
AI service registry: lazily constructs the real (production) AI services once per process.
Heavy imports (torch, ultralytics) happen only when PRODUCTION_* mode is used, so MOCK mode and unit tests stay light.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import Any

from backend.app.core.config import Settings

logger = logging.getLogger(__name__)


@dataclass
class AIServices:
    shot: Any
    pose: Any
    phases: Any
    biomech: Any
    assessment: Any
    shot_model_version: str
    pose_weights: str


_lock = threading.Lock()
_cached: AIServices | None = None


def get_ai_services(settings: Settings) -> AIServices:
    global _cached
    with _lock:
        if _cached is not None:
            return _cached
        from ai.assessment.evaluator import AssessmentEvaluator
        from ai.biomechanics.full_calculator import FullBiomechanicsCalculator
        from ai.phase_segmentation.kinematic import KinematicPhaseSegmentationService
        from ai.pose_estimation.yolo_pose import YoloPoseEstimationService
        from ai.shot_recognition.inference import TorchShotRecognitionService

        device = None if settings.inference_mode == "PRODUCTION_GPU" else settings.ai_device
        logger.info("Loading production AI services (device=%s)...", device or "auto")
        shot = TorchShotRecognitionService(device=device, abstain_threshold=settings.shot_abstain_threshold)
        pose = YoloPoseEstimationService(weights=settings.yolo_weights, device=device,
                                         max_frames=settings.pose_max_frames, imgsz=settings.pose_imgsz)
        _cached = AIServices(
            shot=shot, pose=pose, phases=KinematicPhaseSegmentationService(),
            biomech=FullBiomechanicsCalculator(), assessment=AssessmentEvaluator(),
            shot_model_version=shot.model_version, pose_weights=settings.yolo_weights,
        )
        return _cached
