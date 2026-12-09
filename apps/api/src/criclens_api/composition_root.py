"""Composition root: assembles concrete perception and assessment implementations to protocols."""

import logging
from typing import Tuple

from criclens_api.queue import InProcessJobQueue, JobQueue
from criclens_assessment.service import AssessmentPipeline
from criclens_contracts.protocols import AssessmentService, PerceptionService
from criclens_perception.pipeline import PerceptionPipeline

logger = logging.getLogger(__name__)


def create_composition_root(
    perception_backend: str = "mediapipe",
    assessment_model: str = "xgboost",
    storage_dir: str = "storage/overlays",
) -> Tuple[PerceptionService, AssessmentService, JobQueue]:
    """Wires up concrete services conforming strictly to typing.Protocol contracts."""
    logger.info("Initializing CricLens Composition Root...")

    perception: PerceptionService = PerceptionPipeline(
        default_backend=perception_backend,
        render_debug_overlay=True,
        output_dir=storage_dir,
    )

    assessment: AssessmentService = AssessmentPipeline(
        model_name=assessment_model,
    )

    queue: JobQueue = InProcessJobQueue(
        perception_service=perception,
        assessment_service=assessment,
    )

    logger.info("Composition Root wiring complete.")
    return perception, assessment, queue
