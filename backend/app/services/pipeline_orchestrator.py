"""
Analysis Pipeline Orchestrator.
Coordinates the AI pipeline stages for asynchronous analysis jobs.
Handles state transitions and results packaging.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any

from backend.app.core.config import Settings
from backend.app.services.job_manager import InMemoryJobManager
from backend.app.services.gemini_feedback_service import GeminiFeedbackService
from backend.app.services.mock_ai_responses import (
    get_mock_shot_result,
    get_mock_pose_result,
    get_mock_phase_segmentation,
    get_mock_biomechanics,
    get_mock_assessment,
)

logger = logging.getLogger(__name__)


class AnalysisPipelineOrchestrator:
    def __init__(
        self,
        job_manager: InMemoryJobManager,
        gemini_service: GeminiFeedbackService,
        settings: Settings,
    ):
        self._jobs = job_manager
        self._gemini = gemini_service
        self._settings = settings

    async def run(
        self,
        job_id: str,
        video_path: Path | None,
        context: dict[str, Any],
    ) -> None:
        """Run the full analysis pipeline asynchronously."""
        try:
            await self._execute_pipeline(job_id, video_path, context)
        except Exception as exc:
            logger.error(f"Pipeline failed for job {job_id}: {exc!r}", exc_info=True)
            await self._jobs.update_job(
                job_id,
                status="FAILED",
                progress_pct=0.0,
                stage="FAILED",
                error_message=str(exc),
            )

    async def _execute_pipeline(
        self,
        job_id: str,
        video_path: Path | None,
        context: dict[str, Any],
    ) -> None:
        mode = self._settings.inference_mode
        handedness = context.get("batsman_handedness", "RIGHT")
        camera_view = context.get("camera_view", "SIDE_ON_OFF_SIDE")
        fps = float(context.get("fps", 60.0))
        force_mock_recognition = context.get("force_recognized", True)

        # 1. Video Validation Stage
        await self._jobs.update_job(job_id, "VALIDATING_VIDEO", 5.0, "VALIDATING_VIDEO")
        await asyncio.sleep(0.05)

        # 2. Extracting Frames Stage
        await self._jobs.update_job(job_id, "EXTRACTING_FRAMES", 15.0, "EXTRACTING_FRAMES")
        await asyncio.sleep(0.05)

        # 3. Shot Recognition Stage
        await self._jobs.update_job(job_id, "RECOGNIZING_SHOT", 30.0, "RECOGNIZING_SHOT")
        shot_result = get_mock_shot_result(
            force_recognized=force_mock_recognition,
            shot_id=context.get("expected_shot_id", "cover_drive"),
        )
        await asyncio.sleep(0.05)

        # 4. Pose Estimation Stage (COCO-17 standard)
        await self._jobs.update_job(job_id, "ESTIMATING_POSE", 50.0, "ESTIMATING_POSE")
        pose_result = get_mock_pose_result(num_frames=90, fps=fps)
        await asyncio.sleep(0.05)

        # 5. Phase Segmentation Stage (5 batting phases)
        await self._jobs.update_job(job_id, "SEGMENTING_PHASES", 65.0, "SEGMENTING_PHASES")
        phase_result = get_mock_phase_segmentation(pose_result, fps=fps)
        await asyncio.sleep(0.05)

        # 6. Biomechanics Calculation Stage (2D angles & normalized ratios)
        await self._jobs.update_job(job_id, "CALCULATING_BIOMECHANICS", 75.0, "CALCULATING_BIOMECHANICS")
        bio_result = get_mock_biomechanics(
            pose_result, phase_result, handedness=handedness, camera_view=camera_view
        )
        await asyncio.sleep(0.05)

        # 7. Technique Assessment Stage (rules engine with unvalidated thresholds)
        await self._jobs.update_job(job_id, "ASSESSING_TECHNIQUE", 88.0, "ASSESSING_TECHNIQUE")
        assessment_result = get_mock_assessment(shot_result, bio_result, handedness=handedness)
        await asyncio.sleep(0.05)

        # 8. Feedback Generation Stage (Gemini with deterministic fallback)
        await self._jobs.update_job(job_id, "GENERATING_FEEDBACK", 95.0, "GENERATING_FEEDBACK")
        feedback_result = await self._gemini.generate_feedback(assessment_result, context)

        final_result = {
            "shot_result": shot_result,
            "pose_result": pose_result,
            "phase_segmentation": phase_result,
            "biomechanics": bio_result,
            "assessment": assessment_result,
            "feedback": feedback_result,
            "inference_mode": mode,
        }

        # Terminal status: if shot recognition returned ABSTAIN, the job is ABSTAINED; otherwise COMPLETED
        if shot_result.get("status") == "ABSTAIN":
            await self._jobs.update_job(
                job_id, "ABSTAINED", 100.0, "ABSTAINED", result=final_result
            )
        else:
            await self._jobs.update_job(
                job_id, "COMPLETED", 100.0, "COMPLETED", result=final_result
            )

