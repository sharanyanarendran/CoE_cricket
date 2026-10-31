"""
CricLens AI Service Interfaces — Pair A & Pair B Shared Architecture
===================================================================
Abstract base classes defining clear Python interfaces for the AI pipeline:
- ShotRecognitionService (Pair A)
- PoseEstimationService (Pair A)
- PhaseSegmentationService (Pair A)
- BiomechanicsService (Pair A)
- AssessmentService (Pair A)
- FeedbackService (Pair B - Backend)

RULES:
- No Gemini or Google Cloud SDK imports in this file or any ai/ submodule.
- All implementations must honour the ABSTAIN status when confidence is insufficient.
- Concrete implementations (mock or production) are injected via interfaces.
"""

from __future__ import annotations

import abc
from pathlib import Path
from typing import Any


class IShotRecognitionService(abc.ABC):
    """
    Classifies a cricket batting shot from a video clip or extracted frames.
    Implementations must support coverage-aware abstain logic.
    """

    @abc.abstractmethod
    def recognize(self, video_path: Path | None, context: dict[str, Any]) -> dict[str, Any]:
        """
        Analyse a video clip and return a ShotResult-compatible dict.

        Args:
            video_path: Path to the video file on disk (or None in mock mode).
            context: Metadata dict including 'batsman_handedness', 'camera_view', 'fps'.

        Returns:
            Dict conforming to contracts/shot_result.schema.json.
            Must always include 'status' ('RECOGNIZED' or 'ABSTAIN'),
            'inference_mode', and 'coverage_status'.
        """

    @abc.abstractmethod
    def get_supported_shots(self) -> list[dict[str, Any]]:
        """Return the list of shot definitions from the loaded manifest."""


class IPoseEstimationService(abc.ABC):
    """
    Estimates human body keypoints using YOLO-Pose (COCO-17 schema).
    No cricket-specific keypoints are added or invented.
    """

    @abc.abstractmethod
    def estimate(self, video_path: Path | None, context: dict[str, Any]) -> dict[str, Any]:
        """
        Run YOLO-Pose on each frame of the video.

        Returns:
            Dict conforming to contracts/pose_result.schema.json.
            keypoint_schema must always be 'COCO_17'.
        """


class IPhaseSegmentationService(abc.ABC):
    """
    Segments a cricket batting video into the 5 canonical temporal phases.
    Shot execution phase uses kinematic proxies only — no ball/bat tracking.
    """

    @abc.abstractmethod
    def segment(self, pose_result: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        """
        Segment the pose sequence into batting phases.

        Args:
            pose_result: Output of IPoseEstimationService.estimate().
            context: Metadata including 'fps', 'batsman_handedness'.

        Returns:
            Dict conforming to contracts/phase_segmentation.schema.json.
            contact_detection_status is always 'PROXY_ESTIMATED_NO_BALL_BAT_TRACKING'.
        """


class IBiomechanicsService(abc.ABC):
    """
    Computes 2D biomechanical measurements from pose keypoints.
    All values are normalized ratios or image-plane angles.
    Raw pixel measurements are never returned.
    """

    @abc.abstractmethod
    def calculate(
        self,
        pose_result: dict[str, Any],
        phase_segmentation: dict[str, Any],
        context: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Calculate biomechanical metrics for relevant batting phases.

        Args:
            pose_result: Output of IPoseEstimationService.estimate().
            phase_segmentation: Output of IPhaseSegmentationService.segment().
            context: Metadata including 'batsman_handedness', 'camera_view'.

        Returns:
            Dict conforming to contracts/biomechanics.schema.json.
            dimensionality_notice must be present.
            measurement_basis must be 'NORMALIZED_LIMB_RATIOS'.
        """


class IAssessmentService(abc.ABC):
    """
    Evaluates biomechanical measurements against technique rules.
    Rules are loaded from configs/technique_rules.v1.json.
    All rules carry validation_status and source_reference.
    Technique score is optional and defaults to None.

    This service MUST NOT depend on Gemini or any LLM.
    It produces structured data consumed by the backend's GeminiFeedbackService.
    """

    @abc.abstractmethod
    def assess(
        self,
        shot_result: dict[str, Any],
        biomechanics_result: dict[str, Any],
        context: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Evaluate technique rules against measured biomechanics.

        Returns:
            Dict conforming to contracts/assessment.schema.json.
            technique_score defaults to null.
            All rule_evaluations carry validation_status.
        """


class IFeedbackService(abc.ABC):
    """
    Interface for generating coaching feedback from structured assessment data.
    Owned by Pair B (backend). Concrete implementation uses Gemini with
    deterministic rule-based fallback.
    """

    @abc.abstractmethod
    async def generate_feedback(
        self,
        assessment_result: dict[str, Any],
        context: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Generate coaching feedback conforming to contracts/feedback.schema.json.
        """


# Aliases to satisfy both I-prefixed and direct naming conventions
ShotRecognitionService = IShotRecognitionService
PoseEstimationService = IPoseEstimationService
PhaseSegmentationService = IPhaseSegmentationService
BiomechanicsService = IBiomechanicsService
AssessmentService = IAssessmentService
FeedbackService = IFeedbackService
