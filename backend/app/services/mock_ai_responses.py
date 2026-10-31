"""
Mock AI responses and fixtures for backend service orchestration.
Conforms strictly to contracts/*.schema.json.
"""

from __future__ import annotations

from typing import Any
from ai.shot_recognition.mock import MockShotRecognitionService
from ai.mocks.pose_mock import MockPoseEstimationService
from ai.phase_segmentation.mock import MockPhaseSegmentationService
from ai.biomechanics.calculator import BiomechanicsCalculator
from ai.assessment.evaluator import AssessmentEvaluator


def get_mock_shot_result(
    force_recognized: bool = False,
    shot_id: str = "cover_drive",
    confidence: float = 0.92,
) -> dict[str, Any]:
    """
    Returns a mock shot result.
    If force_recognized is True, returns a RECOGNIZED shot result with test coverage.
    Otherwise delegates to MockShotRecognitionService (which adheres to manifest coverage).
    """
    if force_recognized:
        return {
            "status": "RECOGNIZED",
            "shot_id": shot_id,
            "display_name": shot_id.replace("_", " ").title(),
            "confidence": confidence,
            "top_predictions": [
                {"shot_id": shot_id, "confidence": confidence},
                {"shot_id": "straight_drive", "confidence": 0.05},
                {"shot_id": "forward_defensive", "confidence": 0.03},
            ],
            "coverage_status": "WELL_REPRESENTED",
            "inference_mode": "MOCK",
        }

    # Manifest default (currently zero-shot / awaiting dataset)
    svc = MockShotRecognitionService(forced_shot_id=shot_id)
    return svc.recognize(None, {})


def get_mock_pose_result(num_frames: int = 90, fps: float = 60.0) -> dict[str, Any]:
    svc = MockPoseEstimationService(num_frames=num_frames, fps=fps)
    return svc.estimate(None, {"fps": fps})


def get_mock_phase_segmentation(pose_result: dict[str, Any], fps: float = 60.0) -> dict[str, Any]:
    svc = MockPhaseSegmentationService()
    return svc.segment(pose_result, {"fps": fps})


def get_mock_biomechanics(
    pose_result: dict[str, Any],
    phase_result: dict[str, Any],
    handedness: str = "RIGHT",
    camera_view: str = "SIDE_ON_OFF_SIDE",
) -> dict[str, Any]:
    calc = BiomechanicsCalculator()
    return calc.calculate(
        pose_result,
        phase_result,
        {"batsman_handedness": handedness, "camera_view": camera_view},
    )


def get_mock_assessment(
    shot_result: dict[str, Any],
    biomechanics_result: dict[str, Any],
    handedness: str = "RIGHT",
) -> dict[str, Any]:
    evaluator = AssessmentEvaluator()
    return evaluator.assess(
        shot_result,
        biomechanics_result,
        {"batsman_handedness": handedness},
    )

