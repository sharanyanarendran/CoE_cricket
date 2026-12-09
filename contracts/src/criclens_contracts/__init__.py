"""criclens_contracts - Core domain contracts and schemas for CricLens."""

from criclens_contracts.constants import APP_NAME, DEFAULT_SHOT_ID, DEFAULT_SHOT_NAME
from criclens_contracts.models import (
    AgeBand,
    AssessmentError,
    AssessmentResult,
    CameraView,
    CanonicalSequence,
    CaptureMetadata,
    FeatureBundle,
    FeatureValue,
    FeedbackItem,
    FeedbackReport,
    Handedness,
    Joint,
    PhaseInterval,
    PhaseName,
    PhaseSegmentation,
    PoseFrame,
    PoseSequence,
    Severity,
)
from criclens_contracts.protocols import AssessmentService, PerceptionService
from criclens_contracts.version import CONTRACT_VERSION

__all__ = [
    "APP_NAME",
    "DEFAULT_SHOT_ID",
    "DEFAULT_SHOT_NAME",
    "CONTRACT_VERSION",
    "AgeBand",
    "Handedness",
    "CameraView",
    "PhaseName",
    "Severity",
    "CaptureMetadata",
    "Joint",
    "PoseFrame",
    "PoseSequence",
    "CanonicalSequence",
    "PhaseInterval",
    "PhaseSegmentation",
    "FeatureValue",
    "FeatureBundle",
    "AssessmentError",
    "AssessmentResult",
    "FeedbackItem",
    "FeedbackReport",
    "PerceptionService",
    "AssessmentService",
]
