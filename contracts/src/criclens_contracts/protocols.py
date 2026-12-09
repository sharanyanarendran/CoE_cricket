"""Typing Protocols defining inter-service interfaces for CricLens."""

from typing import Optional, Protocol, Tuple, runtime_checkable

from criclens_contracts.models import (
    AssessmentResult,
    CanonicalSequence,
    CaptureMetadata,
    FeatureBundle,
    FeedbackReport,
    PhaseSegmentation,
)


@runtime_checkable
class PerceptionService(Protocol):
    """Protocol implemented by Team A's perception pipeline."""

    def process_video(
        self, video_path: str, metadata: CaptureMetadata
    ) -> Tuple[CanonicalSequence, PhaseSegmentation, FeatureBundle, Optional[str]]:
        """Processes video into canonical sequence, segmented phases, extracted features, and optional overlay path.

        Args:
            video_path: Local filesystem path to the uploaded smartphone video.
            metadata: Capture conditions and athlete metadata.

        Returns:
            Tuple of (CanonicalSequence, PhaseSegmentation, FeatureBundle, Optional[overlay_path])
        """
        ...


@runtime_checkable
class AssessmentService(Protocol):
    """Protocol implemented by Team B's assessment and feedback engine."""

    def assess(
        self, feature_bundle: FeatureBundle, metadata: CaptureMetadata
    ) -> Tuple[AssessmentResult, FeedbackReport]:
        """Assesses extracted biomechanical features against rubric and produces explainable feedback.

        Args:
            feature_bundle: Biomechanical features extracted per stroke phase.
            metadata: Athlete capture metadata.

        Returns:
            Tuple of (AssessmentResult, FeedbackReport)
        """
        ...
