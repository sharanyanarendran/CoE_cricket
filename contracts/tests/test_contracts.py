"""Unit tests for criclens_contracts models and protocols."""

import pytest
from pydantic import ValidationError

from criclens_contracts import (
    APP_NAME,
    AssessmentError,
    AssessmentResult,
    AssessmentService,
    CanonicalSequence,
    CaptureMetadata,
    FeatureBundle,
    FeatureValue,
    FeedbackItem,
    FeedbackReport,
    Joint,
    PerceptionService,
    PhaseInterval,
    PhaseSegmentation,
    PoseFrame,
    PoseSequence,
)


def test_app_name_constant() -> None:
    assert APP_NAME == "CricLens"


def test_capture_metadata_validation() -> None:
    meta = CaptureMetadata(
        height_cm=178.5,
        age_band="senior",
        handedness="right",
        camera_view="off_side_side_on",
        fps=60.0,
    )
    assert meta.height_cm == 178.5
    assert meta.handedness == "right"

    # Out of bounds height
    with pytest.raises(ValidationError):
        CaptureMetadata(height_cm=50.0)

    # Forbid extra
    with pytest.raises(ValidationError):
        CaptureMetadata(extra_field="invalid")  # type: ignore[call-arg]


def test_pose_and_canonical_models() -> None:
    joint = Joint(name="left_knee", x=0.5, y=0.8, confidence=0.95)
    frame = PoseFrame(frame_index=0, timestamp_sec=0.0, keypoints={"left_knee": joint})
    meta = CaptureMetadata()
    pose_seq = PoseSequence(frames=[frame], fps=30.0, metadata=meta)
    assert len(pose_seq.frames) == 1

    canonical = CanonicalSequence(
        frames=[frame],
        torso_length_ref=0.45,
        leg_length_ref=0.55,
        is_mirrored=False,
        fps=30.0,
    )
    assert canonical.torso_length_ref == 0.45
    assert canonical.is_mirrored is False


def test_phase_segmentation_and_feature_bundle() -> None:
    stance = PhaseInterval(phase="stance", start_frame=0, end_frame=10, confidence=0.9)
    backlift = PhaseInterval(phase="backlift", start_frame=11, end_frame=20, confidence=0.88)
    stride = PhaseInterval(phase="stride", start_frame=21, end_frame=30, confidence=0.92)
    impact = PhaseInterval(phase="impact", start_frame=31, end_frame=35, confidence=0.95)
    follow_through = PhaseInterval(
        phase="follow_through", start_frame=36, end_frame=50, confidence=0.85
    )

    seg = PhaseSegmentation(
        stance=stance,
        backlift=backlift,
        stride=stride,
        impact=impact,
        follow_through=follow_through,
        overall_confidence=0.90,
    )

    feat = FeatureValue(
        feature_id="front_knee_flexion",
        value=122.5,
        valid=True,
        confidence=0.91,
        phase="impact",
        units="degrees",
    )

    bundle = FeatureBundle(
        features={"front_knee_flexion": feat},
        metadata=CaptureMetadata(),
        phase_segmentation=seg,
    )
    assert bundle.features["front_knee_flexion"].value == 122.5


def test_assessment_and_feedback_models() -> None:
    err = AssessmentError(
        error_id="insufficient_front_knee_flexion",
        name="Insufficient Front Knee Flexion",
        phase="impact",
        probability=0.2,
        detected=False,
        abstained=False,
        confidence=0.85,
        supporting_feature_ids=["front_knee_flexion"],
        measured_values={"front_knee_flexion": 122.5},
    )

    result = AssessmentResult(
        errors=[err],
        overall_score=88.0,
        abstained=False,
        summary="Solid biomechanical execution with good front knee bend.",
    )
    assert result.overall_score == 88.0

    feedback_item = FeedbackItem(
        error_id="insufficient_front_knee_flexion",
        phase="impact",
        title="Front Knee Flexion",
        feedback="Excellent knee bend into the stroke.",
        coaching_cue="Maintain low center of gravity.",
        measured_value=122.5,
        target_threshold="< 142.0°",
        severity="high",
        abstained=False,
        detected=False,
    )

    report = FeedbackReport(
        app_name=APP_NAME,
        player_summary="Clean drive mechanics.",
        items=[feedback_item],
        overall_rating="Proficient",
        confidence_score=0.89,
        generated_at="2026-10-28T12:00:00Z",
    )
    assert report.app_name == "CricLens"
    assert len(report.items) == 1


def test_protocols_runtime_checkable() -> None:
    assert isinstance(PerceptionService, type)
    assert isinstance(AssessmentService, type)
