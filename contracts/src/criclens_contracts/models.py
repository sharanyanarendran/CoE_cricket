"""Pydantic v2 data models for CricLens contracts."""

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field

from criclens_contracts.constants import APP_NAME, DEFAULT_SHOT_NAME


AgeBand = Literal["u15", "u19", "senior", "open"]
Handedness = Literal["right", "left"]
CameraView = Literal["off_side_side_on", "leg_side_side_on", "side_on"]
PhaseName = Literal["stance", "backlift", "stride", "impact", "follow_through"]
Severity = Literal["low", "medium", "high"]


class CaptureMetadata(BaseModel):
    """Metadata recorded or specified at capture time."""

    model_config = ConfigDict(extra="forbid")

    height_cm: Optional[float] = Field(
        default=None,
        ge=100.0,
        le=250.0,
        description="Batsman height in centimeters if provided",
    )
    age_band: AgeBand = Field(
        default="open",
        description="Competitive age grouping for benchmarking",
    )
    handedness: Handedness = Field(
        default="right",
        description="Batting stance: right-handed or left-handed",
    )
    camera_view: CameraView = Field(
        default="off_side_side_on",
        description="Camera viewpoint relative to batsman",
    )
    fps: float = Field(
        default=30.0,
        ge=15.0,
        le=240.0,
        description="Capture video framerate in frames per second",
    )


class Joint(BaseModel):
    """2D or 3D coordinate of an anatomical keypoint."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., description="Canonical keypoint identifier")
    x: float = Field(..., description="Horizontal coordinate")
    y: float = Field(..., description="Vertical coordinate")
    z: float = Field(default=0.0, description="Depth coordinate if available")
    confidence: float = Field(
        default=1.0, ge=0.0, le=1.0, description="Keypoint visibility / detector score"
    )


class PoseFrame(BaseModel):
    """Single frame of extracted keypoints."""

    model_config = ConfigDict(extra="forbid")

    frame_index: int = Field(..., ge=0, description="Zero-indexed video frame number")
    timestamp_sec: float = Field(..., ge=0.0, description="Timestamp from video start")
    keypoints: Dict[str, Joint] = Field(
        default_factory=dict, description="Dictionary of keypoint name to Joint"
    )


class PoseSequence(BaseModel):
    """Temporal sequence of raw detected poses."""

    model_config = ConfigDict(extra="forbid")

    frames: List[PoseFrame] = Field(..., description="Chronological sequence of pose frames")
    fps: float = Field(..., ge=1.0, description="Sequence framerate")
    metadata: CaptureMetadata = Field(..., description="Video capture context")


class CanonicalSequence(BaseModel):
    """Temporal sequence normalized for translation, body scale, and handedness.

    - Centered at mid-hip (mid-hip = (0, 0, 0))
    - Scaled by torso + leg length reference (unit length)
    - Mirrored horizontally for left-handers so all downstream models see standard right-handed orientation
    - No raw pixel distances downstream!
    """

    model_config = ConfigDict(extra="forbid")

    frames: List[PoseFrame] = Field(..., description="Normalized pose frames")
    torso_length_ref: float = Field(
        ..., gt=0.0, description="Torso length used for unit scale normalisation"
    )
    leg_length_ref: float = Field(
        ..., gt=0.0, description="Leg length used for unit scale normalisation"
    )
    is_mirrored: bool = Field(
        ..., description="True if left-hander was horizontally mirrored to standard stance"
    )
    fps: float = Field(..., ge=1.0, description="Effective frame rate")


class PhaseInterval(BaseModel):
    """Frame interval and confidence for an identified stroke phase."""

    model_config = ConfigDict(extra="forbid")

    phase: PhaseName = Field(..., description="Phase identifier")
    start_frame: int = Field(..., ge=0, description="Inclusive start frame index")
    end_frame: int = Field(..., ge=0, description="Inclusive end frame index")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Phase segmentation confidence")


class PhaseSegmentation(BaseModel):
    """Stroke phase segmentation containing all 5 key intervals."""

    model_config = ConfigDict(extra="forbid")

    stance: PhaseInterval
    backlift: PhaseInterval
    stride: PhaseInterval
    impact: PhaseInterval
    follow_through: PhaseInterval
    overall_confidence: float = Field(
        ..., ge=0.0, le=1.0, description="Aggregated confidence across all phase boundaries"
    )


class FeatureValue(BaseModel):
    """Biomechanical feature extracted for a specific stroke phase."""

    model_config = ConfigDict(extra="forbid")

    feature_id: str = Field(..., description="Unique feature identifier")
    value: float = Field(..., description="Numerical feature measurement")
    valid: bool = Field(..., description="True if keypoint quality was sufficient for measurement")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Measurement reliability score")
    phase: PhaseName = Field(..., description="Phase during which the feature is measured")
    units: str = Field(default="", description="Measurement units (e.g., degrees, ratio)")
    description: str = Field(default="", description="Human-readable description")


class FeatureBundle(BaseModel):
    """Collection of named biomechanical features across phases."""

    model_config = ConfigDict(extra="forbid")

    features: Dict[str, FeatureValue] = Field(
        ..., description="Map of feature ID to extracted feature value"
    )
    metadata: CaptureMetadata = Field(..., description="Context metadata")
    phase_segmentation: PhaseSegmentation = Field(..., description="Underlying phase segmentation")


class AssessmentError(BaseModel):
    """Evaluation result for a specific fault from specs/errors/*.yaml."""

    model_config = ConfigDict(extra="forbid")

    error_id: str = Field(..., description="Canonical error identifier")
    name: str = Field(..., description="Human readable fault name")
    phase: PhaseName = Field(..., description="Phase where error is manifested")
    probability: float = Field(..., ge=0.0, le=1.0, description="Model-predicted fault probability")
    detected: bool = Field(..., description="True if error threshold exceeded and confident")
    abstained: bool = Field(
        ..., description="True if decision was abstained due to low confidence or ambiguity"
    )
    abstain_reason: Optional[str] = Field(
        default=None, description="Explanation when assessment abstains"
    )
    confidence: float = Field(..., ge=0.0, le=1.0, description="Evaluation confidence")
    supporting_feature_ids: List[str] = Field(
        default_factory=list, description="IDs of features justifying this assessment"
    )
    measured_values: Dict[str, float] = Field(
        default_factory=dict, description="Numerical values extracted for supporting features"
    )
    threshold_description: str = Field(
        default="", description="Rubric reference describing standard"
    )


class AssessmentResult(BaseModel):
    """Comprehensive technical assessment across all evaluated errors."""

    model_config = ConfigDict(extra="forbid")

    errors: List[AssessmentError] = Field(
        ..., description="Evaluations for each defined error in rubric"
    )
    overall_score: float = Field(..., ge=0.0, le=100.0, description="Calculated technique score")
    abstained: bool = Field(..., description="True if the entire assessment abstained")
    summary: str = Field(..., description="High-level biomechanical technique summary")


class FeedbackItem(BaseModel):
    """Actionable coaching feedback card."""

    model_config = ConfigDict(extra="forbid")

    error_id: str = Field(..., description="Associated error ID")
    phase: PhaseName = Field(..., description="Stroke phase")
    title: str = Field(..., description="Card title")
    feedback: str = Field(..., description="Plain-language coaching explanation")
    coaching_cue: str = Field(..., description="Short actionable drill or mental cue")
    measured_value: Optional[float] = Field(
        default=None, description="Actual measured value if available"
    )
    target_threshold: Optional[str] = Field(
        default=None, description="Ideal target range from rubric"
    )
    severity: Severity = Field(default="medium", description="Fault severity rating")
    abstained: bool = Field(default=False, description="Whether feedback is in abstained state")
    detected: bool = Field(default=False, description="Whether fault was actively detected")


class FeedbackReport(BaseModel):
    """Complete user-facing feedback report."""

    model_config = ConfigDict(extra="forbid")

    app_name: str = Field(default=APP_NAME, description="Application name constant")
    shot_name: str = Field(default=DEFAULT_SHOT_NAME, description="Analyzed cricket stroke")
    player_summary: str = Field(..., description="Summary coaching statement")
    items: List[FeedbackItem] = Field(..., description="Feedback cards for player")
    overall_rating: str = Field(..., description="Qualitative rating (e.g., Proficient, Developing)")
    confidence_score: float = Field(..., ge=0.0, le=1.0, description="System evaluation confidence")
    generated_at: str = Field(..., description="ISO 8601 generation timestamp")
    raw_metrics: Dict[str, Any] = Field(
        default_factory=dict, description="Supplementary metric dictionary for UI rendering"
    )
