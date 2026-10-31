/**
 * TypeScript type definitions mirroring contracts/*.schema.json
 * These types are the mobile app's typed interface to the backend API.
 * They must stay in sync with the JSON schemas in contracts/.
 *
 * RULES:
 * - NEVER import from ai/ or reference Gemini from this app.
 * - ALL backend communication goes through CricLensApiClient.
 */

// ─── Video ─────────────────────────────────────────────────────────────────

export type MimeType = 'video/mp4' | 'video/quicktime';
export type CameraView =
  | 'SIDE_ON_OFF_SIDE'
  | 'SIDE_ON_LEG_SIDE'
  | 'FRONT_ON'
  | 'OBLIQUE_45'
  | 'UNSPECIFIED';
export type BatsmanHandedness = 'RIGHT' | 'LEFT' | 'UNKNOWN';
export type FPS = 30 | 60 | 120;

export interface VideoMetadata {
  video_id: string;
  filename: string;
  mime_type: MimeType;
  fps: FPS;
  duration_seconds: number;
  resolution: {width: number; height: number};
  file_size_bytes?: number;
  camera_view: CameraView;
  batsman_handedness: BatsmanHandedness;
  submitted_at: string;
  device_model?: string;
}

// ─── Shot Recognition ────────────────────────────────────────────────────────

export type ShotStatus = 'RECOGNIZED' | 'ABSTAIN';
export type CoverageStatus =
  | 'WELL_REPRESENTED'
  | 'LOW_DATA_EXPERIMENTAL'
  | 'UNSUPPORTED_ZERO_SHOT';
export type InferenceMode = 'MOCK' | 'PRODUCTION_LOCAL' | 'PRODUCTION_GPU';
export type AbstainReason =
  | 'LOW_CONFIDENCE'
  | 'INSUFFICIENT_TRAINING_DATA_COVERAGE'
  | 'UNSUPPORTED_SHOT_CATEGORY'
  | 'KEYPOINTS_OCCLUDED'
  | 'VIDEO_TOO_SHORT'
  | 'PHASE_SEGMENTATION_FAILED';

export interface ShotPrediction {
  shot_id: string;
  confidence: number;
}

export interface ShotResult {
  status: ShotStatus;
  shot_id?: string;
  display_name?: string;
  confidence?: number;
  abstain_reason?: AbstainReason;
  abstain_detail?: string;
  top_predictions?: ShotPrediction[];
  coverage_status: CoverageStatus;
  inference_mode: InferenceMode;
}

// ─── Pose Estimation (COCO-17 Standard) ─────────────────────────────────────

export type KeypointName =
  | 'nose'
  | 'left_eye'
  | 'right_eye'
  | 'left_ear'
  | 'right_ear'
  | 'left_shoulder'
  | 'right_shoulder'
  | 'left_elbow'
  | 'right_elbow'
  | 'left_wrist'
  | 'right_wrist'
  | 'left_hip'
  | 'right_hip'
  | 'left_knee'
  | 'right_knee'
  | 'left_ankle'
  | 'right_ankle';

export interface Keypoint {
  name: KeypointName;
  x_norm: number; // Normalized [0,1]
  y_norm: number; // Normalized [0,1]
  confidence: number;
  occluded: boolean;
}

export interface PoseFrame {
  frame_index: number;
  timestamp_ms: number;
  pose_confidence: number;
  pose_valid: boolean;
  keypoints: Keypoint[];
}

export interface PoseResult {
  keypoint_schema: 'COCO_17';
  keypoint_names: KeypointName[];
  frames: PoseFrame[];
  inference_mode: InferenceMode;
}

// ─── Phase Segmentation ──────────────────────────────────────────────────────

export type PhaseName =
  | 'STANCE'
  | 'BACKLIFT'
  | 'STRIDE'
  | 'SHOT_EXECUTION'
  | 'FOLLOW_THROUGH';

export interface BattingPhase {
  phase_name: PhaseName;
  start_frame: number;
  end_frame: number;
  start_timestamp_ms: number;
  end_timestamp_ms: number;
  phase_confidence: number;
  phase_valid: boolean;
  invalidity_reason?: string;
}

export interface PhaseSegmentation {
  total_frames: number;
  fps: number;
  segmentation_valid: boolean;
  /** Always 'PROXY_ESTIMATED_NO_BALL_BAT_TRACKING' — no ball/bat tracking implemented */
  contact_detection_status: 'PROXY_ESTIMATED_NO_BALL_BAT_TRACKING';
  phases: BattingPhase[];
}

// ─── Biomechanics ─────────────────────────────────────────────────────────────

export type DimensionalityClass =
  | 'MEASURABLE_2D'
  | 'ESTIMATED_PROJECTION'
  | 'REQUIRES_3D_INFORMATION';

export interface BiomechanicsMetric {
  metric_id: string;
  display_name: string;
  value: number | null;
  unit: 'degrees' | 'ratio' | 'normalized_units';
  confidence: number;
  valid: boolean;
  invalidity_reason?: string;
  dimensionality_class: DimensionalityClass;
  phase_measured: PhaseName | 'PEAK';
}

export interface NormalizationReference {
  type: 'TORSO_HEIGHT' | 'SHOULDER_WIDTH' | 'HIP_WIDTH';
  pixel_length: number;
  frame_index_used: number;
}

export interface BiomechanicsResult {
  /** Scientific disclosure of 2D projection limitations */
  dimensionality_notice: string;
  measurement_basis: 'NORMALIZED_LIMB_RATIOS';
  normalization_reference: NormalizationReference;
  batsman_handedness: BatsmanHandedness;
  camera_view: CameraView;
  metrics: BiomechanicsMetric[];
}

// ─── Assessment ───────────────────────────────────────────────────────────────

export type AssessmentOverallStatus =
  | 'ASSESSED'
  | 'PARTIALLY_ASSESSED'
  | 'INSUFFICIENT_DATA'
  | 'ABSTAINED';

export type RuleStatus = 'PASS' | 'FAIL' | 'WARN' | 'SKIPPED' | 'INSUFFICIENT_DATA';
export type ValidationStatus =
  | 'UNVALIDATED_PLACEHOLDER'
  | 'EXPERT_REVIEWED'
  | 'EVIDENCE_BASED'
  | 'DEPRECATED';

export interface RuleEvaluation {
  rule_id: string;
  display_name: string;
  status: RuleStatus;
  measured_value: number | null;
  expected_range: {min: number | null; max: number | null} | null;
  validation_status: ValidationStatus;
  source_reference: string;
  evidence_notes: string;
  last_reviewed_by: string | null;
}

export interface AssessmentResult {
  shot_id: string | null;
  overall_status: AssessmentOverallStatus;
  /** Always null until a validated scoring methodology is approved */
  technique_score: number | null;
  technique_score_disclaimer: string;
  rules_version: string;
  rule_evaluations: RuleEvaluation[];
}

// ─── Feedback ─────────────────────────────────────────────────────────────────

export type FeedbackMode =
  | 'LLM_GENERATED'
  | 'DETERMINISTIC_RULE_FALLBACK'
  | 'ABSTAINED_NO_ASSESSMENT';

export interface Drill {
  drill_name: string;
  description: string;
}

export interface FeedbackResult {
  feedback_mode: FeedbackMode;
  fallback_reason?: string;
  summary: string;
  strengths: string[];
  areas_for_improvement: string[];
  drills: Drill[];
  technique_score_disclaimer?: string;
  unvalidated_rules_disclaimer: string;
}

// ─── Full Analysis Result ─────────────────────────────────────────────────────

export interface AnalysisResult {
  shot_result: ShotResult;
  pose_result: PoseResult;
  phase_segmentation: PhaseSegmentation;
  biomechanics: BiomechanicsResult;
  assessment: AssessmentResult;
  feedback: FeedbackResult;
  inference_mode: InferenceMode;
}

// ─── Job Management ───────────────────────────────────────────────────────────

export type JobStatus =
  | 'QUEUED'
  | 'VALIDATING_VIDEO'
  | 'EXTRACTING_FRAMES'
  | 'RECOGNIZING_SHOT'
  | 'ESTIMATING_POSE'
  | 'SEGMENTING_PHASES'
  | 'CALCULATING_BIOMECHANICS'
  | 'ASSESSING_TECHNIQUE'
  | 'GENERATING_FEEDBACK'
  | 'COMPLETED'
  | 'ABSTAINED'
  | 'FAILED';

export interface JobStatusResponse {
  job_id: string;
  status: JobStatus;
  progress_pct: number;
  current_stage: string;
  inference_mode: InferenceMode;
  created_at: string;
  updated_at: string;
  result?: AnalysisResult;
  error_message?: string;
  persistence_disclaimer: string;
}

export interface AnalysisSubmitResponse {
  job_id: string;
  video_id: string;
  status: 'QUEUED';
  message: string;
  poll_url: string;
}

