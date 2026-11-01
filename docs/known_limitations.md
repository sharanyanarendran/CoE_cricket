# CricLens — Known Technical & Biomechanical Limitations

**Document Version:** 1.0.0  
**Target Audience:** Coaches, Athletes, Engineers, Reviewers  
**Classification:** Scientific & Engineering Disclosure  

---

## 1. Biomechanics & Computer Vision Limitations

### 1.1 2D Image-Plane Projection vs. 3D Kinematics
- **Limitation:** CricLens derives joint angles and segment motions from single-camera video streams. All measurements represent **2D projections** onto the camera's image plane.
- **Impact:**
  - True 3D joint angles (such as complex shoulder girdle rotations or hip axial rotation) cannot be calculated without multi-camera optical setups or IMU sensors.
  - Out-of-plane motions (e.g. bat face azimuth, bat twist, and diagonal bat paths) suffer from perspective compression and foreshortening.
- **Mitigation:** The system explicitly classifies all metrics into `MEASURABLE_2D`, `ESTIMATED_PROJECTION`, or `REQUIRES_3D_INFORMATION`. Features requiring 3D spatial data are flagged and not asserted as ground truth.

### 1.2 Absence of Direct Ball and Bat Tracking
- **Limitation:** Standard human pose estimation models (COCO-17 keypoints) detect player body landmarks only. They do not locate the cricket ball, bat handle, or bat blade.
- **Impact:**
  - Impact timing cannot be verified by ball-bat collision detection.
  - Bat face angle at impact cannot be directly measured.
- **Mitigation:** Phase segmentation employs kinematic proxies (e.g. peak wrist linear velocity and downswing deceleration) to estimate the shot execution window. The phase result contract mandates the status: `PROXY_ESTIMATED_NO_BALL_BAT_TRACKING`.

### 1.3 Keypoint Occlusion & Motion Blur
- **Limitation:** Fast batting actions (such as pull and hook shots) produce high angular wrist and elbow velocities that cause motion blur at 30 or 60 FPS. In addition, front-leg/back-leg cross-overs or side-on camera views frequently occlude the rear limbs.
- **Impact:** Occluded or low-confidence keypoints can degrade joint angle precision.
- **Mitigation:** The YOLO-Pose module tracks landmark confidence scores per frame, automatically applies temporal smoothing with Savitzky-Golay filtering, and marks metrics as `valid: false` with explanatory reason codes when critical landmarks drop below confidence thresholds.

---

## 2. Shot Recognition & Dataset Constraints

### 2.1 Lack of Player Identity Metadata in Public Datasets
- **Limitation:** The foundational Kaggle Cricket Shot Dataset contains web-scraped clips without verified player ID tags or match metadata.
- **Impact:**
  - True player-independent generalization (leave-one-player-out cross-validation) could not be strictly isolated by player ID.
  - To prevent data leakage, training used perceptual hashing and near-duplicate cluster hold-outs.
- **Mitigation:** Model performance reports clearly disclose that benchmark metrics represent split hold-outs rather than verified player-independent club tests. Field testing with local club cricketers is scheduled for production calibration.

### 2.2 Category Imbalance & Class Confusion
- **Limitation:** High visual similarity exists between horizontal-bat shots (e.g. `square_cut` vs. `late_cut` vs. `slash`) and between back-foot defensive shots.
- **Impact:** `square_cut` achieves lower F1 scores (0.378) compared to straight drives (0.929) or defensive strokes (0.909).
- **Mitigation:** The shot manifest incorporates dynamic coverage status (`WELL_REPRESENTED`, `LOW_DATA_EXPERIMENTAL`, `UNSUPPORTED_ZERO_SHOT`). If confidence is below the manifest threshold (0.65), the system triggers an explicit `ABSTAIN` status instead of guessing.

---

## 3. Coaching Rules & Biomechanical Criteria

### 3.1 Unvalidated Placeholder Thresholds
- **Limitation:** Technique criteria defined in `configs/technique_rules.v1.json` are initial working ranges compiled from coaching literature (e.g., MCC Masterclass, Woolmer Coaching Manual). They have not yet undergone statistical validation across elite vs. amateur cohort studies.
- **Impact:** Angle tolerances (e.g. front elbow angle > 150° for cover drive) may vary naturally with a player's height, stance width, grip style, and pitch bounce.
- **Mitigation:**
  - Every technique rule carries the explicit status: `"validation_status": "UNVALIDATED_PLACEHOLDER"`.
  - The aggregate `technique_score` is deliberately set to `null` to avoid misleading players with an uncalibrated numeric rating.

---

## 4. System Architecture & Infrastructure Constraints

### 4.1 In-Memory Job Storage (Development Mode)
- **Limitation:** The default backend implementation uses `InMemoryJobManager` with in-process state storage.
- **Impact:** Restarting the FastAPI process clears active and historical job state. It cannot scale horizontally across multiple worker nodes without shared storage.
- **Mitigation:** Analysis results are persisted to disk under `runs/<job_id>/result.json`. A documented migration path to Redis + Celery + PostgreSQL is provided in `docs/architecture.md`.

### 4.2 Gemini API Availability & Rate Limiting
- **Limitation:** Cloud-based LLM generation is subject to network latency, API quota exhaustion, or external downtime.
- **Mitigation:** The `GeminiFeedbackService` includes a verified deterministic rule fallback engine. If the API key is missing, network times out, or quota is exceeded, coaching feedback is synthesized directly from rule evaluations with zero user-facing degradation.
