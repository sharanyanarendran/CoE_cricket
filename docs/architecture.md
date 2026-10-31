# CricLens Architecture & Technical Blueprint

CricLens is a production-quality cricket batting biomechanical analysis platform designed for video recorded on an iPhone.

---

## 1. High-Level System Architecture

```mermaid
flowchart TD
    subgraph Mobile["Mobile Layer (Pair B - React Native iOS)"]
        CameraModule["Vision Camera Engine\n(60 FPS Baseline / 120 FPS Hardware Opt-in)"]
        MobileClient["Typed CricLens API Client\n(Frozen TypeScript Schemas)"]
        UI["Analysis Dashboard\n(Phases, Biomechanics, Coach Cards, Abstain Banner)"]
        CameraModule --> MobileClient
        MobileClient --> UI
    end

    subgraph Backend["Backend Gateway (Pair B - FastAPI)"]
        API["FastAPI REST Endpoints\n(/health, /analyze, /jobs/{id}, /shots/manifest)"]
        Validator["Video Ingestion & Temp File Lifecycle Manager\n(Max 100MB, 1.5s-15s, Auto-Cleanup)"]
        JobMgr["InMemoryJobManager\n(Concurrency-Safe Dict + TTL Eviction)\n[Documented Single-Node Boundary]"]
        GeminiService["GeminiFeedbackService\n(Server-Side API Key + Deterministic Fallback Engine)"]
        
        API --> Validator
        Validator --> JobMgr
        JobMgr --> GeminiService
    end

    subgraph Governance["Joint Governance (Pair A + Pair B)"]
        Contracts["contracts/*.schema.json (v1.0.0 Frozen)\n[Requires Two-Pair Sign-off to Alter]"]
    end

    subgraph AIPipeline["AI Engine (Pair A - Python / PyTorch / YOLO-Pose)"]
        ShotService["ShotRecognitionService\n(Manifest-Driven, Coverage-Aware Abstain)"]
        PoseService["PoseEstimationService\n(Standard COCO-17 YOLO-Pose Topology)"]
        PhaseSegmenter["PhaseSegmentationService\n(Stance, Backlift, Stride, Execution, Follow-Through)"]
        BioCalculator["BiomechanicsCalculator\n(2D Joint Angles & Normalised Limb Ratios)"]
        AssessmentEngine["AssessmentEvaluator\n(Rule Engine: Unvalidated Placeholders & Provenance)"]
        
        PoseService --> PhaseSegmenter
        PhaseSegmenter --> BioCalculator
        ShotService --> AssessmentEngine
        BioCalculator --> AssessmentEngine
    end

    Contracts -.->|Types| MobileClient
    Contracts -.->|Pydantic Schemas| API
    Contracts -.->|Interfaces| AIPipeline

    MobileClient -->|Multipart Video Upload / Polling| API
    JobMgr -->|Abstract Python Interfaces| AIPipeline
    AssessmentEngine -->|Structured Assessment Payload| JobMgr
    JobMgr -->|Prompt Context| GeminiService
    GeminiService -->|Secure HTTPS| GoogleGemini["Google Gemini API"]
```

---

## 2. Team Ownership & Interface Boundaries

| Team | Scope | Key Modules | Hard Rules |
|---|---|---|---|
| **Pair A** | AI / ML, Data, ML Configs | `ai/`, `data/`, `configs/` | • Zero dependency on Google Gemini or LLM libraries.<br>• Never hardcode shot categories in code (load from `shot_manifest.json`).<br>• Never hardcode joint thresholds in code (load from `technique_rules.v1.json`).<br>• Output structured `AssessmentResult` consumed by backend. |
| **Pair B** | Backend, Mobile, Infrastructure | `backend/`, `mobile/`, deployment | • Gemini API credentials strictly confined to backend server environment.<br>• Never call Gemini directly from the mobile app.<br>• React Native CLI with native iOS project compatible with Xcode.<br>• Guarantee temporary video cleanup on job completion or error. |
| **Joint (A + B)** | System Contracts & Tooling | `contracts/`, `tests/`, `scripts/` | • Versioned schemas in `contracts/*.schema.json` require joint sign-off to modify.<br>• Automated contract drift tests run on CI. |

---

## 3. Machine Learning & Biomechanical Principles

### 3.1 Strict 2D Projection Disclosure
All angle measurements are calculated in the camera image plane:
$$\theta = \arccos\left(\frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\| \|\mathbf{v}\|}\right)$$
Out-of-plane movements (e.g. true bat-face angle, 3D pelvis rotation) cannot be measured with a single camera. Every biomechanical output explicitly carries the mandatory disclosure notice:
> *"All angles and ratios are 2D image-plane projections. Out-of-plane movements cannot be measured. True 3D biomechanics require multi-camera or depth sensor input."*

### 3.2 Unvalidated Technique Rules & Source Tracking
No arbitrary "ideal" angles are invented. All initial thresholds in `configs/technique_rules.v1.json` are:
1. Marked with `validation_status: "UNVALIDATED_PLACEHOLDER"`.
2. Stored with full provenance (`source_reference`, `evidence_notes`, `last_reviewed_by: null`).
3. Accompanied by `technique_score: null` until a coach-approved, empirical scoring methodology is established.

### 3.3 Standard COCO-17 Keypoint Topology
Pose estimation uses the exact 17 keypoints of standard COCO YOLO-Pose (nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles). No imaginary cricket keypoints (e.g. "bat_toe", "ball") are present in the pose schema.

### 3.4 5-Phase Segmentation & Contact Handling
Batting motion is chronologically segmented into:
1. `STANCE`: Setup prior to delivery.
2. `BACKLIFT`: Elevation of bat and initial trigger movement.
3. `STRIDE`: Front foot plant or back foot retreat.
4. `SHOT_EXECUTION`: Downswing to kinematic extension peak.
5. `FOLLOW_THROUGH`: Post-execution balance recovery.

Because ball and bat are not tracked by standard pose models, the execution timing is estimated via kinematic proxies (wrist/elbow velocity peaks) and explicitly flagged:
`contact_detection_status: "PROXY_ESTIMATED_NO_BALL_BAT_TRACKING"`.

### 3.5 Coverage-Aware Prediction Abstention
Every shot definition in `configs/shot_manifest.json` tracks training-data coverage (`WELL_REPRESENTED`, `LOW_DATA_EXPERIMENTAL`, `UNSUPPORTED_ZERO_SHOT`). If a shot has zero or poor representation, the system explicitly returns `status: "ABSTAIN"` with an appropriate reason code rather than generating misleading coaching advice.

---

## 4. Backend Architecture & Job Management

### 4.1 State Machine
Asynchronous analysis jobs progress through explicit lifecycle states:
`QUEUED` $\to$ `VALIDATING_VIDEO` $\to$ `EXTRACTING_FRAMES` $\to$ `RECOGNIZING_SHOT` $\to$ `ESTIMATING_POSE` $\to$ `SEGMENTING_PHASES` $\to$ `CALCULATING_BIOMECHANICS` $\to$ `ASSESSING_TECHNIQUE` $\to$ `GENERATING_FEEDBACK` $\to$ `COMPLETED` (or `ABSTAINED` / `FAILED`).

### 4.2 In-Memory Job Management Boundaries & Production Upgrade Path
- **Current Development Implementation**: `InMemoryJobManager` uses an `asyncio.Lock`-protected dictionary with 60-minute TTL cleanup.
- **Documented Limitations**:
  - *Process Volatility*: Restarting the backend server drops all in-memory jobs.
  - *Single-Node*: Does not scale horizontally across multiple instances without sticky sessions.
- **Production Migration Path**:
  - Swap `InMemoryJobManager` for a distributed Celery or ARQ task queue.
  - Use Redis as the message broker.
  - Store job records and results in PostgreSQL.

### 4.3 Video Validation & Cleanup Lifecycle
- Size: Max 100 MB (`HTTP 413 Payload Too Large`).
- Format: `video/mp4`, `video/quicktime` (`HTTP 422 Unprocessable Entity`).
- Duration: 1.5s to 15.0s.
- Automatic Cleanup: Files are written to temporary storage via `temp_video_file()` async context manager, guaranteeing deletion in `finally` blocks upon completion or exception.

### 4.4 Resilient Gemini Feedback & Deterministic Fallback
- Gemini API key is loaded exclusively from the server environment (`GEMINI_API_KEY`).
- If `GEMINI_API_KEY` is omitted, or if Gemini calls fail (quota/network), the system returns `feedback_mode: "DETERMINISTIC_RULE_FALLBACK"` with verified coaching tips derived directly from technique assessment passes and fails.
- Hallucinated or fabricated AI feedback is strictly prohibited.

---

## 5. Mobile iOS Architecture (React Native CLI)

- **Native Foundation**: Configured using React Native CLI with a real native Xcode project in `mobile/ios/` (`CricLens.xcodeproj`, `Podfile`, `Info.plist`).
- **Temporal Frame Rates**:
  - `60 FPS`: Default standard on all supported iPhones (iPhone 8+).
  - `120 FPS`: Optional opt-in high-speed mode negotiated at runtime for devices with A15 Bionic or later (iPhone 13 Pro+).
- **Simulator vs. Device Execution**:
  - Simulator: Full UI, navigation, API upload, and status polling via a dedicated test harness.
  - Physical iPhone: Real camera recording with `react-native-vision-camera`.

