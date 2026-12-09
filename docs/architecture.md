# CricLens Architecture

**Application**: CricLens  
**Purpose**: Smartphone side-on video biomechanical analysis and explainable feedback for cricket front-foot cover drives.  
**Execution Context**: 4-week sprint with two developer pairs working asynchronously without merge conflicts.

---

## 1. System Overview & Component Boundaries

CricLens enforces a strict **Contract-First Hexagonal Architecture**. `criclens_contracts` defines the domain lingua franca, and all communication between Perception (Team A) and Assessment/Application (Team B) passes strictly through versioned Pydantic models and structural typing protocols.

```
       +-------------------------------------------------------------+
       |               criclens_contracts & specs/                   |
       |  (Shared Domain Language, Pydantic V2, Protocols, Schemas)  |
       +-------------------------------------------------------------+
                     /                               \
                    /                                 \
       +------------------------+        +---------------------------+
       |   Team A: Perception   |        |    Team B: Assessment     |
       |   & Annotation Tools   |        |   & Client Applications   |
       +------------------------+        +---------------------------+
       | packages/perception    |        | packages/assessment       |
       | apps/labeling          |        | apps/api                  |
       | configs/perception     |        | apps/web                  |
       +------------------------+        | configs/assessment        |
                                         +---------------------------+
```

### Component Catalog

| Component | Team Owner | Responsibilities | Key Dependencies |
|:---|:---|:---|:---|
| `contracts/` (`criclens_contracts`) | **Shared** (Both Teams) | Pydantic data schemas, Protocols (`PerceptionService`, `AssessmentService`), JSON schema exports, version pinning. | None (stdlib + `pydantic`) |
| `specs/` | **Shared** (Both Teams) | Error catalog definitions (`specs/errors/*.yaml`), shot spec (`specs/shots/cover_drive.v1.yaml`). | Spec schemas |
| `packages/perception` | **Team A** | Video ingest, quality gating, pose backend registry (MediaPipe, RTMPose lazy, synthetic), tracking, smoothing, canonicalisation (hip-centered, scale/mirror invariant), phase segmentation, auto-discovered feature extractors, debug video overlay rendering. | `criclens_contracts`, OpenCV, MediaPipe, NumPy, SciPy |
| `apps/labeling` | **Team A** | Pose pre-annotation dumpers, CSV label importer, Cohen's kappa inter-annotator agreement reporter. | `criclens_contracts`, `packages/perception` |
| `packages/assessment` | **Team B** | Spec-driven rules engine, model registry (auto-discovered models, XGBoost baseline), grouped cross-validation by player, metric evaluator (stratified by height/age, bootstrap CIs), confidence calibrator & abstention, explainable feedback generator. | `criclens_contracts`, NumPy, Scikit-learn, XGBoost |
| `apps/api` | **Team B** | FastAPI service (`POST /v1/analyses`, `GET /v1/analyses/{id}`, `GET overlay`, `/healthz`), in-process async job queue abstraction, composition root. | `criclens_contracts`, FastAPI, Uvicorn |
| `apps/web` | **Team B** | React + TypeScript + Vite UI: capture guidance, video upload, analysis progress polling, synced video + skeleton overlay canvas, phase timeline, feedback cards with confidence/abstain states. | Web APIs, React, Lucide-React |
| `fixtures/` | **Shared** | Deterministic synthetic cover drive swing generator, 3 golden test cases (varying height/distance/handedness) enabling Team B development isolated from Team A. | NumPy |

---

## 2. End-to-End Data Flow

```mermaid
sequenceDiagram
    autonumber
    actor User as Batter / Coach
    participant Web as apps/web (React)
    participant API as apps/api (FastAPI Composition Root)
    participant Queue as JobQueue
    participant Perc as PerceptionPipeline (Team A)
    participant Canonical as Canonicaliser
    participant Feats as FeatureRegistry
    participant Assess as AssessmentService (Team B)
    participant Rules as RulesEngine & Models

    User->>Web: Upload side-on MP4 + CaptureMetadata
    Web->>API: POST /v1/analyses (Multipart video + metadata)
    API->>Queue: Enqueue AnalysisJob
    API-->>Web: 202 Accepted { analysis_id, status: "pending" }
    
    Queue->>Perc: process(video_path, metadata)
    Perc->>Perc: Ingest & Quality Checks (framerate, visibility, side-on angle)
    Perc->>Perc: Pose Extraction (MediaPipe / RTMPose fallback / Synthetic)
    Perc->>Perc: Tracking & Smoothing (One Euro filter with confidence gate)
    Perc->>Canonical: Normalise: Hip-center, torso+leg length unit scale, mirror if left-handed
    Canonical-->>Perc: CanonicalSequence
    Perc->>Perc: Phase Segmentation (Stance -> Backlift -> Stride -> Impact -> Follow-Through)
    Perc->>Feats: Extract registered features per phase (7 distinct feature modules)
    Feats-->>Perc: FeatureBundle (with validity & confidence per feature)
    Perc->>Perc: Render debug skeleton overlay MP4
    Perc-->>Queue: PoseSequence, CanonicalSequence, PhaseSegmentation, FeatureBundle

    Queue->>Assess: assess(feature_bundle, metadata)
    Assess->>Rules: Evaluate specs/errors/*.yaml thresholds
    Assess->>Rules: Model inference (XGBoost / Calibrated rules)
    Assess->>Assess: Confidence gating & Abstention checks
    Assess->>Assess: Generate plain-language feedback (No injury claims)
    Assess-->>Queue: AssessmentResult & FeedbackReport
    Queue-->>API: Persist complete analysis state

    loop Poll Status
        Web->>API: GET /v1/analyses/{id}
        API-->>Web: AnalysisState (completed, phases, features, feedback)
    end
    Web->>API: GET /v1/analyses/{id}/overlay
    API-->>Web: Stream overlay MP4
    Web->>User: Display synchronized playback, phase slider & feedback cards
```

---

## 3. Team Ownership, Isolation & Governance

To achieve 4-week parallel delivery with zero blocking dependencies:

1. **Strict Dependency Ban**:
   - `packages/perception` **NEVER** imports `packages/assessment`, `apps/api`, or `apps/web`.
   - `packages/assessment` and `apps/web` **NEVER** import `packages/perception`.
   - `apps/api` only interacts with `PerceptionService` and `AssessmentService` via Protocol interfaces injected at the composition root (`apps/api/composition_root.py`).
   - Enforced automatically via `ruff` banned imports and linter gates.
2. **Contract Versioning**:
   - Schema breaking changes fail CI unless version bump is applied and acknowledged by both `@team-a` and `@team-b` in `.github/CODEOWNERS`.
3. **Branching & PR Rules**:
   - Team A branches: `a/<feature-name>`.
   - Team B branches: `b/<feature-name>`.
   - All PRs merged via Squash & Merge to maintain clean bisectable trunk history.
4. **Autonomous Development via Golden Fixtures**:
   - Team B develops and tests models, API, and web interface against `fixtures/` synthetic swings before perception backends are finalized.
5. **No Hardcoded Thresholds**:
   - Biomechanical criteria are versioned declaratively in `specs/errors/*.yaml` and `configs/`. Adding new faults does not require modifying perception or evaluation logic.
