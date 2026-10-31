# CricLens Implementation Plan & Milestone Roadmap

---

## 1. Project Overview & Work Split

CricLens is developed by four engineers operating in two independent pairs:
- **Pair A (AI/ML & Data)**: Shot recognition, YOLO-Pose COCO-17, 5-phase segmentation, 2D biomechanics math, and technique rules engine.
- **Pair B (Platform & Mobile)**: FastAPI backend, async job orchestration, Gemini integration, React Native CLI iOS app, Xcode native setup, and deployment infra.
- **Joint Governance**: Frozen JSON schemas in `contracts/`.

---

## 2. Milestone Tracking

### Milestone 1: Contracts, Architecture & Dynamic Configs (Completed ✅)
- [x] Full directory scaffolding across `ai/`, `backend/`, `mobile/`, `contracts/`, `configs/`, `data/`, `scripts/`, `docs/`.
- [x] Version 1.0.0 JSON Schemas authored for all 7 contracts (`video`, `shot_result`, `pose_result`, `phase_segmentation`, `biomechanics`, `assessment`, `feedback`).
- [x] Dynamic shot taxonomy configured in `configs/shot_manifest.json` with coverage statuses.
- [x] Technique rules configured in `configs/technique_rules.v1.json` with `validation_status: "UNVALIDATED_PLACEHOLDER"`, source citations, and handedness mapping.
- [x] Model hyperparameters and threshold configs in `configs/model_config.yaml`.
- [x] Architecture guide (`docs/architecture.md`), API contract specification (`docs/api_contracts.md`), and implementation plan.

### Milestone 2: AI Pipeline & Biomechanics Engine (Pair A) (Completed ✅)
- [x] Formal Python abstract interfaces (`IShotRecognitionService`, `IPoseEstimationService`, `IPhaseSegmentationService`, `IBiomechanicsService`, `IAssessmentService`, `IFeedbackService`).
- [x] 2D joint angle vector trigonometry with numerical clamping ($\theta = \arccos\left(\frac{\mathbf{u}\cdot\mathbf{v}}{\|\mathbf{u}\|\|\mathbf{v}\|}\right)$).
- [x] Anthropometric normalization (torso-height and limb ratio scaling; no raw pixel measurements).
- [x] Handedness symmetry mapping (mirrors left/right keypoint topology for left-handed batsmen).
- [x] Technique rules evaluator carrying forward rule validation status and optional null score.
- [x] Mock implementations for shot recognition (coverage-aware abstain), COCO-17 pose sequence generation, and 5-phase segmentation.
- [x] Dataset inspection script (`scripts/inspect_dataset.py`) and leak-free player-grouped split script (`scripts/split_dataset_by_player.py`).
- [x] Unit test suite covering vector math, angle calculations, normalization, handedness mirroring, and mock behavior (43 passing tests).

### Milestone 3: FastAPI Backend & Asynchronous Jobs (Pair B) (Completed ✅)
- [x] Pydantic v2 schemas mirroring `contracts/*.schema.json`.
- [x] In-memory concurrency-safe `InMemoryJobManager` with TTL cleanup and documented single-node limitations.
- [x] Video ingestion validator (`VideoValidator`) enforcing 100MB max size, duration constraints, and MIME type checking.
- [x] Guaranteed temporary video lifecycle cleanup via `temp_video_file()` async context manager.
- [x] Pipeline orchestrator coordinating the stages and emitting explicit job progress updates.
- [x] `GeminiFeedbackService` with verified deterministic rule fallback when `GEMINI_API_KEY` is not present or API fails.
- [x] REST endpoints: `GET /api/v1/health`, `GET /api/v1/shots/manifest`, `POST /api/v1/analyze`, `GET /api/v1/jobs/{job_id}`.
- [x] Integration tests for health check, shot manifest, video validator, Gemini fallback, job manager, and analysis submission (30 passing tests).

### Milestone 4: Mobile React Native iOS Application (Pair B) (Completed ✅)
- [x] React Native CLI project foundation with TypeScript (`mobile/`).
- [x] Native Xcode workspace configuration (`mobile/ios/CricLens.xcodeproj`, `mobile/ios/Podfile`, `mobile/ios/CricLens/Info.plist`).
- [x] Camera, microphone, and photo library permission keys configured with user-facing purpose descriptions.
- [x] 60 FPS baseline capture with opt-in 120 FPS high-speed recording toggle.
- [x] Simulator test harness allowing end-to-end execution on iOS Simulator without physical camera hardware.
- [x] Screens: `CameraScreen`, `AnalysisScreen` (with animated progress and persistence notice), `ResultsScreen` (with shot badge, abstain banner, 5-phase timeline, 2D biomechanics cards, unvalidated technique badges, and AI coach card), `HistoryScreen`, `SettingsScreen`.
- [x] Typed API client (`CricLensApiClient`) communicating strictly via backend REST contracts.

### Milestone 5: Verification, Synthetic Fixtures & CI (Completed ✅)
- [x] Synthetic fixtures generated in `tests/fixtures/` (`sample_video_60fps.json`, `sample_video_120fps.json`, `sample_cover_drive_analysis.json`, `sample_abstained_analysis.json`).
- [x] Contract tests validating JSON schemas against fixtures and payloads (`tests/contract_tests/`).
- [x] 100% test pass rate across AI, backend, and contract test suites (82 passed tests).
- [x] Environment configuration template (`.env.example`), `.gitignore`, and `docker-compose.yml`.

