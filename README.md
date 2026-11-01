# CricLens 🏏

> Production-quality cricket batting biomechanical analysis product powered by YOLO-Pose, 2D kinematic trigonometry, and Google Gemini AI coaching.

---

## 1. Architectural Highlights

- **Decoupled Two-Pair Engineering**:
  - **Pair A** owns `ai/`, `data/`, `configs/` (shot recognition, COCO-17 YOLO-Pose, 5-phase segmentation, 2D biomechanics mathematics, technique rules engine). **Zero dependency on Google Gemini.**
  - **Pair B** owns `backend/`, `mobile/`, and infrastructure (FastAPI REST gateway, async in-memory job state machine, server-side `GeminiFeedbackService` with verified deterministic rule fallback, React Native CLI native iOS application).
- **Frozen Contract Governance**:
  - All communication is governed by 7 versioned JSON schemas in `contracts/` (`video`, `shot_result`, `pose_result`, `phase_segmentation`, `biomechanics`, `assessment`, `feedback`).
  - No unilateral schema modifications; requires approval from both pairs.
- **Scientific Integrity**:
  - **2D Image-Plane Disclosure**: Discloses that single-camera video cannot measure 3D bat face azimuth or out-of-plane rotation.
  - **Unvalidated Technique Thresholds**: All rules carry `validation_status: "UNVALIDATED_PLACEHOLDER"` and source citations.
  - **Optional Score**: Technique score is `null` by default until an empirical, coach-approved methodology is established.
  - **Standard COCO-17 Keypoints**: Uses standard COCO landmark topology; no fabricated cricket landmarks.
  - **Contact Proxy Notice**: Ball and bat are not tracked; downswing peak is identified via kinematic proxies.
- **Coverage-Aware Prediction Abstention**:
  - Shot categories are loaded dynamically from `configs/shot_manifest.json`.
  - Categories with zero or low sample counts automatically trigger an explicit `ABSTAIN` status with diagnostic reason codes.
- **Camera Frame Rates**:
  - 60 FPS standard capture across all iPhones.
  - 120 FPS high-speed capture available as an opt-in toggle for compatible hardware (iPhone 13 Pro+).

---

## 2. Repository Structure

```
criclens/
├── contracts/                        # [Joint Governance] Versioned JSON schemas
│   ├── video.schema.json
│   ├── shot_result.schema.json
│   ├── pose_result.schema.json
│   ├── phase_segmentation.schema.json
│   ├── biomechanics.schema.json
│   ├── assessment.schema.json
│   └── feedback.schema.json
├── configs/                          # [Pair A] Dynamic ML manifests & rules
│   ├── shot_manifest.json            # Shot taxonomy & sample coverage
│   ├── technique_rules.v1.json       # Versioned posture rules (unvalidated)
│   └── model_config.yaml             # Model hyperparameters & thresholds
├── ai/                               # [Pair A] Pure ML pipeline (No Gemini dependency)
│   ├── interfaces.py                 # Abstract Base Classes
│   ├── shot_recognition/            # Shot classifier & coverage-aware mock
│   ├── pose_estimation/             # Standard COCO-17 YOLO-Pose tracker
│   ├── phase_segmentation/          # 5 batting phases (Stance -> Follow-through)
│   ├── biomechanics/                # 2D angle trigonometry & normalized limb ratios
│   ├── assessment/                  # Rules evaluator with source provenance
│   └── tests/                       # 43 unit tests for math and symmetry
├── backend/                          # [Pair B] FastAPI REST gateway & orchestrator
│   ├── app/
│   │   ├── main.py                  # Lifespan & CORS middleware
│   │   ├── core/                    # Config (Pydantic BaseSettings), logging
│   │   ├── schemas/                 # Pydantic v2 models mirroring contracts/
│   │   ├── services/
│   │   │   ├── job_manager.py       # Async InMemoryJobManager with TTL
│   │   │   ├── video_validator.py   # Size, duration, codec, auto-cleanup
│   │   │   ├── gemini_feedback_service.py # Gemini + deterministic fallback
│   │   │   └── pipeline_orchestrator.py   # Coordinates async job pipeline
│   │   └── api/v1/                  # /health, /shots/manifest, /analyze, /jobs/{id}
│   └── tests/                       # 30 API integration tests
├── mobile/                           # [Pair B] React Native CLI (TypeScript) iOS App
│   ├── ios/                         # Native Xcode project, Podfile, Info.plist
│   └── src/
│       ├── screens/                 # CameraScreen, AnalysisScreen, ResultsScreen
│       ├── services/                # Typed CricLensApiClient (No client Gemini)
│       ├── types/                   # TypeScript interfaces from contracts/
│       └── theme/                   # Cricket-themed design system
├── data/                             # [Pair A] Raw/processed data (Git-ignored)
├── scripts/                          # Tooling: dataset inspection, split, tests
├── tests/
│   ├── contract_tests/              # Schema conformance test suite
│   └── fixtures/                    # Deterministic synthetic sample outputs
├── docs/                            # System architecture, API contracts, milestones
├── docker-compose.yml
├── .env.example
└── README.md
```

---

## 3. Quick Start Guide

### 3.1 Backend Setup & Execution

```bash
# 1. Setup virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install backend dependencies
pip install -r backend/requirements.txt

# 3. Configure environment
cp .env.example .env
# Optional: Set GEMINI_API_KEY in .env (if left empty, deterministic fallback is used)

# 4. (PRODUCTION_* modes only) Provision model weights - git-ignored, never auto-downloaded at runtime
python scripts/provision_weights.py --check   # report status; omit --check to download what has a URL
# YOLO-Pose (yolo11n-pose.pt) is fetched and hash-verified into ai/models/weights/ (override: YOLO_WEIGHTS).
# The trained shot classifier (best.pt) must be supplied by the AI team:
#   python scripts/provision_weights.py --import shot-frame-cnn-resnet18=/path/to/best.pt

# 5. Start FastAPI server
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload
```

Verify backend health:
```bash
curl http://localhost:8000/api/v1/health
```

### 3.2 Mobile Setup & Execution (iOS)

```bash
cd mobile

# 1. Install npm packages
npm install

# 2. Install iOS CocoaPods (macOS with Xcode only)
cd ios && pod install && cd ..

# 3. Launch React Native Metro bundler
npx react-native start

# 4. Run on iOS Simulator (in a new terminal)
npx react-native run-ios
```

> **Simulator Note**: The iOS Simulator cannot access hardware camera sensors. Use the built-in **Simulator Test Harness** on the Record screen to dispatch synthetic batting strokes and test full end-to-end job polling.

---

## 4. Running the Verification Suite

Run all 82 tests and TypeScript typechecks in one command:

```bash
./scripts/run_all_tests.sh
```

Or run test suites independently:

```bash
# AI & Biomechanics unit tests (43 tests)
.venv/bin/python -m pytest ai/tests/ -v

# Contract schema conformance tests (9 tests)
.venv/bin/python -m pytest tests/contract_tests/ -v

# Backend API integration tests (30 tests)
.venv/bin/python -m pytest backend/tests/ -v

# Mobile TypeScript typecheck (0 errors)
cd mobile && npx tsc --noEmit
```

---

## 5. Documentation & Technical Reports

- **System Architecture**: [docs/architecture.md](file:///Users/saiabhiram/Developer/AI-ML/CoE_cricket/docs/architecture.md)
- **API Contracts Specification**: [docs/api_contracts.md](file:///Users/saiabhiram/Developer/AI-ML/CoE_cricket/docs/api_contracts.md)
- **Known Limitations & Biomechanical Disclosures**: [docs/known_limitations.md](file:///Users/saiabhiram/Developer/AI-ML/CoE_cricket/docs/known_limitations.md)
- **Xcode iOS Build & Deployment Guide**: [docs/xcode_build_guide.md](file:///Users/saiabhiram/Developer/AI-ML/CoE_cricket/docs/xcode_build_guide.md)
- **Shot Recognition Model Performance Report**: [docs/model_performance_report.md](file:///Users/saiabhiram/Developer/AI-ML/CoE_cricket/docs/model_performance_report.md)
- **Dataset Inspection Report**: [docs/dataset_inspection_report.md](file:///Users/saiabhiram/Developer/AI-ML/CoE_cricket/docs/dataset_inspection_report.md)

---

## 6. Security & Invariant Disclosures

1. **Gemini API Key Confidentiality**: The `GEMINI_API_KEY` exists exclusively in backend server memory. It is never transmitted to or bundled with the mobile client.
2. **In-Memory Job Manager Limitations**: The current `InMemoryJobManager` is single-node and volatile. Server restarts clear job history. Refer to [docs/architecture.md](file:///Users/saiabhiram/Developer/AI-ML/CoE_cricket/docs/architecture.md) for the production Celery + Redis + PostgreSQL migration roadmap.
3. **Technique Threshold Status**: Joint angles in `configs/technique_rules.v1.json` are initial placeholders and must not be used as clinical or authoritative coaching standards until reviewed by an accredited cricket coach.
4. **2D Single-Camera Kinematics**: Measurements represent 2D projections onto the image plane. Bat face azimuth and out-of-plane rotations require 3D optical tracking or IMU sensors. Refer to [docs/known_limitations.md](file:///Users/saiabhiram/Developer/AI-ML/CoE_cricket/docs/known_limitations.md).

