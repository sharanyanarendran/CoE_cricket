# CricLens Academy — Comprehensive Internship Project Review Synopsis

> **Document Purpose:** Primary preparation dossier for the internship project review before technical evaluators and external jury members. Grounded strictly in verified repository implementation, measured benchmarks, and actual system behavior.  
> **Project:** **CricLens Academy** — Markerless AI Cricket Batting Biomechanics & Squad Intelligence Platform (`CoE_cricket`)  
> **Review Focus:** Problem formulation, architecture, end-to-end pipeline, engineering decisions, defensible novelty, empirical results, limitations, presentation narrative, and jury Q&A — *not a line-by-line code walkthrough*.

---

## Quick Status Audit (Evidence-Based Implementation Matrix)

Before diving in, external evaluators appreciate honesty about **what is actually built vs. partial vs. planned**:

| Capability | Status | Evidence in Repository |
|---|---|---|
| 10-shot ResNet-18 Frame-CNN classifier with abstention (`< 0.55`) | **Fully Implemented** | `ai/shot_recognition/inference.py`, `models/production.json`, `configs/shot_manifest.json` |
| YOLO11n-Pose (`COCO-17`) + Batter-Locked Tracker + occlusion coasting + gap interpolation | **Fully Implemented** | `ai/pose_estimation/yolo_pose.py` |
| Confidence-gated **One Euro** adaptive temporal filter | **Fully Implemented** | `ai/pose_estimation/smoothing.py` (merged from CCVR) |
| Adaptive 5-phase kinematic segmentation (wrist/hip speed + apex/hip fallback) | **Fully Implemented** | `ai/phase_segmentation/kinematic.py` |
| 2D joint trigonometry + torso/leg normalization + **Head Stability Index** | **Fully Implemented** | `ai/biomechanics/full_calculator.py` |
| Proximal-to-distal **Kinematic Sequencing** (Foot → Hip → Trunk → Wrist ms lags) | **Fully Implemented** | `ai/biomechanics/kinematic_sequencing.py` |
| 9 deterministic rules + **Continuous Biomechanical Index (0–100)** + **3-Pillar Sub-Scores** | **Fully Implemented** | `configs/technique_rules.v1.json`, `ai/assessment/evaluator.py` |
| **Counterfactual "Idealized You"** minimal deltas + projected score gain | **Fully Implemented** | `ai/assessment/counterfactual.py` |
| **Opponent Tactical Dossier** (deterministic engine + Gemini enrichment) | **Fully Implemented** | `ai/assessment/vulnerability_analyst.py`, `backend/app/services/gemini_feedback_service.py` |
| Numeric-guarded **Gemini 2.5 Flash** coaching + medical/injury ethics sanitizer | **Fully Implemented** | `backend/app/services/gemini_feedback_service.py` |
| Interactive HTML5 Canvas **Pose Player** + **Ghost Overlay DTW Pro Mirror** (5 shots) | **Fully Implemented** | `backend/app/static/pose_player.js`, `data/benchmarks/canonical_kinematic_profiles.json` |
| Rendered H.264 MP4 overlay with **personalized counterfactual ghost** | **Fully Implemented** | `ai/pose_estimation/visualisation.py` |
| **2-page A4 PDF** biomechanical & tactical report download | **Fully Implemented** | `backend/app/services/pdf_report_service.py`, `GET /api/v1/analysis/{id}/report.pdf` |
| **Batch Net Sessions** (1–20 clips, `Semaphore(2)`, squad ranking, CSV export) | **Fully Implemented** | `backend/app/services/batch_manager.py`, `backend/app/api/v1/batch.py`, `batch.html` |
| **Player Roster & Progress** SQLite WAL DB (`players`, `sessions`, `measurements`) + **Coach Notes** | **Fully Implemented** | `backend/app/services/history_service.py`, `backend/app/api/v1/history.py`, `players.html`, `history.html` |
| **Experimental Results & Benchmarks** dashboard (`/experiments`) | **Fully Implemented** | `backend/app/static/experiments.html`, `docs/real_video_benchmark.json` |
| Unified **Light / Dark** multi-page SaaS Web App (6 pages, 7,496+ lines) | **Fully Implemented** | `home.html`, `index.html`, `batch.html`, `players.html`, `experiments.html`, `history.html` |
| Continual grassroots fine-tuning pipeline (`finetune.py` with replay + promotion gate) | **Implemented (Not Yet Run on Grassroots)** | `ai/shot_recognition/finetune.py`; 47 grassroots clips split into `data/raw/grassroots_shots/` |
| React Native CLI **iOS Mobile App** (5 screens, TypeScript) | **Partially Implemented** | `mobile/src/screens/` scaffolded for camera/polling/results; web app is primary verified client |
| Coach-validated technique rules & empirical `technique_score` | **Intentionally Deferred** | All 9 rules flagged `UNVALIDATED_PLACEHOLDER`; contract `technique_score` kept `null` pending coach sign-off |
| Direct ball/bat tracking & true 3D pose reconstruction | **Planned / Out of Scope** | Explicitly disclosed via `PROXY_ESTIMATED_NO_BALL_BAT_TRACKING` and 2D projection notice |
| Distributed queue (Redis + Celery + PostgreSQL) | **Planned (Production Roadmap)** | Current backend uses single-node `InMemoryJobManager` + SQLite WAL |

---

# PART A — Executive Synopsis

## 1. Problem Statement and Motivation

### The Real-World Problem
Modern international cricket boards (BCCI, ECB, CA) invest **tens to hundreds of thousands of dollars** in multi-camera optical motion-capture labs (e.g., Vicon, Hawk-Eye) and dedicated biomechanics analysts. When an international batter develops a subtle flaw—say, straightening the front elbow too early or firing the hands ahead of hip rotation—their staff identifies it within minutes using quantitative kinematics.

**However, over 99.9% of cricketers**—school teams, university squads, district academies, club players, and grassroots trainees—do **not** have access to optical labs or wearable sensor bats. They record net sessions on ordinary smartphones.

### Who Experiences This Problem?
1. **Academy Head Coaches & Performance Analysts** managing 15–30 batters in a single net session who need objective, per-player diagnostics and longitudinal progress tracking.
2. **Developing & Grassroots Batters** who receive vague, subjective verbal feedback (*"keep your head still"*, *"play with a straight bat"*) with no measurable baseline or match-tactical context.

### Why It Is Technically Challenging
Analyzing real-world cricket batting from a single handheld smartphone clip is far harder than running a generic pose demo:
- **Severe Occlusion & Motion Blur:** Batting pads, gloves, and the bat swinging across the body frequently hide knees, ankles, and wrists at the exact moment of impact.
- **Multi-Person Background Clutter:** Nets and turf grounds contain bowlers, umpires, and neighboring batters who can hijack naive pose trackers.
- **Variable Framing & Camera Angles:** Coaches film at varying distances, resolutions, framerates (25–120 FPS), and slightly oblique angles instead of calibrated studio rigs.
- **No Ball or Bat Keypoints:** Standard human pose models stop at the wrists/ankles, so impact timing must be inferred from body kinematics rather than ball-bat collision.
- **LLM Hallucination Risk:** Naive "send video to a multimodal LLM" wrappers routinely invent plausible-sounding joint angles that are completely wrong.

### Shortcomings of Existing Approaches

| Existing Approach | Key Limitation |
|---|---|
| **Optical 3D Labs (Vicon / Hawk-Eye)** | \$50,000+ hardware, specialized studio/stadium setup, inaccessible to academies. |
| **Smart Bat Sensors (e.g., StanceBeam)** | \$150–\$300 per bat; measure only bat speed/angle, **nothing** about lower-body mechanics, head stability, or posture. |
| **Manual 2D Video Tools (Kinovea / Dartfish)** | Require **3–5 minutes of manual clicking per clip** (~100 minutes for a 20-player net session); no automated phase tracking or squad reporting. |
| **Generic Video-LLM Wrappers** | Black-box, slow, costly per API call, and **silently hallucinate joint angles** with no confidence gating or abstention. |

### The Gap CricLens Academy Fills
An **accessible, zero-hardware, scientifically honest, academy-ready** platform that converts standard smartphone footage (individually or in 20-clip batches) into verified biomechanical measurements, timing analysis, minimal corrective targets, tactical opposition scouting, and persistent player progress—in **~1.7 seconds of core ML compute per clip**.

---

## 2. Proposed Solution and Core Concept

### Central Idea
Instead of a slow, black-box end-to-end video model or an ungrounded Vision-Language Model, **CricLens Academy** uses a **decoupled hybrid architecture**:
1. **Deterministic Computer Vision & Deep Learning** extracts verified, uncertainty-aware measurements (shot class, 17 COCO keypoints, 5 phases, joint angles, sequencing lags, head stability).
2. **Mathematical Scoring & Counterfactual Optimization** turns those verified facts into a continuous 0–100 index, 3-pillar coaching sub-scores, and minimal "Idealized You" posture adjustments.
3. **Numeric-Guarded LLM Synthesis (Gemini 2.5 Flash)** translates *only* those verified facts into rich coaching reports and an **Opponent Tactical Dossier**, guarded by a regex verification layer and medical-ethics sanitizer.
4. **Academy SaaS Workflow** wraps the pipeline in bulk net-session batch processing, SQLite-backed player rosters with trend charts, coach notes, interactive Ghost Overlay playback, and downloadable 2-page PDF dossiers.

### One-Minute Opening Pitch (Memorize This)
> *"Good morning, everyone. While international cricket teams spend millions on 3D biomechanics labs, 99.9% of academy and grassroots batters rely on smartphone videos and subjective feedback—and reviewing 20 clips manually takes a coach nearly two hours.*
>
> *To solve this, we built **CricLens Academy**: a markerless AI batting biomechanics and squad intelligence platform that turns any smartphone video into an objective coaching and tactical dossier in **1.7 seconds of core ML compute**—over **100× faster** than manual review.*
>
> *Instead of asking a black-box LLM to guess angles from raw video, CricLens uses a decoupled 7-stage pipeline: a fine-tuned **ResNet-18** shot classifier with **95.2% Top-3 accuracy**, a **batter-locked YOLO11n-Pose** tracker with **One Euro adaptive smoothing** and occlusion recovery, an **adaptive 5-phase state machine**, **proximal-to-distal kinematic sequencing**, a **continuous 0–100 severity-weighted index** with **3-pillar sub-scores**, and **counterfactual 'Idealized You' adjustments** showing the exact minimal change needed to improve.*
>
> *On top of verified telemetry, **Google Gemini 2.5 Flash**—protected by an automated **Numeric Hallucination Guard** and **ethics sanitizer**—generates detailed coaching feedback and our signature **Opponent Tactical Dossier** explaining how opposing bowlers would exploit detected flaws. Everything is delivered through a unified **Light/Dark Academy SaaS web platform** supporting 20-clip batch net sessions, persistent SQLite player progress tracking, live Ghost Overlay playback, and downloadable PDF reports."*

---

# PART B — Technical Deep Dive

## 3. System Architecture (Whiteboard Diagram)

```text
+----------------------------------------------------------------------------------+
|                    CLIENT LAYER (Unified Light/Dark SaaS Web UI)                 |
|  Home (/)  |  Clip Lab (/lab)  |  Batch Nets (/batch)  |  Players (/players)     |
|            |  Experiments (/experiments)  |  History (/history)                  |
|  * HTML5 Canvas Pose Player + Ghost DTW Mirror (60 FPS synced)                   |
|  * Chart.js Longitudinal Trends & Benchmarks (bundled offline, zero CDN needed)  |
|  * Mobile Companion Scaffold: React Native CLI iOS (5 screens, partial)          |
+----------------------------------------+-----------------------------------------+
                                         | REST API (JSON / Multipart / Byte-Range)
                                         v
+----------------------------------------------------------------------------------+
|                 BACKEND GATEWAY & ORCHESTRATION (FastAPI / Uvicorn)              |
|  Middleware: Rate Limiter (30 req/min) | CORS | Optional X-API-Key | Consent     |
|  Routers (/api/v1): /health | /manifest | /analysis | /batch | /history | /exp   |
|  Job Manager: InMemoryJobManager (TTL + eviction) | BatchManager (Semaphore(2))  |
|  Services: VideoValidator | PDF Report Generator | HistoryService (SQLite WAL)   |
+----------------------------------------+-----------------------------------------+
                                         | Async Worker Threads (ai_registry cache)
                                         v
+----------------------------------------------------------------------------------+
|             DECOUPLED AI & BIOMECHANICS PIPELINE (ai/ — ZERO LLM DEPS)           |
|                                                                                  |
|  [1] Shot Recognition     --> Frame-CNN (ResNet-18, 16 frames) + Abstain (<0.55) |
|  [2] Pose Estimation      --> YOLO11n-Pose (COCO-17) + Batter-Lock Tracker       |
|                               + Gap Interpolation (<=3f) + One Euro Filter       |
|                               + Quality Control & Camera Obliqueness Estimate    |
|  [3] Phase Segmentation   --> Adaptive 5-Phase Velocity State Machine            |
|                               (Stance -> Backlift -> Stride -> Execution -> FT)  |
|  [4] 2D Biomechanics      --> Vector Trigonometry + Torso/Leg Normalization      |
|                               + Head Stability Index (detrended RMS)             |
|  [5] Kinematic Sequencing --> Foot -> Hip -> Trunk -> Wrist peak timing lags(ms) |
|  [6] Assessment Engine    --> 9 Rules + Selective Abstention + Height Calib.     |
|                               + Continuous Bio Index (0-100) + 3-Pillar Scores   |
|  [7] Counterfactuals      --> Minimal delta* to safe band + projected +pts gain  |
|  [8] Tactical Engine      --> Deterministic Vulnerability & Dismissal Matrix     |
+--------------------+--------------------------------------+----------------------+
                     |                                      |
                     v                                      v
+-----------------------------------+    +-----------------------------------------+
|   GUARDED LLM LAYER (Server-Only) |    |     PERSISTENCE & ARTIFACT STORAGE      |
|  Gemini 2.5 Flash (JSON mode)     |    |  * SQLite WAL (data/criclens_history.db)|
|  * Numeric Hallucination Guard    |    |    Tables: players, sessions,           |
|  * Medical/Injury Ethics Sanitizer|    |            measurements, sync_failures  |
|  * Deterministic Rules Fallback   |    |  * data/batches/<batch_id>.json         |
|  * Enriches Coaching + Scouting   |    |  * data/results/<job_id>/ (source.mp4,  |
+-----------------------------------+    |    overlay.mp4, result.json, TTL sweep) |
                                         +-----------------------------------------+
```

### Key Architectural Boundary: Zero LLM Coupling in `ai/`
One of the cleanest engineering decisions in the repository is strict separation:
- **`ai/`** is a **pure computer-vision and biomechanics library** with **zero dependency on Google Gemini**. It can be tested, benchmarked, and run offline deterministically.
- **`backend/`** orchestrates jobs, enforces privacy/rate limits, renders MP4/PDF artifacts, manages SQLite persistence, and handles server-side Gemini calls.
- **`contracts/`** holds **9 versioned JSON Schemas** (`video`, `shot_result`, `pose_result`, `phase_segmentation`, `biomechanics`, `assessment`, `feedback`, `session`, `history_list`) verified by automated contract tests so modules cannot silently drift out of sync.

---

## 4. End-to-End Execution Pipeline (Stage by Stage)

| Stage | Input | Processing & Tech | Output | Where It Goes Next | Why It Is Necessary |
|---|---|---|---|---|---|
| **0. Ingestion & Validation** | Uploaded MP4/MOV + player metadata + consent flag | `VideoValidator`: MIME check, streaming 100 MB cap, OpenCV duration probe (`0.8s–15.0s`), sandboxed temp file (`temp_video_file`) | Validated local temp path + job UUID (`QUEUED`) | `PipelineOrchestrator` | Prevents malformed/oversized files from crashing ML inference or leaking disk space. |
| **1. Shot Recognition** | Decoded video frames | `TorchShotRecognitionService`: uniform 16-frame sampling → ResNet-18 Frame-CNN → mean logits → softmax → `shot_manifest.json` confidence gate (`0.55`) | `shot_result` (`RECOGNIZED` or `ABSTAIN`, top-3 probabilities) | Assessment engine & UI banner | Rules depend on shot type (e.g., Sweep trunk lean differs from Cover Drive). Abstaining stops wrong-rule evaluation. |
| **2. Pose Estimation & Tracking** | Raw video frames | `YoloPoseEstimationService`: YOLO11n-Pose (`COCO-17`) → `BatsmanTracker` (IoU + scale similarity + 4-frame coasting) → linear gap fill (`≤3` frames) → **One Euro** adaptive smoothing → camera obliqueness + quality control | `pose_result` (`frames`, `quality`, `camera_obliqueness`, `interpolated_keypoints`) | Phase segmenter, Biomechanics, Overlay renderer | Raw pose detectors jitter in stance, drop frames during impact blur, and jump to background players. |
| **3. 5-Phase Segmentation** | Smoothed `COCO-17` keypoints | `KinematicPhaseSegmentationService`: tracking discontinuity split → torso-normalized wrist+hip speed → peak execution proxy → wrist-elevation apex (hip-accel fallback) → non-overlapping validation | `phase_segmentation` (5 intervals with `phase_valid` flags + `PROXY_ESTIMATED` status) | Biomechanics calculator & UI timeline | Static averages across a whole clip smear stance, stride, and follow-through together. |
| **4. 2D Biomechanics & Head Stability** | `pose_result` + `phase_segmentation` + handedness | `FullBiomechanicsCalculator`: vectorized dot-product angles, torso/leg-normalized offsets, **Head Stability Index** (detrended nose RMS) | `biomechanics` (per-phase medians + per-frame features + confidence) | Assessment evaluator & Pose Player | Converts pixel coordinates into scale-invariant, zoom-invariant biomechanical metrics. |
| **5. Kinematic Sequencing** | `pose_result` + analysed frame range | `compute_kinematic_sequencing`: peak velocity timestamps for Front Ankle → Hip → Trunk → Wrist | Pattern (`IDEAL_PROXIMAL_TO_DISTAL`, `EARLY_HANDS`, `DISCONNECTED_TIMING`, `PARTIAL_SEQUENCE`) + ms lags | Payload, UI timeline, PDF | Catches timing errors invisible in static impact-frame screenshots. |
| **6. Assessment, Index & Counterfactuals** | `shot_result` + `biomechanics` + `player_height_cm` | `AssessmentEvaluator` (9 rules, selective abstention, anthropometric calibration, continuous 0–100 index, 3-pillar scores) + `compute_counterfactuals` | `assessment` + `counterfactuals` (minimal δ*, projected +pts gain) | Feedback service, Vulnerability analyst, UI, PDF | Turns raw angles into prioritized, margin-sensitive, height-calibrated coaching decisions. |
| **7. Overlay Rendering** | Original video + pose + phases + biomechanics | `render_overlay` (OpenCV + `ffmpeg` H.264 `yuv420p` `+faststart`) with skeleton, angles, and **personalized counterfactual ghost** | `data/results/<id>/overlay.mp4` | `/api/v1/analysis/{id}/overlay` | Provides downloadable, iOS-playable visual evidence with corrected posture ghost. |
| **8. Vulnerability & Guarded LLM** | Verified `assessment` JSON + `shot_result` | Deterministic `_VULNERABILITY_MAP` → `GeminiFeedbackService` (`gemini-2.5-flash`, JSON mode) → regex **Numeric Guard** → **Ethics Sanitizer** → deterministic fallback on failure | `feedback` + enriched `vulnerability_report` | Final payload, UI, PDF | Generates rich human coaching and opponent scouting *without* risking hallucinated angles or medical claims. |
| **9. Persistence & Presentation** | Final analysis JSON | `HistoryService.save_session()` (SQLite WAL upsert to `players`, `sessions`, `measurements`) + JSON/source video retention (TTL sweep) | Stored history + interactive UI + CSV/PDF exports | `/lab`, `/batch`, `/players`, `/history`, `/report.pdf` | Enables multi-session tracking, squad comparison, and permanent coach notes. |

### Error Handling & Graceful Degradation
- **Corrupt / Short / Oversized Video:** Rejected cleanly with HTTP `413` / `422` or job status `FAILED` (`INVALID_VIDEO`).
- **Low Pose Quality / Failed Segmentation:** Metrics are invalidated rather than scored on noise; downstream rules emit `INSUFFICIENT_DATA` with explicit reasons.
- **Gemini Timeout / Missing Key / Numeric Guard Rejection:** Automatically falls back to `DETERMINISTIC_RULE_FALLBACK` (declared transparently in `feedback_mode`).
- **SQLite Write Failure:** Logged in `history_sync_failures` table; never blocks the user's analysis response.
- **Non-Fatal Optional Stages:** Overlay render, kinematic sequencing, counterfactuals, and vulnerability scouting are all wrapped so a failure in one never crashes the core analysis pipeline.

---

## 5. Technical Stack and Engineering Decisions

### Frontend
| Technology | Where Used | Why Selected Over Alternatives | Trade-offs / Limitations |
|---|---|---|---|
| **Semantic HTML5 + Vanilla JS + CSS Custom Properties (`color-scheme`, `light-dark()`)** | All 6 web pages (`home`, `lab`, `batch`, `players`, `experiments`, `history`) | Zero build step, instant serving directly from FastAPI, ultra-fast load times, zero Node toolchain fragility in academic demo environments. | Larger single-file templates (`index.html` ~2,300 lines); less component reuse than React/Next.js for a large team. |
| **HTML5 Canvas (`pose_player.js`)** | Interactive synchronized video + skeleton + Ghost Overlay DTW player | 60 FPS client-side rendering synced to HTTP byte-range video streaming without waiting for server-side re-encoding. | Requires careful aspect-ratio letterboxing math (verified by 13 JS unit tests). |
| **Chart.js (bundled locally in `vendor/`)** | `/players` progress curves, `/history` trends, `/experiments` benchmarks | **Zero CDN dependency** — works completely offline during live reviews or venue demos with flaky Wi-Fi. | Limited to 2D standard chart types. |
| **React Native CLI (TypeScript)** | `mobile/` (iOS companion scaffold) | Native camera access and 60/120 FPS capture APIs; shares frozen JSON contract types. | Partially implemented; requires macOS Xcode build pipeline to run on physical device. |

### Backend & Storage
| Technology | Where Used | Why Selected Over Alternatives | Trade-offs / Limitations |
|---|---|---|---|
| **FastAPI + Uvicorn (Python 3.12)** | REST gateway, async orchestration, static hosting, OpenAPI docs (`/docs`) | Native async support, automatic Pydantic v2 validation, seamless integration with PyTorch/YOLO/OpenCV in the same process. | Single-process GIL considerations mitigated by `asyncio.to_thread` + bounded `Semaphore(2)`. |
| **Pydantic v2 (`pydantic-settings`)** | Configuration, request validation, schema mirroring | Strict typing, automatic `.env` loading with secret isolation, zero silent misconfiguration. | Requires keeping Pydantic models aligned with `contracts/*.schema.json`. |
| **SQLite with WAL Mode** | `data/criclens_history.db` (`players`, `sessions`, `measurements`) | Zero external DB server setup; WAL mode allows concurrent coach reads during batch writes; full relational integrity with foreign keys. | Single-node storage; would migrate to PostgreSQL for multi-instance cloud deployment. |
| **In-Memory Job Manager + Disk Artifacts** | `job_manager.py`, `data/results/`, `data/batches/` | Fast status polling during development and demos without running Redis/Celery infrastructure. | Active in-memory job states clear on restart (completed results persist on disk & SQLite). |
| **Matplotlib `Agg` + `PdfPages`** | `pdf_report_service.py` (`/report.pdf`) | Pure-Python vector PDF generation with zero system binaries (no WeasyPrint/Chromium GTK dependencies needed). | Manual coordinate layout is less flexible than HTML-to-PDF engines. |

### AI/ML, Vision & Algorithms
| Technology | Where Used | Why Selected Over Alternatives | Trade-offs / Limitations |
|---|---|---|---|
| **ResNet-18 Frame-CNN (PyTorch)** | Shot recognition (10 CricShot10 classes) | Beat CNN-LSTM on validation Macro-F1 (`0.722` vs `0.711`) and test accuracy (`76.3%` vs `71.5%`) with fewer parameters (`11.2M` vs `13.8M`); uniform 16-frame pooling avoids slow 3D-CNNs. | Weaker on visually ambiguous back-foot cuts (`square_cut` F1 `0.378`). |
| **Ultralytics YOLO11n-Pose (`COCO-17`)** | Keypoint extraction | Single-pass nano model (`2.87M` params, `7.5 GFLOPs`) runs ~3–4× faster than two-stage detector+HRNet pipelines while maintaining solid landmark accuracy. | Stops at wrists/ankles (no bat/ball/toe keypoints); 2D image-plane only. |
| **One Euro Adaptive Filter** | `ai/pose_estimation/smoothing.py` | Dynamically adapts cutoff frequency to joint speed: eliminates stance jitter while keeping zero lag on fast impact swings (unlike fixed moving-average filters). | Requires tuned `min_cutoff` / `beta` parameters; freezes low-confidence points. |
| **OpenCV + `ffmpeg` (`libx264`)** | Video probing, frame reading, H.264 overlay export | `yuv420p` + `+faststart` guarantees instant browser & iOS Safari playback and seeking. | Overlay transcoding adds latency if enabled on long clips. |
| **Google Gemini 2.5 Flash (`google-genai`)** | Coaching narrative & Opponent Tactical Dossier | Fast structured JSON output (~0.5–2s), low token cost, strong domain language fluency—used *strictly* for verified-fact synthesis, never vision guessing. | Requires API key & network; guarded against hallucination by regex numeric guard. |

---

# PART C — Novelty and Innovation (Highest Priority)

> **Honesty Principle:** Using ResNet-18, YOLO11n-Pose, or Gemini API alone is **not** novelty. Our novelty lies in **how these components are engineered into domain-specific algorithms, safety mechanisms, and an integrated academy coaching workflow**.

### A. Core Technical Contributions (Engineered Directly in This Project)
1. **Confidence-Gated Batter-Locked Tracking + One Euro + Gap Interpolation:** Combines scale-consistent box association (`IoU + 0.25·sim(Area) - 1.2·d_norm + 0.1·conf`), 4-frame occlusion coasting, linear motion-blur interpolation (`≤3` frames), and adaptive One Euro filtering—raising real-video pose usability from **`25%` → `100%`** on the 18-clip benchmark.
2. **Continuous Severity-Weighted Biomechanical Index + 3-Pillar Breakdown + Anthropometric Calibration:** Smooth exponential scoring weighted by phase criticality (`SHOT_EXECUTION 1.35×`, `STRIDE 1.20×`) and joint confidence, paired with `Head & Balance / Lower Body Drive / Swing & Timing` sub-scores and `player_height_cm` calibration.
3. **Proximal-to-Distal Kinematic Sequencing + Head Stability Index:** Quantifies millisecond kinetic-chain peak lags (`Front Foot → Hip → Trunk → Wrists`) to detect `EARLY_HANDS` / `DISCONNECTED_TIMING`, plus detrended vertical nose RMS across `STRIDE → SHOT_EXECUTION`.
4. **Counterfactual "Idealized You" Engine & Personalized Ghost Skeleton:** Computes minimal perturbations (`δ*`) into the safe target band, ranks fixes by projected `+pts` gain, and renders a personalized dashed ghost (preserving the batter's own limb lengths and ankle anchor) directly onto the exported video overlay.
5. **Dual-Layer LLM Safety (Regex Numeric Guard + Medical Ethics Sanitizer):** Mathematically rejects any Gemini output containing a number not present in the verified CV facts and sanitizes forbidden medical/injury terms, with zero-crash fallback to deterministic coaching.

### B. Architectural Novelty
- **Zero-Trust Decoupled Pipeline with Frozen Contracts:** `ai/` has zero dependency on Gemini; all module boundaries are governed by 9 versioned JSON Schemas in `contracts/`.
- **Selective Abstention as a First-Class Output:** Both shot recognition (`conf < 0.55 → ABSTAIN`) and individual rule evaluation (`conf < 0.50 → INSUFFICIENT_DATA`) refuse to guess and attach human-readable **reliability attribution**.

### C. Application-Level Innovation
- **The "Anti-Coaching" Paradigm (Opponent Tactical Dossier):** Every conventional app tells a batter *"what you did wrong."* CricLens also answers *"how will an opposition bowling attack exploit this flaw to dismiss you?"*—mapping biomechanical deviations to dismissal vectors, bowler archetypes, a 6-ball over trap sequence, a pitch-condition matrix, and a counter-punch plan.
- **Academy-First SaaS Workflow:** Unifies bulk net-session processing (`Batch Nets`, up to 20 clips + CSV + squad ranking), single-clip deep inspection (`Clip Lab`), persistent player history (`Players` + coach notes), PDF export, and a live empirical evaluation dashboard (`Experiments`) inside one zero-hardware web app.

### D. Claims You MUST Avoid in Front of the Jury
- ❌ **Do NOT claim:** *"We invented YOLO / ResNet / Gemini / One Euro Filter."* → Instead say *"We adapted and integrated them into a domain-specific biomechanics pipeline."*
- ❌ **Do NOT claim:** *"Our system measures true 3D biomechanics or exact ball-bat impact."* → Clearly disclose 2D image-plane projection and kinematic proxy impact detection.
- ❌ **Do NOT claim:** *"Our technique angle thresholds are clinically or ICC-certified."* → State clearly they are `UNVALIDATED_PLACEHOLDER` ranges pending accredited coach review.
- ❌ **Do NOT claim:** *"Our model generalizes equally to all unseen grassroots players."* → State clearly that CricShot10 lacks player IDs, so splits used near-duplicate cluster hold-outs, and grassroots fine-tuning (`finetune.py`) is built and ready for the newly split 47 clips.

---

# PART D — Technical Depth & Algorithms Explained

### 1. Shot Recognition (`Frame-CNN ResNet-18` + Transfer Learning)
- **Dataset (`docs/dataset_inspection_report.md`):** CricShot10 (`rokmr/cricket-shot`, Apache 2.0) — **1,750 videos** (`175/class` across 10 balanced shots: `cover`, `defense`, `flick`, `hook`, `late_cut`, `lofted`, `pull`, `square_cut`, `straight`, `sweep`), `1,738` at `1280×720`.
- **Leakage Detection & Mitigation:** Dataset inspection caught **26 near-duplicate clusters (52 videos)**, including **10 clusters spanning official train/val/test splits**. Our training pipeline re-split by near-duplicate cluster (`121 train / 27 val / 27 test` per class = **270 test clips**).
- **Augmentations:** 50% horizontal flip (synthesizes left-handed batters from right-handed footage), brightness/contrast jitter (`0.75–1.25`), random spatial crop (`80–100%`), and random temporal sampling per epoch.
- **Model Selection:** Frame-CNN (`0.722` val macro-F1, `0.749` test macro-F1, **`76.3%` test accuracy**, **`95.2%` Top-3 accuracy**) outperformed CNN-LSTM (`0.711` val macro-F1, `71.5%` test accuracy, `92.6%` Top-3) and was promoted.
- **Continual Fine-Tuning Pipeline (`finetune.py`):** Uses player-grouped `30%` hold-out (`club_test`), **3× experience replay** from original training data to prevent catastrophic forgetting, low learning rate (`5e-5`), label smoothing (`0.05`), and an **automated zero-regression promotion gate** (`max_regression = 0.02`).

### 2. Adaptive Noise Filtering (One Euro Filter)
- Computes smoothed keypoint velocity `dx_hat` each frame and sets cutoff frequency `f_c = min_cutoff + beta · ||dx_hat||`.
- **Why ideal for cricket:** During `STANCE` (low speed), `f_c` is low → heavy jitter suppression. During `SHOT_EXECUTION` (explosive bat speed), `f_c` rises → preserves true peak velocity and exact frame timing. Below confidence `0.30`, the filter freezes rather than chasing bad detections.

### 3. Multi-Cue 5-Phase Segmentation
- Normalizes combined wrist + hip displacement speed by **robust median torso height** (`H_torso`), making it invariant to camera zoom and player height.
- Finds global speed peak (`SHOT_EXECUTION` proxy window `±0.12s`), computes noise-floor-aware onset (`p25 + 1.5σ`, capped at `0.60 × peak`), and splits `BACKLIFT` vs `STRIDE` at the wrist-elevation apex—with a **hip-speed inflection fallback** when backlift is subtle.
- Strict invariant validator (`validate_phase_ordering`) ensures phases are ordered and non-overlapping; unresolvable phases emit `phase_valid: false` instead of fabricated boundaries.

### 4. Continuous Severity-Weighted Scoring & Counterfactual Optimization
- Inside `[lo, hi]`: `rule_score = 100 − 14 · (dist_from_center / half_width)^1.6` (ranges `86–100`).
- Outside `[lo, hi]`: `rule_score = max(15, 85 · exp(−1.55 · |dev| / band_width))` — smooth, differentiable sensitivity to severity.
- Weighted overall index uses `phase_criticality × max(0.5, keypoint_confidence)`.
- **Counterfactuals:** Sets each `WARN`/`FAIL` rule to `5%` inside the nearest safe boundary (`target = lo + 0.05W` or `hi − 0.05W`), re-evaluates the index, and sorts interventions by highest projected `+pts` gain.

### 5. Dual-Layer Guarded Gemini Integration
- **Prompt Design:** Supplies strict JSON `VERIFIED FACTS` + target JSON schema (`summary`, `biomechanical_deep_dive`, `strengths`, `areas_for_improvement`, `phase_recommendations`, `match_application`, `drills`, `confidence_and_limitations`).
- **Numeric Guard:** Regex extracts every numeric literal from Gemini's JSON response and verifies it against the set of allowed numbers present in `VERIFIED FACTS`. Any ungrounded number triggers immediate rejection + deterministic fallback.
- **Ethics Sanitizer:** Scans all generated strings against forbidden medical terms (`injury`, `tear`, `damage`, `pathology`, `strain`, `medical`, `clinical`, `doctor`, `diagnosis`).

---

## 6. Implementation Journey & Engineering Challenges (Evidence from `git log`)

Based on the actual commit sequence (`e812674` → `40c09fd`):

1. **Dataset Leakage & Honest Evaluation (`4ac54eb`, `b52c7f4`, `7637315`):** Inspection discovered 10 near-duplicate clusters leaking across CricShot10's official splits. Rebuilt splits by cluster hash and pinned hash-verified model checkpoints (`weights_manifest.json`) to prevent silent auto-downloads.
2. **Real-Video Fragility (`6ca9889`):** On real demo clips, the initial strict tracker and rigid phase thresholds produced only **25% usable pose** and **50% valid segmentation** (with `0%` end-to-end assessed clips). Diagnosed and resolved via scale-consistent batter locking, occlusion coasting, gap interpolation, relaxed adaptive peak/onset floors, and lowering `MIN_DURATION_SECONDS` from `1.5s` to `0.8s` for short real batting clips.
3. **LLM Hallucination Risk & Fallback Resilience (`72272fb`, `09b9a31`):** During real batch testing, Gemini occasionally invented plausible numeric percentages (e.g., `91.4`, `61.7`) not present in CV facts. The automated Numeric Guard caught and rejected them cleanly, proving the value of deterministic fallback and prompting explicit qualitative drill wording instructions.
4. **Cross-Platform Playback & Auto-Scaling (`be3e4ba`, `72272fb`):** Handled varying smartphone aspect ratios (landscape & portrait) and added HTTP Byte-Range streaming (`206 Partial Content`) + H.264 `yuv420p` transcoding so videos seek instantaneously on desktop and iOS Safari.
5. **Lossless Integration of CCVR Features (`40c09fd`):** Merged One Euro adaptive filtering, Head Stability Index, 3-pillar sub-scores, personalized counterfactual ghost overlay, medical ethics sanitizer, and persistent coach notes without breaking any of the existing 149 tests or frozen schemas (expanding test coverage to **156 passed**).

---

## 7. Results, Benchmarks & Demonstration Plan

### Measured Quantitative Results (Distinguishing Measured vs. Estimated)

#### A. Shot Classifier (Measured — CricShot10 Grouped Hold-Out, 270 Test Clips)
| Model | Val Macro-F1 | Test Accuracy | Test Macro-F1 | Test Top-3 Acc | Best Epoch |
|---|---:|---:|---:|---:|---:|
| **Frame-CNN (ResNet-18) — Selected** | **0.722** | **76.3%** | **0.749** | **95.2%** | 12 |
| CNN-LSTM (ResNet-18 + LSTM) | 0.711 | 71.5% | 0.710 | 92.6% | 10 |

- **Strongest classes (F1):** Straight Drive (`0.929`), Defensive (`0.909`), Sweep (`0.836`), Lofted Drive (`0.793`), Hook (`0.786`), Cover Drive (`0.762`).
- **Weakest class (F1):** Square Cut (`0.378`) — visually close to Late Cut (`0.733`) from broadcast angles.

#### B. Real-Video Pipeline Ablation (Measured — 18 Real Clips on Apple M5, 16 GB RAM)
| Metric | Baseline v1 | CricLens Academy v2 | Gain |
|---|---:|---:|---:|
| Usable Pose Rate | `25.0%` | **`100.0%`** (18/18) | **+75.0 pp** |
| Valid Phase Segmentation Rate | `50.0%` | **`94.4%`** (17/18) | **+44.4 pp** |
| End-to-End Assessed Real Clips | `0.0%` | **`88.9%`** (16/18) | **+88.9 pp** |
| Avg Valid Phases / Clip | `1.13 / 5` | **`2.72 / 5`** | **+140.7%** |
| Avg Core ML Latency / Clip | — | **`1.70 s`** (1,696.5 ms) | — |

#### C. Speedup Comparison (CricLens Core = Measured; Manual/3D-CNN Baselines = Estimated Reference)
| Workflow | Time / Clip | 20-Clip Squad Session | Speedup vs Manual |
|---|---:|---:|---:|
| Manual Coach Frame-by-Frame Review *(estimated)* | ~300 s | ~100 min | `1.0×` |
| Semi-Manual 2D Tool (Kinovea/Dartfish) *(estimated)* | ~180 s | ~60 min | `1.7×` |
| Heavyweight 3D-CNN + Multi-Pass Pose *(estimated)* | ~9.5 s | ~3.2 min | `31.6×` |
| **CricLens v2 (Core CV + Kinematics)** *(measured)* | **1.70 s** | **~34 s** | **`176.5×`** |
| **CricLens v2 (+ Gemini Coaching & Dossier)** *(measured)* | **2.84 s** | **~57 s** | **`105.6×`** |

#### D. Automated Test Verification (Measured)
- **Pytest Suite:** **156 passed, 1 skipped, 0 failed** (covers AI math, schema contracts, YOLO/ResNet smoke tests, APIs, batch, player progress, PDF export, One Euro, Head Stability, ethics sanitizer, coach notes).
- **JavaScript Unit Tests:** `test_results_view.js`, `test_history_view.js` (**8/8**), `test_pose_player.js` (**13/13**) — **all passed**.

### Recommended 8-Minute Live Demo Sequence
1. **Home (`/`, 1 min):** Show Light/Dark toggle, live Academy telemetry tiles, and 4 instant CCVR Real demos.
2. **Batch Nets (`/batch`, 2 min):** Click **Load 4-Player Demo Squad** → **Analyze Squad Session** → show live queue, squad average index, top performer, priority coaching focus, and CSV export.
3. **Clip Lab (`/lab`, 3 min):** Click **Open Lab →** on Aarav Sharma's Cover Drive → walk through Shot Banner, Bio Index + **Download PDF**, **3-Pillar Breakdown + Head Stability RMS**, live **Pose Player + Ghost Overlay**, **Kinematic Sequencing**, **Counterfactual Fix-It**, **Coach Notes**, **Gemini Feedback**, and **Opponent Tactical Dossier**.
4. **Players (`/players`, 1 min):** Click Aarav Sharma → show auto-persisted history, progress chart, and rule consistency breakdown.
5. **Experiments (`/experiments`, 1 min):** Show Architecture Comparison, Real-Video Ablation, switchable Confusion Matrix (`Frame-CNN` vs `CNN-LSTM`), Latency Doughnut, Speedup Chart, and filterable 18-clip table.

---

## 8. Limitations, Scalability and Future Scope

### Current Limitations
- **2D Single-Camera Geometry:** Cannot capture 3D axial torso rotation, bat-face azimuth, or severe out-of-plane swing paths.
- **No Direct Bat/Ball Tracking:** `SHOT_EXECUTION` is a peak-wrist-velocity proxy (`PROXY_ESTIMATED_NO_BALL_BAT_TRACKING`).
- **Dataset Domain Gap & Missing Player IDs:** CricShot10 lacks player IDs and skews toward broadcast angles (`cover_drive` vs `straight_drive` confusion on side-on grassroots turf).
- **Unvalidated Rule Thresholds:** All 9 rules in `technique_rules.v1.json` are `UNVALIDATED_PLACEHOLDER` ranges awaiting coach validation.
- **Single-Node Runtime:** `InMemoryJobManager` and SQLite are process/host-local.

### Production Scalability Roadmap
1. **Async Task Queue & Database:** Replace `InMemoryJobManager` with **Redis + Celery** workers and migrate SQLite to **PostgreSQL** with object storage (S3/GCS) for retained videos and overlays.
2. **GPU Inference & Model Export:** Export YOLO11n-Pose and ResNet-18 to **ONNX / TensorRT** for sub-300 ms per-clip inference at scale.
3. **Grassroots Fine-Tuning & Bat-Axis Head:** Run `finetune.py` on the newly split **47 grassroots clips**, add a lightweight bat-shaft/tip detector (backlift & bat-face angle), and validate thresholds via two-coach Cohen's Kappa review.
4. **3D Monocular Lifting:** Integrate lightweight 2D-to-3D lifting to make joint angles invariant to `15°–35°` off-axis smartphone placement.
5. **Complete iOS Client:** Finish wiring the React Native CLI camera capture flow to the live backend for on-field 120 FPS academy use.

---

# PART D — Jury-Oriented Presentation Flow (13 Sections)

| # | Section | What to Communicate & Key Emphasis | Transition to Next Section | Visual / Screen |
|---|---|---|---|---|
| 1 | **Title & Introduction** | CricLens Academy: markerless AI batting biomechanics & squad SaaS; 1-min pitch. | "To appreciate why we designed it this way, let's look at the gap in cricket coaching today." | Home (`/`) |
| 2 | **Problem Statement** | 99.9% of players lack optical labs; 20-clip review takes ~100 min manually. | "And existing software or wearable tools leave specific technical gaps." | Problem slide |
| 3 | **Motivation & Limitations** | Optical labs cost \$50k+, bat sensors miss body mechanics, Video-LLMs hallucinate. | "That motivated us to build a zero-hardware, trustworthy alternative." | Comparison table |
| 4 | **Proposed Solution** | Decoupled hybrid pipeline: verified CV + continuous scoring + guarded LLM + SaaS UI. | "Let's look at how these components connect architecturally." | Solution overview |
| 5 | **System Architecture** | Client layer, FastAPI gateway, pure `ai/` library (no Gemini), guarded LLM, SQLite WAL. | "Now let's trace a single video clip end to end through this architecture." | Whiteboard diagram |
| 6 | **End-to-End Pipeline** | 9 stages from validation → shot → pose/tracking → phases → angles → sequencing → counterfactuals → overlay → PDF/LLM. | "Every stage uses specific technologies chosen for concrete engineering trade-offs." | Numbered pipeline |
| 7 | **Tech Stack & Decisions** | ResNet-18 vs CNN-LSTM, YOLO11n-Pose vs 2-stage, One Euro vs moving avg, SQLite WAL vs Postgres, local Chart.js. | "Let's zoom in on the core algorithms powering the analysis." | Stack matrix |
| 8 | **Algorithms & AI/ML** | Transfer learning, One Euro, torso normalization, exponential scoring, counterfactual δ*, numeric guard. | "What makes this combination genuinely novel rather than just wiring APIs?" | Formula cards (`/experiments`) |
| 9 | **Novelty & Contributions** | Counterfactual ghost, kinematic sequencing, selective abstention, Opponent Tactical Dossier, academy batch SaaS. | "Let's see the numbers and watch it work live." | Novelty table |
| 10 | **Results & Live Demo** | 95.2% Top-3, 100% pose rate, 94.4% seg, 1.70s latency, 176.5× speedup; run Batch → Lab → Players → Experiments. | "Getting from 25% to 100% real-video usability wasn't smooth—here's what we overcame." | Live app |
| 11 | **Challenges & Problem-Solving** | Dataset leakage, pad occlusion, short clips, Gemini numeric hallucinations, cross-browser video seek. | "Being rigorous also means being honest about what the system cannot do yet." | Ablation chart |
| 12 | **Limitations & Future Scope** | 2D limits, proxy contact, unvalidated rules, single-node state → Redis/Postgres/TensorRT/bat tracking. | "Let's summarize what CricLens Academy delivers." | Roadmap slide |
| 13 | **Conclusion** | Accessible, fast, honest, academy-ready biomechanics & tactical intelligence; invite questions. | Open Q&A | Closing slide |

---

# PART E — External Evaluator / Jury Q&A (30 Questions)

### Problem & Motivation
1. **Why focus on cricket batting biomechanics rather than outcome tracking (ball speed/trajectory)?**
   - *Answer:* Ball tracking tells you *where* the ball went after the mistake happened. Biomechanics tells you *why* (early hands, collapsed front knee, unstable head) so a coach can fix the root cause before the next match. *Follow-up:* Can you add ball tracking later? Yes, as a separate detector for true impact timestamps.
2. **Who is your primary user—the batter or the coach?**
   - *Answer:* The **academy head coach / analyst** managing a squad across net sessions, with shareable single-clip Lab views and PDF reports for individual batters. *Follow-up:* How does the UI reflect that? Batch Nets, squad ranking, CSV export, persistent player roster, and coach notes.
3. **Why build a software-only solution instead of using IMU wearable sensors?**
   - *Answer:* Wearables require hardware per player/bat, need calibration, and miss lower-body posture. Smartphone video has zero marginal hardware cost and works immediately in grassroots academies.

### Architecture & Design
4. **Why separate `ai/` completely from Gemini (`backend/`)?**
   - *Answer:* Reliability, testability, and zero hallucination coupling. `ai/` is deterministic, works fully offline, and can be unit-tested without API keys or network calls.
5. **Why use frozen JSON schemas in `contracts/`?**
   - *Answer:* They act as strict interface contracts between ML, backend, web, and mobile clients. Contract tests catch breaking payload drift immediately.
6. **What happens if Gemini goes down, times out, or hits a rate limit?**
   - *Answer:* `GeminiFeedbackService` catches any exception/timeout and switches cleanly to `DETERMINISTIC_RULE_FALLBACK`, declaring that mode transparently in the response and PDF.
7. **Why `InMemoryJobManager` instead of Celery/Redis right now?**
   - *Answer:* Appropriate scope for a single-node internship prototype with zero external broker overhead. Completed results persist to disk and SQLite WAL; migration to Redis+Celery+PostgreSQL is documented.
8. **How does the video player seek smoothly frame-by-frame without re-downloading?**
   - *Answer:* The backend serves retained `source.mp4` with HTTP Byte-Range streaming (`206 Partial Content`), and the HTML5 Canvas overlays live keypoints at 60 FPS using binary search on timestamps.

### Technology Selection
9. **Why ResNet-18 Frame-CNN instead of CNN-LSTM or a 3D-CNN?**
   - *Answer:* On our CricShot10 grouped hold-out split, Frame-CNN beat CNN-LSTM on both validation Macro-F1 (`0.722` vs `0.711`) and test accuracy (`76.3%` vs `71.5%`) with fewer parameters (`11.2M` vs `13.8M`) and runs in ~340 ms on 16 frames vs several seconds for 3D-CNNs.
10. **Why YOLO11n-Pose instead of MediaPipe or HRNet/RTMPose?**
    - *Answer:* Single-pass nano detector+keypoint model (`2.87M` params, `7.5 GFLOPs`) handles multi-person net scenes cleanly with our batter-locked tracker and runs fast on laptop hardware. MediaPipe gives 3D/foot landmarks (we inspected it in CCVR) and is great for single-person side-on clips, while HRNet is slower two-stage.
11. **Why One Euro Filter instead of a moving average or Savitzky-Golay filter?**
    - *Answer:* Fixed-window filters either leave stance jitter or smear fast bat swings. One Euro adapts cutoff frequency to velocity—heavy smoothing when still, low lag during impact—and gates out low-confidence spikes.
12. **Why SQLite WAL instead of PostgreSQL or MongoDB?**
    - *Answer:* Zero-ops local persistence with full relational integrity (`players` → `sessions` → `measurements`). WAL mode allows concurrent coach dashboard reads while batch jobs write.
13. **Why bundle Chart.js locally and avoid React for the web dashboard?**
    - *Answer:* Zero build complexity, instant serving from FastAPI, and 100% offline reliability during live venue/jury demos.
14. **Why Matplotlib `PdfPages` for PDF export instead of WeasyPrint/Puppeteer?**
    - *Answer:* Pure Python with zero heavy OS library/headless-browser dependencies, producing crisp 2-page vector A4 dossiers reliably anywhere the venv runs.

### Algorithms & AI/ML
15. **How did you prevent data leakage when training the shot classifier?**
    - *Answer:* Dataset inspection found 10 near-duplicate clusters spanning CricShot10's official splits. We re-split by near-duplicate cluster hash before training. *Caveat:* True player IDs don't exist in CricShot10, so test accuracy is still an upper bound on unseen players.
16. **How do you handle left-handed batters?**
    - *Answer:* Two ways: (1) 50% horizontal flip augmentation during ResNet-18 training; (2) handedness-aware `front`/`back` joint mapping in biomechanics, rules, sequencing, and ghost overlay.
17. **How do you account for batter height, build, and camera zoom?**
    - *Answer:* Joint angles are scale-invariant dot products; offsets and speeds are normalized by torso height or leg length; optional `player_height_cm` calibrates ratio bounds; shoulder-to-torso ratio estimates camera obliqueness.
18. **Why is `square_cut` F1 only `0.378` while `straight_drive` is `0.929`?**
    - *Answer:* `square_cut` and `late_cut` share nearly identical horizontal-bat back-foot silhouettes from broadcast angles, whereas straight drives have a distinctive vertical-bat front-foot profile.
19. **How does the system decide when to abstain?**
    - *Answer:* Two gates: shot recognition abstains if top softmax confidence `< 0.55`; individual rules emit `INSUFFICIENT_DATA` if joint confidence `< 0.50` or required phases aren't resolved.
20. **How does your continual fine-tuning (`finetune.py`) avoid catastrophic forgetting?**
    - *Answer:* Mixes new club clips with **3× replay samples** from the original training set, uses a low learning rate (`5e-5`) and label smoothing (`0.05`), and enforces a zero-regression promotion gate on the original validation set (`max_regression = 0.02`).
21. **How does the Numeric Hallucination Guard work?**
    - *Answer:* Extracts every numeric token from Gemini's JSON response via regex and checks it against the exact numbers supplied in the CV facts JSON. Any invented number triggers rejection and deterministic fallback.

### Novelty & Differentiation
22. **What is the actual novelty of your project—aren't YOLO, ResNet, and Gemini all existing tools?**
    - *Answer:* Yes, the base models are existing tools. Our novelty is system-level and algorithmic: (1) batter-locked tracking + One Euro + interpolation lifting real-video pose usability from `25% → 100%`; (2) proximal-to-distal kinematic sequencing + Head Stability Index from single-camera video; (3) counterfactual "Idealized You" deltas + personalized ghost overlay; (4) dual-layer numeric-guarded Opponent Tactical Dossier ("anti-coaching"); and (5) unified academy batch SaaS workflow with selective abstention.
23. **Which components did you engineer yourself vs. reuse?**
    - *Answer:* Reused pretrained backbones (YOLO11n-Pose, ImageNet ResNet-18, Gemini API). Engineered ourselves: the tracking/smoothing/interpolation wrapper, adaptive 5-phase state machine, biomechanics/sequencing/head-stability calculators, continuous 3-pillar scoring, counterfactual optimizer, vulnerability tactical matrix, numeric guard + ethics sanitizer, PDF generator, batch orchestrator, SQLite history/progress layer, and full SaaS web UI.
24. **How is the Opponent Tactical Dossier different from regular coaching feedback?**
    - *Answer:* It inverts the frame—mapping a batter's measured biomechanical flaw to how opposing bowlers will set traps (bowler archetypes, 6-ball over sequence, pitch conditions, and counter-punch).

### Performance, Scalability & Security
25. **Where does the 1.70s latency go, and how would you speed it up further?**
    - *Answer:* ~70% (~1.19s) is YOLO11n-Pose and ~20% (~0.34s) is ResNet-18; all kinematics, sequencing, scoring, and counterfactuals take <120 ms combined. Next step: ONNX/TensorRT export + frame striding (`stride=2` on 60 FPS video).
26. **How would this scale to 1,000 concurrent coaches?**
    - *Answer:* Stateless FastAPI replicas behind a load balancer, Redis + Celery GPU worker pools, PostgreSQL, S3/GCS video storage with CDN, and signed URLs.
27. **How do you protect player videos and API keys?**
    - *Answer:* `GEMINI_API_KEY` stays strictly server-side; temp uploads delete on exit; retained videos expire on a 7-day TTL sweep; optional `X-API-Key`, rate limiting (`30 req/min`), consent flag, and `DELETE /api/v1/analysis/{id}` privacy endpoint exist.

### Limitations & Future Work
28. **Why is `technique_score` kept `null` in the JSON contract while the UI shows a 0–100 Bio Index?**
    - *Answer:* Contract discipline and scientific honesty: `technique_score` is reserved for a coach-validated, peer-reviewed metric, while `biomechanical_index` is an explicitly labeled continuous relative score for tracking session-to-session progress.
29. **What happens if the camera is placed front-on instead of side-on?**
    - *Answer:* The system estimates camera obliqueness from the shoulder-width/torso-height ratio, flags `FRONT_ON_LIKELY`, and marks sagittal angles as `ESTIMATED_PROJECTION` rather than asserting them as exact.
30. **If you rebuilt CricLens from scratch, what would you change first?**
    - *Answer:* (1) Collect player-ID-tagged grassroots videos from day one with two coaches annotating for Cohen's Kappa; (2) add a lightweight bat-shaft/tip detector and MediaPipe foot landmarks so backlift, bat face, and toe alignment are directly measured; (3) adopt a typed component frontend (React/Vite) earlier as the UI grew past 7,000 lines.

---

# PART F — Quick Revision Sheet (Last-Minute Card)

- **One-Minute Pitch:** CricLens Academy is a zero-hardware, markerless AI batting biomechanics and squad intelligence SaaS platform that turns standard smartphone clips (single or 20-clip batches) into verified 2D kinematics, timing analysis, counterfactual fixes, opponent tactical dossiers, and persistent player progress in **1.70 s** core ML compute (**105×–176× faster** than manual review).
- **Problem (3 lines):** 99.9% of cricketers lack \$50k+ motion-capture labs. Coaches waste ~100 minutes manually reviewing a 20-player net session, while smart bats miss body mechanics and generic Video-LLMs hallucinate fake angles.
- **Solution (3 lines):** A decoupled 7-stage pipeline: ResNet-18 shot classification → Batter-locked YOLO11n-Pose + One Euro smoothing → Adaptive 5-phase segmentation → Kinematics, Head Stability & Sequencing → Continuous 0–100 + 3-pillar scoring + Counterfactuals → Numeric-guarded Gemini coaching & Opponent Tactical Dossier → SQLite SaaS Web App + PDF/CSV export.
- **Architecture in One Line:** `Light/Dark Web UI (6 pages) → FastAPI + Batch Semaphore(2) → Pure ai/ Pipeline (no LLM) → Numeric-Guarded Gemini 2.5 Flash → SQLite WAL + H.264/PDF`.
- **Top 5 Technical Contributions:** (1) Batter-locked tracker + One Euro + gap interpolation (`25%→100%` pose rate); (2) Continuous severity-weighted index + 3-pillar breakdown + height calibration; (3) Kinematic sequencing (`Foot→Hip→Trunk→Wrist` ms lags) + Head Stability RMS; (4) Counterfactual minimal `δ*` + personalized ghost overlay MP4; (5) Numeric Hallucination Guard + medical ethics sanitizer.
- **Top 5 Novelty Points:** Counterfactual "Idealized You" fixes • Single-camera proximal-to-distal sequencing • Joint-level selective abstention & reliability attribution • Opponent Tactical Dossier ("anti-coaching") • Academy-first 20-clip Batch SaaS + longitudinal progress.
- **Key Numbers to Remember:** `10` shot classes (`1,750` clips, `270` test) • **`95.2%`** Top-3 acc • **`76.3%`** test acc (`0.749` macro-F1) • **`100%`** usable pose (18/18) • **`94.4%`** valid segmentation (17/18) • **`1.70 s`** core ML / **`2.84 s`** full pipeline • **`176.5×`** core / **`105.6×`** full speedup • **`156` Python + `21` JS tests passing**.
- **Key Terms:** `COCO-17` • `IoU` • `Occlusion Coasting` • `One Euro Filter` • `Torso Normalization` • `Kinematic Proxy` • `Macro-F1` • `Ablation Study` • `Selective Abstention` • `Proximal-to-Distal Sequencing` • `Counterfactual Perturbation` • `Numeric Guard` • `SQLite WAL` • `Byte-Range Streaming`.
- **Honest Limitations:** 2D single-camera plane • No direct ball/bat tracking • Unvalidated placeholder rules (`technique_score: null`) • No player IDs in CricShot10 • Single-node in-memory queue.
- **Closing Statement:** *"CricLens Academy doesn't just run AI models on cricket video—it solves the real engineering problems of occlusion, hallucination, and coach time, delivering a fast, transparent, and actionable biomechanics platform built for the 99.9% of players outside elite labs."*
