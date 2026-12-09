# CricLens Open Questions & Fallback Registry

This document records architectural decisions, fallback mechanisms, and questions requiring external assets or coach calibration during the 4-week development cycle.

---

## 1. Fallback Registry (No Silent Stubs)

| Component | Target Real Asset / Engine | Working Local Fallback | Fallback Trigger Condition | Status & Location |
|:---|:---|:---|:---|:---|
| **Pose Estimator** | RTMPose (`rtmlib` with ONNX/TensorRT weights) | MediaPipe Pose & Deterministic Synthetic Pose Generator | RTMPose dependencies (`rtmlib`, `onnxruntime`, or model checkpoint files) not present in local environment. | **Handled**: Lazy import in `packages/perception/src/criclens_perception/backends/rtmpose_backend.py` prints clean informative guidance and gracefully falls back to MediaPipe or Synthetic backend. |
| **Video Ingest & Processing** | High-speed 120fps 4K smartphone capture | Deterministic Synthetic Swing Generator & sample video generator | User runs `make demo` or unit tests without an external camera video in `fixtures/video/`. | **Handled**: `fixtures/synthetic_generator.py` mathematically synthesizes a 3D/2D cover drive kinematic skeleton across varying heights (150cm, 175cm, 195cm), distances, and handedness. |
| **Model Weights (Assessment)** | Trained XGBoost / Calibrated GBDT on 500+ annotated academy swings | Calibrated Rules Engine & synthetic-trained baseline model | Academy labeled dataset pending human annotation. | **Handled**: Spec-driven rules engine in `packages/assessment/src/criclens_assessment/rules_engine.py` evaluates feature thresholds directly with calibrated confidence scores. |
| **Audio-Visual Impact Detection** | Acoustic willow-on-leather audio spike + Optical flow bat tracking | Kinematic wrist acceleration peak & front-foot ground reaction event heuristic | Smartphone video uploaded without clear audio track or dry-swing practice. | **Handled**: `packages/perception/src/criclens_perception/segmentation/phase_segmenter.py` uses multi-cue velocity heuristics. |

---

## 2. Open Technical Questions & Calibration Items

1. **Camera Angle Tolerance**:
   - *Question*: What is the allowable angular deviation from true 90° perpendicular side-on before 2D projection angles (e.g. knee flexion, elbow elevation) suffer >5% error?
   - *Next Action*: Test synthetic generator with simulated camera yaw angles (±5°, ±10°, ±15°) against 3D ground truth.
2. **Impact Occlusion Handling**:
   - *Question*: In pure side-on off-side view, the front pad occasionally occludes the back knee and rear ankle during follow-through.
   - *Decision*: Front-foot cover drive mechanics are defined overwhelmingly by lead-side kinematics (front knee, front foot, lead elbow, head position). Rear keypoints are flagged as auxiliary in `CanonicalSequence`.
3. **Left-Hander Mirroring vs Coach Rubric Asymmetry**:
   - *Question*: Does canonical mirroring of left-handed batsmen introduce any bias in evaluation metrics?
   - *Decision*: Verified by hypothesis metamorphic tests: mirroring horizontal coordinates and inverting handedness produces identical feature distributions.
