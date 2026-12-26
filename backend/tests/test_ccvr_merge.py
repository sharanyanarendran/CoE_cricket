"""Regression & invariance tests for lossless CCVR -> CoE_cricket feature merge."""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from ai.assessment.evaluator import AssessmentEvaluator, compute_pillar_scores
from ai.biomechanics.full_calculator import compute_head_stability_index
from ai.pose_estimation.smoothing import OneEuroPointFilter, apply_one_euro_smoothing
from backend.app.main import create_app
from backend.app.services.gemini_feedback_service import sanitize_feedback_payload, sanitize_feedback_text
from backend.app.services.history_service import HistoryService


class TestOneEuroSmoothing:
    def test_reduces_stationary_jitter_and_gates_low_conf(self):
        rng = np.random.default_rng(7)
        n = 25
        xs = np.full((n, 1), 0.5) + rng.normal(0.0, 0.015, size=(n, 1))
        ys = np.full((n, 1), 0.4) + rng.normal(0.0, 0.015, size=(n, 1))
        cs = np.full((n, 1), 0.9)
        # Inject a corrupted low-confidence spike
        xs[12, 0] = 0.99
        cs[12, 0] = 0.05
        ts = np.arange(n) / 30.0

        xs_sm, ys_sm = apply_one_euro_smoothing(xs, ys, cs, ts, confidence_gate=0.30)
        assert float(np.std(xs_sm)) < float(np.std(xs))
        assert xs_sm[12, 0] < 0.70  # gated out low-confidence spike

    def test_point_filter_tracks_fast_motion(self):
        flt = OneEuroPointFilter(min_cutoff=1.0, beta=0.05)
        vals = [flt.filter(np.array([float(i) * 0.1, 0.0]), i / 30.0)[0] for i in range(10)]
        assert vals[-1] > vals[0]


class TestHeadStabilityAndPillars:
    def test_head_stability_index_zero_on_linear_sink(self):
        frames = []
        for i in range(12):
            frames.append({
                "frame_index": i,
                "timestamp_ms": i * 33.3,
                "keypoints": [{"name": "nose", "x_norm": 0.5, "y_norm": 0.20 + 0.01 * i, "confidence": 0.95, "occluded": False}],
            })
        pose = {"frames": frames, "frame_height": 1000}
        phases = {"phases": [
            {"phase_name": "STRIDE", "start_frame": 0, "end_frame": 5, "phase_valid": True},
            {"phase_name": "SHOT_EXECUTION", "start_frame": 6, "end_frame": 11, "phase_valid": True},
        ]}
        res = compute_head_stability_index(pose, phases, torso_ref_px=200.0)
        assert res["valid"] is True
        assert res["value"] == pytest.approx(0.0, abs=1e-3)

    def test_head_stability_scale_invariance(self):
        def build(scale: float):
            frames = []
            for i in range(12):
                bob = 0.008 * np.sin(i * 1.1)
                frames.append({
                    "frame_index": i,
                    "timestamp_ms": i * 33.3,
                    "keypoints": [{"name": "nose", "x_norm": 0.5, "y_norm": 0.25 + bob, "confidence": 0.9, "occluded": False}],
                })
            return {"frames": frames, "frame_height": int(500 * scale)}

        phases = {"phases": [{"phase_name": "SHOT_EXECUTION", "start_frame": 0, "end_frame": 11, "phase_valid": True}]}
        r1 = compute_head_stability_index(build(1.0), phases, torso_ref_px=120.0)
        r2 = compute_head_stability_index(build(2.5), phases, torso_ref_px=300.0)
        assert r1["valid"] and r2["valid"]
        assert r1["value"] == pytest.approx(r2["value"], abs=1e-4)

    def test_three_pillar_sub_scores_emitted_additively(self):
        evaluator = AssessmentEvaluator()
        bio = {
            "metrics": [
                {"metric_id": "front_knee_flexion__STRIDE", "feature": "front_knee_flexion", "valid": True, "value": 144.0, "confidence": 0.92, "unit": "degrees", "frames_used": 8},
                {"metric_id": "front_elbow_angle__SHOT_EXECUTION", "feature": "front_elbow_angle", "valid": True, "value": 134.0, "confidence": 0.95, "unit": "degrees", "frames_used": 9},
                {"metric_id": "head_stability_index__STRIDE", "feature": "head_stability_index", "valid": True, "value": 0.04, "confidence": 0.9, "unit": "normalized_rms"},
            ]
        }
        res = evaluator.assess({"shot_id": "cover_drive"}, bio, {"batsman_handedness": "RIGHT"})
        assert res["technique_score"] is None  # frozen contract preserved
        assert "biomechanical_index" in res
        assert "pillar_scores" in res
        ps = res["pillar_scores"]
        assert ps["head_and_balance"] == 100.0
        assert ps["lower_body_drive"] is not None
        assert ps["swing_and_timing"] is not None
        assert ps["head_stability_rms"] == 0.04


class TestEthicsSanitizer:
    def test_strips_medical_terms_and_preserves_disclaimers(self):
        cleaned = sanitize_feedback_text("This prevents knee injury and ligament tear.")
        assert "injury" not in cleaned.lower()
        assert "tear" not in cleaned.lower()

        payload = sanitize_feedback_payload({
            "summary": "Avoid shoulder strain and consult a doctor for diagnosis.",
            "drills": [{"drill_name": "Balance", "description": "Reduce injury risk."}],
            "technique_score_disclaimer": "Keep medical disclaimer intact if present.",
        })
        assert "strain" not in payload["summary"].lower()
        assert "doctor" not in payload["summary"].lower()
        assert "diagnosis" not in payload["summary"].lower()
        assert "injury" not in payload["drills"][0]["description"].lower()
        assert payload["technique_score_disclaimer"] == "Keep medical disclaimer intact if present."


class TestCoachNotesPersistence:
    def test_notes_get_and_patch_roundtrip(self, tmp_path):
        app = create_app()
        with TestClient(app) as client:
            svc = HistoryService(db_path=tmp_path / "notes_test.db")
            app.state.history_service = svc
            svc.save_session(
                "sess-notes-01",
                {
                    "shot_result": {"shot_id": "cover_drive", "display_name": "Cover Drive", "status": "RECOGNIZED", "confidence": 0.9},
                    "assessment": {"rule_evaluations": [], "summary_counts": {"PASS": 0, "WARN": 0, "FAIL": 0, "INSUFFICIENT_DATA": 0, "total": 0}},
                    "player": {"player_id": "Test Batter"},
                },
                results_dir=tmp_path / "results",
            )
            r_patch = client.patch("/api/v1/history/sess-notes-01/notes", json={"notes": "Focus on front knee bend."})
            assert r_patch.status_code == 200
            assert r_patch.json()["coach_notes"] == "Focus on front knee bend."

            r_get = client.get("/api/v1/history/sess-notes-01/notes")
            assert r_get.status_code == 200
            assert r_get.json()["coach_notes"] == "Focus on front knee bend."

            r_404 = client.patch("/api/v1/history/does-not-exist/notes", json={"notes": "x"})
            assert r_404.status_code == 404
