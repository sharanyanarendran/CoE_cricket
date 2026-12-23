"""Tests for CricLens Academy upgrades: continuous scoring, sequencing, counterfactuals, and batch API."""

from __future__ import annotations

import json
import time

import pytest
from fastapi.testclient import TestClient

from ai.assessment.counterfactual import compute_counterfactuals
from ai.assessment.evaluator import AssessmentEvaluator, compute_biomechanical_index
from ai.biomechanics.kinematic_sequencing import compute_kinematic_sequencing
from backend.app.main import create_app


class TestContinuousScoringAndCounterfactuals:
    def test_biomechanical_index_is_continuous_and_sensitive_to_margin(self):
        evaluator = AssessmentEvaluator()
        bio_good = {
            "metrics": [
                {"metric_id": "front_knee_flexion__STRIDE", "feature": "front_knee_flexion", "valid": True, "value": 144.0, "confidence": 0.92, "unit": "degrees", "frames_used": 8},
                {"metric_id": "front_elbow_angle__SHOT_EXECUTION", "feature": "front_elbow_angle", "valid": True, "value": 134.0, "confidence": 0.95, "unit": "degrees", "frames_used": 9},
            ]
        }
        bio_poor = {
            "metrics": [
                {"metric_id": "front_knee_flexion__STRIDE", "feature": "front_knee_flexion", "valid": True, "value": 85.0, "confidence": 0.92, "unit": "degrees", "frames_used": 8},
                {"metric_id": "front_elbow_angle__SHOT_EXECUTION", "feature": "front_elbow_angle", "valid": True, "value": 60.0, "confidence": 0.95, "unit": "degrees", "frames_used": 9},
            ]
        }
        res_good = evaluator.assess({"shot_id": "cover_drive"}, bio_good, {"batsman_handedness": "RIGHT"})
        res_poor = evaluator.assess({"shot_id": "cover_drive"}, bio_poor, {"batsman_handedness": "RIGHT"})

        assert res_good["technique_score"] is None  # schema contract preserved
        assert res_good["biomechanical_index"]["score"] > 90.0
        assert res_poor["biomechanical_index"]["score"] < 65.0
        assert res_good["biomechanical_index"]["score"] > res_poor["biomechanical_index"]["score"]

        # Reliability attribution present on every rule
        for r in res_poor["rule_evaluations"]:
            assert "attribution" in r and len(r["attribution"]) > 10

        # Counterfactuals provide minimal adjustments with positive projected gain
        cf = compute_counterfactuals(res_poor)
        assert len(cf["adjustments"]) == 2
        assert cf["projected_index"] > cf["current_index"]
        assert cf["total_projected_gain"] > 0

    def test_anthropometric_height_calibration(self):
        evaluator = AssessmentEvaluator()
        bio = {
            "metrics": [
                {"metric_id": "head_offset_front_ankle__SHOT_EXECUTION", "feature": "head_offset_front_ankle", "valid": True, "value": 0.1, "confidence": 0.9, "unit": "ratio", "frames_used": 6},
            ]
        }
        res = evaluator.assess({"shot_id": "cover_drive"}, bio, {"batsman_handedness": "RIGHT", "player_height_cm": 152.0})
        rule = next(r for r in res["rule_evaluations"] if r["rule_id"] == "head_offset_front_ankle__SHOT_EXECUTION")
        assert rule["anthropometric_adjusted"] is True
        assert "152 cm" in rule["attribution"]


class TestKinematicSequencing:
    def test_proximal_to_distal_sequence_detection(self):
        frames = []
        for i in range(25):
            # Foot peaks around frame 6, hip around 10, trunk around 14, wrists around 18
            foot_x = 0.45 + (0.04 if i >= 6 else 0.0) + 0.002 * i
            hip_x = 0.48 + 0.06 * (1.0 / (1.0 + pow(2.718, -(i - 10) * 0.9)))
            sh_x = hip_x + 0.05 * (1.0 / (1.0 + pow(2.718, -(i - 14) * 0.9)))
            wrist_x = sh_x + 0.14 * (1.0 / (1.0 + pow(2.718, -(i - 18) * 1.1)))
            kps = [
                {"name": "left_shoulder", "x_norm": sh_x, "y_norm": 0.30, "confidence": 0.95, "occluded": False},
                {"name": "right_shoulder", "x_norm": sh_x + 0.03, "y_norm": 0.30, "confidence": 0.95, "occluded": False},
                {"name": "left_hip", "x_norm": hip_x, "y_norm": 0.55, "confidence": 0.95, "occluded": False},
                {"name": "right_hip", "x_norm": hip_x + 0.03, "y_norm": 0.55, "confidence": 0.95, "occluded": False},
                {"name": "left_wrist", "x_norm": wrist_x, "y_norm": 0.42, "confidence": 0.95, "occluded": False},
                {"name": "right_wrist", "x_norm": wrist_x + 0.02, "y_norm": 0.42, "confidence": 0.95, "occluded": False},
                {"name": "left_ankle", "x_norm": foot_x, "y_norm": 0.85, "confidence": 0.95, "occluded": False},
                {"name": "right_ankle", "x_norm": 0.42, "y_norm": 0.85, "confidence": 0.95, "occluded": False},
            ]
            frames.append({"frame_index": i, "timestamp_ms": round(i / 30.0 * 1000, 2), "keypoints": kps, "pose_valid": True})

        pose = {"frames": frames, "fps": 30.0, "frame_width": 640, "frame_height": 480}
        seq = compute_kinematic_sequencing(pose, {"analysed_frame_range": [0, 24]}, {"batsman_handedness": "RIGHT"})
        assert seq["valid"] is True
        assert seq["pattern"] == "IDEAL_PROXIMAL_TO_DISTAL"
        assert seq["sequencing_score"] >= 75.0
        assert seq["lags_ms"]["hip_to_wrist_ms"] > 0


class TestBatchAPI:
    def test_batch_submit_poll_list_and_csv_export(self, tmp_path):
        app = create_app()
        with TestClient(app) as client:
            app.state.batch_manager._dir = tmp_path / "batches"
            app.state.batch_manager._batches.clear()

            meta = [
                {"player_id": "Aarav Sharma", "batsman_handedness": "RIGHT", "camera_view": "SIDE_ON_OFF_SIDE"},
                {"player_id": "Rohan Nair", "batsman_handedness": "LEFT", "camera_view": "SIDE_ON_LEG_SIDE"},
            ]
            files = [
                ("videos", ("aarav_drive.mp4", b"fake-mp4-bytes-1", "video/mp4")),
                ("videos", ("rohan_pull.mp4", b"fake-mp4-bytes-2", "video/mp4")),
            ]
            resp = client.post(
                "/api/v1/batch",
                files=files,
                data={
                    "session_name": "U19 Morning Nets",
                    "coach_name": "Coach Vikram",
                    "metadata_json": json.dumps(meta),
                },
            )
            assert resp.status_code == 200
            payload = resp.json()
            batch_id = payload["batch_id"]
            assert payload["total_clips"] == 2

            # Poll until completed (mock mode finishes fast)
            final = None
            for _ in range(30):
                st = client.get(f"/api/v1/batch/{batch_id}")
                assert st.status_code == 200
                final = st.json()
                if final["status"] in ("COMPLETED", "FAILED", "PARTIAL_FAILURE"):
                    break
                time.sleep(0.1)

            assert final is not None
            assert final["status"] == "COMPLETED"
            assert final["completed_clips"] == 2
            assert len(final["clips"]) == 2
            assert final["clips"][0]["player_id"] == "Aarav Sharma"
            assert final["clips"][1]["player_id"] == "Rohan Nair"

            # List batches
            listed = client.get("/api/v1/batch")
            assert listed.status_code == 200
            assert any(b["batch_id"] == batch_id for b in listed.json())

            # Export CSV
            csv_resp = client.get(f"/api/v1/batch/{batch_id}/export.csv")
            assert csv_resp.status_code == 200
            assert "text/csv" in csv_resp.headers["content-type"]
            assert "Aarav Sharma" in csv_resp.text
            assert "Rohan Nair" in csv_resp.text

            # Export PDF report for first clip
            first_job = final["clips"][0]["job_id"]
            pdf_resp = client.get(f"/api/v1/analysis/{first_job}/report.pdf")
            assert pdf_resp.status_code == 200
            assert pdf_resp.headers["content-type"] == "application/pdf"
            assert pdf_resp.content.startswith(b"%PDF-")


class TestPlayerRosterAndProgress:
    def test_create_player_and_fetch_progress(self, tmp_path):
        app = create_app()
        with TestClient(app) as client:
            from backend.app.services.history_service import HistoryService
            app.state.history_service = HistoryService(db_path=tmp_path / "test_players.db")

            # Create player in roster
            r = client.post(
                "/api/v1/history/players",
                json={"player_id": "Shubman G", "handedness": "RIGHT", "height_cm": 178.0, "role": "Opener"},
            )
            assert r.status_code == 200
            assert r.json()["player_id"] == "Shubman G"

            # Verify player appears in profiles list
            profiles = client.get("/api/v1/history/players/profiles").json()
            assert any(p["player_id"] == "Shubman G" for p in profiles)

            # Verify player progress endpoint & /players page
            prog = client.get("/api/v1/history/players/Shubman%20G/progress")
            assert prog.status_code == 200
            assert prog.json()["player"]["player_id"] == "Shubman G"
            assert client.get("/players").status_code == 200

            # Verify /experiments page & summary API
            exp_page = client.get("/experiments")
            assert exp_page.status_code == 200
            exp_api = client.get("/api/v1/experiments/summary")
            assert exp_api.status_code == 200
            exp_data = exp_api.json()
            assert len(exp_data["shot_models"]) == 2
            assert len(exp_data["per_class_f1"]) == 10
            assert len(exp_data["ablation_study"]) >= 4
