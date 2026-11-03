"""Integration tests for History API endpoints."""

from __future__ import annotations

import io
import json
import pytest
from pathlib import Path
from fastapi.testclient import TestClient

from backend.app.main import create_app
from backend.app.core.config import get_settings
from backend.app.services.history_service import HistoryService


@pytest.fixture
def client(tmp_path, monkeypatch):
    db_file = tmp_path / "test_api_history.db"
    res_dir = tmp_path / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setenv("HISTORY_DB_PATH", str(db_file))
    monkeypatch.setenv("RESULTS_DIR", str(res_dir))
    get_settings.cache_clear()

    app = create_app()
    with TestClient(app) as c:
        yield c

    get_settings.cache_clear()


def _seed_session(client, session_id, player_id="player_001", shot_id="cover_drive", knee_val=142.0):
    svc = client.app.state.history_service
    res = {
        "created_at": "2026-11-03T11:00:00Z",
        "player": {"player_id": player_id, "height_cm": 182.0, "weight_kg": 76.0},
        "shot_result": {
            "shot_id": shot_id,
            "display_name": shot_id.replace("_", " ").title(),
            "confidence": 0.93,
            "status": "RECOGNIZED",
        },
        "biomechanics": {
            "batsman_handedness": "RIGHT",
            "camera_view": "SIDE_ON_OFF_SIDE",
        },
        "assessment": {
            "rule_evaluations": [
                {
                    "rule_id": "front_knee_flexion__STRIDE",
                    "display_name": "Front Knee Angle during Stride",
                    "phase": "STRIDE",
                    "status": "PASS",
                    "measured_value": knee_val,
                    "unit": "deg",
                    "confidence": 0.95,
                    "expected_range": [110.0, 178.0],
                    "deviation": 0.0,
                }
            ],
            "summary_counts": {"PASS": 1, "WARN": 0, "FAIL": 0, "INSUFFICIENT_DATA": 0, "total": 1},
        },
        "timings_ms": {"total": 412.0},
    }
    svc.save_session(session_id, res)


class TestHistoryApiEndpoints:
    def test_list_and_stats_endpoints(self, client):
        _seed_session(client, "s1", player_id="player_A", shot_id="cover_drive")
        _seed_session(client, "s2", player_id="player_A", shot_id="pull_shot")
        _seed_session(client, "s3", player_id="", shot_id="cover_drive")  # unassigned

        # List all
        resp = client.get("/api/v1/history")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 3
        assert len(data["items"]) == 3

        # Filter by player
        resp_p = client.get("/api/v1/history?player_id=player_A")
        assert resp_p.status_code == 200
        assert resp_p.json()["total"] == 2

        # Filter by unassigned
        resp_un = client.get("/api/v1/history?player_id=unassigned")
        assert resp_un.status_code == 200
        assert resp_un.json()["total"] == 1

        # Stats
        resp_stats = client.get("/api/v1/history/stats")
        assert resp_stats.status_code == 200
        st = resp_stats.json()
        assert st["total_sessions"] == 3
        assert "Cover Drive" in st["shot_distribution"]
        assert "disclaimer" in st

    def test_trends_endpoint(self, client):
        _seed_session(client, "s1", player_id="p1", knee_val=138.0)
        _seed_session(client, "s2", player_id="p1", knee_val=143.0)

        # Requires rule_id
        r_err = client.get("/api/v1/history/trends")
        assert r_err.status_code == 422

        r_ok = client.get("/api/v1/history/trends?rule_id=front_knee_flexion__STRIDE&player_id=p1")
        assert r_ok.status_code == 200
        tr = r_ok.json()
        assert tr["count"] == 2
        assert [dp["measured_value"] for dp in tr["data_points"]] == [138.0, 143.0]
        assert "disclaimer" in tr

    def test_compare_endpoint(self, client):
        _seed_session(client, "s_comp1", knee_val=140.0)
        _seed_session(client, "s_comp2", knee_val=145.0)

        resp = client.get("/api/v1/history/compare?id_a=s_comp1&id_b=s_comp2")
        assert resp.status_code == 200
        comp = resp.json()
        assert comp["summary"]["comparable"] == 1
        assert comp["metrics"][0]["delta"] == 5.0
        assert "disclaimer" in comp

        # Non-existent session
        r_404 = client.get("/api/v1/history/compare?id_a=s_comp1&id_b=missing_session")
        assert r_404.status_code == 404

    def test_reconcile_and_delete_endpoints(self, client, tmp_path):
        _seed_session(client, "s_del1")

        # Get detail
        r_det = client.get("/api/v1/history/s_del1")
        assert r_det.status_code == 200
        assert r_det.json()["session_id"] == "s_del1"

        # Reconcile endpoint
        r_rec = client.post("/api/v1/history/reconcile")
        assert r_rec.status_code == 200
        assert "scanned" in r_rec.json()

        # Delete session
        r_del = client.delete("/api/v1/history/s_del1")
        assert r_del.status_code == 200
        assert r_del.json()["deleted_record"] is True

        # Now 404
        r_det2 = client.get("/api/v1/history/s_del1")
        assert r_det2.status_code == 404

    def test_players_and_assignment_endpoints(self, client):
        _seed_session(client, "sess_p1", player_id="Player One")
        _seed_session(client, "sess_un", player_id="")

        # 1. List active players
        r_players = client.get("/api/v1/history/players")
        assert r_players.status_code == 200
        assert r_players.json() == ["Player One"]

        # 2. Assign unassigned session to "Player Two"
        r_patch = client.patch(
            "/api/v1/history/sess_un/player",
            json={"player_id": "Player Two"},
        )
        assert r_patch.status_code == 200
        assert r_patch.json()["player_id"] == "Player Two"

        # Active players now includes Player Two
        r_players2 = client.get("/api/v1/history/players")
        assert r_players2.status_code == 200
        assert r_players2.json() == ["Player One", "Player Two"]

        # 3. Unassign Player Two
        r_un = client.patch(
            "/api/v1/history/sess_un/player",
            json={"player_id": None},
        )
        assert r_un.status_code == 200
        assert r_un.json()["player_id"] is None

        # 4. 404 for invalid session
        r_404 = client.patch(
            "/api/v1/history/unknown-session-id/player",
            json={"player_id": "Test"},
        )
        assert r_404.status_code == 404

    def test_submit_analysis_accepts_player_id(self, client):
        # Test multipart upload to /api/v1/analyze accepts player_id
        dummy_video = io.BytesIO(b"\x00" * 1024)
        resp = client.post(
            "/api/v1/analyze",
            files={"video": ("test.mp4", dummy_video, "video/mp4")},
            data={"player_id": "Virat Test", "fps": "60"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "job_id" in data
        assert data["status"] == "QUEUED"

