"""Unit tests for HistoryService SQLite persistence, aggregations, comparison, and safeguards."""

import tempfile
import time
from pathlib import Path
import pytest

from backend.app.services.history_service import HistoryService, MANDATORY_COACHING_DISCLAIMER


@pytest.fixture
def history_service(tmp_path):
    db_file = tmp_path / "test_history.db"
    return HistoryService(db_path=db_file)


def _make_mock_result(
    player_id="player_001",
    shot_id="cover_drive",
    shot_display="Cover Drive",
    shot_status="RECOGNIZED",
    camera_view="SIDE_ON_OFF_SIDE",
    handedness="RIGHT",
    knee_val=142.5,
    elbow_val=140.0,
    stride_status="PASS",
):
    evals = [
        {
            "rule_id": "front_knee_flexion__STRIDE",
            "display_name": "Front Knee Angle during Stride",
            "phase": "STRIDE",
            "status": stride_status,
            "measured_value": knee_val,
            "unit": "deg",
            "confidence": 0.95,
            "expected_range": [110.0, 178.0],
            "deviation": 0.0,
        },
        {
            "rule_id": "front_elbow_angle__SHOT_EXECUTION",
            "display_name": "Front Elbow Angle at Execution",
            "phase": "SHOT_EXECUTION",
            "status": "PASS",
            "measured_value": elbow_val,
            "unit": "deg",
            "confidence": 0.92,
            "expected_range": [90.0, 178.0],
            "deviation": 0.0,
        },
    ]
    return {
        "created_at": "2026-11-03T10:00:00Z",
        "player": {"player_id": player_id, "height_cm": 180.0, "weight_kg": 75.0},
        "shot_result": {
            "shot_id": shot_id,
            "display_name": shot_display,
            "confidence": 0.91,
            "status": shot_status,
        },
        "biomechanics": {
            "batsman_handedness": handedness,
            "camera_view": camera_view,
        },
        "assessment": {
            "rule_evaluations": evals,
            "summary_counts": {
                "PASS": 2 if stride_status == "PASS" else 1,
                "WARN": 0,
                "FAIL": 1 if stride_status == "FAIL" else 0,
                "INSUFFICIENT_DATA": 1 if stride_status == "INSUFFICIENT_DATA" else 0,
                "total": 2,
            },
        },
        "timings_ms": {"total": 450.0},
    }


class TestHistoryServicePersistence:
    def test_idempotent_save_session(self, history_service, tmp_path):
        job_id = "job-uuid-1111"
        res = _make_mock_result()

        # Save once
        ok1 = history_service.save_session(job_id, res, results_dir=tmp_path)
        assert ok1 is True

        # Save twice (idempotent: no error, no duplicates)
        ok2 = history_service.save_session(job_id, res, results_dir=tmp_path)
        assert ok2 is True

        detail = history_service.get_session_detail(job_id)
        assert detail is not None
        assert detail["session_id"] == job_id
        assert detail["shot_id"] == "cover_drive"
        assert len(detail["measurements"]) == 2

    def test_unassigned_player_handling(self, history_service, tmp_path):
        job_id = "job-unassigned-2222"
        res = _make_mock_result(player_id="")  # Missing/empty player

        ok = history_service.save_session(job_id, res, results_dir=tmp_path)
        assert ok is True

        sessions = history_service.get_sessions(player_id="unassigned")
        assert sessions["total"] == 1
        assert sessions["items"][0]["session_id"] == job_id

        # Isolated: searching for another identified player does NOT return unassigned sessions
        other = history_service.get_sessions(player_id="player_001")
        assert other["total"] == 0

    def test_insufficient_data_never_fabricates_values(self, history_service, tmp_path):
        job_id = "job-na-3333"
        res = _make_mock_result(knee_val=None, stride_status="INSUFFICIENT_DATA")

        history_service.save_session(job_id, res, results_dir=tmp_path)
        detail = history_service.get_session_detail(job_id)
        assert detail is not None

        knee_m = next(m for m in detail["measurements"] if m["rule_id"] == "front_knee_flexion__STRIDE")
        assert knee_m["status"] == "INSUFFICIENT_DATA"
        assert knee_m["measured_value"] is None  # Never fabricated


class TestHistoryTrendsAndStats:
    def test_stats_aggregation(self, history_service, tmp_path):
        history_service.save_session("s1", _make_mock_result(player_id="p1", shot_display="Cover Drive"), results_dir=tmp_path)
        history_service.save_session("s2", _make_mock_result(player_id="p1", shot_display="Pull Shot"), results_dir=tmp_path)
        history_service.save_session("s3", _make_mock_result(player_id="p2", shot_display="Cover Drive"), results_dir=tmp_path)

        stats_all = history_service.get_stats()
        assert stats_all["total_sessions"] == 3
        assert stats_all["shot_distribution"]["Cover Drive"] == 2
        assert stats_all["shot_distribution"]["Pull Shot"] == 1
        assert stats_all["unique_players"] == 2

        # Filtered by player
        stats_p1 = history_service.get_stats(player_id="p1")
        assert stats_p1["total_sessions"] == 2
        assert stats_p1["unique_players"] == 1

    def test_trends_player_isolation(self, history_service, tmp_path):
        # Two sessions for p1, one for p2
        res1 = _make_mock_result(player_id="p1", knee_val=140.0)
        res1["created_at"] = "2026-11-01T10:00:00Z"
        history_service.save_session("s1", res1, results_dir=tmp_path)

        res2 = _make_mock_result(player_id="p1", knee_val=145.0)
        res2["created_at"] = "2026-11-02T10:00:00Z"
        history_service.save_session("s2", res2, results_dir=tmp_path)

        res3 = _make_mock_result(player_id="p2", knee_val=120.0)
        res3["created_at"] = "2026-11-03T10:00:00Z"
        history_service.save_session("s3", res3, results_dir=tmp_path)

        # Trends for p1 must NOT include p2 data point
        trends_p1 = history_service.get_trends(rule_id="front_knee_flexion__STRIDE", player_id="p1")
        assert trends_p1["count"] == 2
        assert [dp["measured_value"] for dp in trends_p1["data_points"]] == [140.0, 145.0]
        assert all(dp["player_id"] == "p1" for dp in trends_p1["data_points"])


class TestStrictSessionComparison:
    def test_comparable_sessions_same_view_and_hand(self, history_service, tmp_path):
        resA = _make_mock_result(knee_val=140.0, elbow_val=135.0)
        resB = _make_mock_result(knee_val=144.5, elbow_val=138.0)
        history_service.save_session("session_A", resA, results_dir=tmp_path)
        history_service.save_session("session_B", resB, results_dir=tmp_path)

        comp = history_service.compare_sessions("session_A", "session_B")
        assert comp["summary"]["comparable"] == 2
        assert comp["summary"]["incomparable"] == 0

        knee_comp = next(m for m in comp["metrics"] if m["rule_id"] == "front_knee_flexion__STRIDE")
        assert knee_comp["comparison_status"] == "COMPARABLE"
        assert knee_comp["delta"] == 4.5  # 144.5 - 140.0
        assert comp["disclaimer"] == MANDATORY_COACHING_DISCLAIMER

    def test_incomparable_camera_views(self, history_service, tmp_path):
        resA = _make_mock_result(camera_view="SIDE_ON_OFF_SIDE", knee_val=140.0)
        resB = _make_mock_result(camera_view="FRONT_ON", knee_val=144.0)
        history_service.save_session("s_side", resA, results_dir=tmp_path)
        history_service.save_session("s_front", resB, results_dir=tmp_path)

        comp = history_service.compare_sessions("s_side", "s_front")
        assert comp["summary"]["incomparable"] == 2
        assert comp["summary"]["comparable"] == 0
        assert comp["metrics"][0]["comparison_status"] == "INCOMPARABLE"
        assert "Different camera views" in comp["metrics"][0]["reason"]
        assert comp["metrics"][0]["delta"] is None

    def test_unavailable_insufficient_data(self, history_service, tmp_path):
        resA = _make_mock_result(knee_val=140.0)
        resB = _make_mock_result(knee_val=None, stride_status="INSUFFICIENT_DATA")
        history_service.save_session("s_valid", resA, results_dir=tmp_path)
        history_service.save_session("s_insufficient", resB, results_dir=tmp_path)

        comp = history_service.compare_sessions("s_valid", "s_insufficient")
        knee_comp = next(m for m in comp["metrics"] if m["rule_id"] == "front_knee_flexion__STRIDE")
        assert knee_comp["comparison_status"] == "UNAVAILABLE"
        assert knee_comp["delta"] is None


class TestDeletionSafeguardsAndReconcile:
    def test_explicit_deletion_safeguards(self, history_service, tmp_path):
        job_id = "job-delete-test"
        job_dir = tmp_path / job_id
        job_dir.mkdir(parents=True)
        res_file = job_dir / "result.json"
        vid_file = job_dir / "source.mp4"
        res_file.write_text("{}")
        vid_file.write_bytes(b"dummy_video")

        history_service.save_session(job_id, _make_mock_result(), results_dir=tmp_path)

        # 1. Default: delete history record only (files preserved!)
        del_res = history_service.delete_session(job_id, delete_files=False, delete_video=False)
        assert del_res["deleted_record"] is True
        assert del_res["deleted_video"] is False
        assert del_res["deleted_files"] is False
        assert res_file.exists(), "Result file must be preserved by default"
        assert vid_file.exists(), "Video file must be preserved by default"
        assert history_service.get_session_detail(job_id) is None

        # Re-save to test delete_video
        history_service.save_session(job_id, _make_mock_result(), results_dir=tmp_path)
        del_vid_res = history_service.delete_session(job_id, delete_files=False, delete_video=True)
        assert del_vid_res["deleted_video"] is True
        assert not vid_file.exists(), "Video file should be unlinked"
        assert res_file.exists(), "Result file must still exist"

        # Re-save to test delete_files
        history_service.save_session(job_id, _make_mock_result(), results_dir=tmp_path)
        del_all = history_service.delete_session(job_id, delete_files=True)
        assert del_all["deleted_files"] is True
        assert not job_dir.exists(), "Directory should be removed"

    def test_reconciliation_from_disk(self, history_service, tmp_path):
        import json

        # Create two result directories on disk
        d1 = tmp_path / "rec_job_1"
        d2 = tmp_path / "rec_job_2"
        d1.mkdir()
        d2.mkdir()

        r1 = _make_mock_result(player_id="rec_p1")
        r2 = _make_mock_result(player_id="rec_p2")
        (d1 / "result.json").write_text(json.dumps(r1))
        (d2 / "result.json").write_text(json.dumps(r2))

        # Reconcile
        summary = history_service.reconcile_from_results(results_dir=tmp_path)
        assert summary["scanned"] == 2
        assert summary["added"] == 2
        assert summary["skipped"] == 0
        assert summary["errors"] == 0

        # Running reconcile again should skip both without duplicates
        summary2 = history_service.reconcile_from_results(results_dir=tmp_path)
        assert summary2["scanned"] == 2
        assert summary2["added"] == 0
        assert summary2["skipped"] == 2


class TestPlayerAssignmentWorkflow:
    def test_update_session_player(self, history_service, tmp_path):
        job_id = "job-assign-123"
        job_dir = tmp_path / job_id
        job_dir.mkdir(parents=True)
        res_file = job_dir / "result.json"
        res_file.write_text('{"player": {"player_id": null}}')

        # Initially saved with no player (unassigned)
        history_service.save_session(job_id, _make_mock_result(player_id=""), results_dir=tmp_path)
        assert history_service.get_session_detail(job_id)["player_id"] is None

        # 1. Assign to "Virat Kohli"
        res = history_service.update_session_player(job_id, "Virat Kohli")
        assert res["player_id"] == "Virat Kohli"
        assert history_service.get_session_detail(job_id)["player_id"] == "Virat Kohli"

        # Check disk synchronization
        import json
        disk_data = json.loads(res_file.read_text())
        assert disk_data["player"]["player_id"] == "Virat Kohli"

        # 2. Reassign to "Steve Smith"
        res2 = history_service.update_session_player(job_id, "Steve Smith")
        assert res2["player_id"] == "Steve Smith"
        assert history_service.get_session_detail(job_id)["player_id"] == "Steve Smith"

        # 3. Clear / Unassign
        res3 = history_service.update_session_player(job_id, None)
        assert res3["player_id"] is None
        assert history_service.get_session_detail(job_id)["player_id"] is None

        # 4. Error on nonexistent session
        with pytest.raises(ValueError, match="Session nonexistent not found"):
            history_service.update_session_player("nonexistent", "Player")

    def test_get_players_distinct_list(self, history_service, tmp_path):
        history_service.save_session("s_p1", _make_mock_result(player_id="Rohit Sharma"), results_dir=tmp_path)
        history_service.save_session("s_p2", _make_mock_result(player_id="Virat Kohli"), results_dir=tmp_path)
        history_service.save_session("s_p3", _make_mock_result(player_id="Rohit Sharma"), results_dir=tmp_path)  # Duplicate
        history_service.save_session("s_un", _make_mock_result(player_id=""), results_dir=tmp_path)  # Unassigned

        players = history_service.get_players()
        assert players == ["Rohit Sharma", "Virat Kohli"]

    def test_player_isolation_in_comparison(self, history_service, tmp_path):
        # Two sessions from DIFFERENT players
        history_service.save_session("s_diff_1", _make_mock_result(player_id="Player A"), results_dir=tmp_path)
        history_service.save_session("s_diff_2", _make_mock_result(player_id="Player B"), results_dir=tmp_path)

        comp = history_service.compare_sessions("s_diff_1", "s_diff_2")
        assert comp["summary"]["same_player"] is False
        assert "different or unassigned players" in comp["summary"]["player_note"]

        # Two sessions from SAME player
        history_service.save_session("s_same_1", _make_mock_result(player_id="Player A"), results_dir=tmp_path)
        comp_same = history_service.compare_sessions("s_diff_1", "s_same_1")
        assert comp_same["summary"]["same_player"] is True
        assert comp_same["summary"]["player_note"] is None
