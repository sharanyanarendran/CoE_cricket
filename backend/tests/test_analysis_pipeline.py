"""Integration tests for analysis submission and job processing."""

from __future__ import annotations

import io
import time
import pytest
from fastapi.testclient import TestClient

from backend.app.main import create_app


@pytest.fixture
def client():
    app = create_app()
    with TestClient(app) as c:
        yield c


class TestAnalysisApi:
    def test_submit_analysis_mp4(self, client):
        video_content = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom" + b"A" * 1024
        files = {"video": ("test_drive.mp4", io.BytesIO(video_content), "video/mp4")}
        data = {
            "fps": "60",
            "camera_view": "SIDE_ON_OFF_SIDE",
            "batsman_handedness": "RIGHT",
        }
        response = client.post("/api/v1/analyze", files=files, data=data)
        assert response.status_code == 200
        res_data = response.json()
        assert "job_id" in res_data
        assert "video_id" in res_data
        assert res_data["status"] == "QUEUED"
        assert "poll_url" in res_data

        job_id = res_data["job_id"]
        # Poll for completion
        for _ in range(30):
            time.sleep(0.1)
            poll_resp = client.get(f"/api/v1/jobs/{job_id}")
            assert poll_resp.status_code == 200
            job_status = poll_resp.json()
            if job_status["status"] in ("COMPLETED", "ABSTAINED"):
                assert job_status["result"] is not None
                assert "shot_result" in job_status["result"]
                assert "pose_result" in job_status["result"]
                assert "phase_segmentation" in job_status["result"]
                assert "biomechanics" in job_status["result"]
                assert "assessment" in job_status["result"]
                assert "feedback" in job_status["result"]
                assert "video_url" in job_status["result"]
                vid_resp = client.get(job_status["result"]["video_url"])
                assert vid_resp.status_code == 200
                assert vid_resp.headers["accept-ranges"] == "bytes"
                break
        else:
            pytest.fail("Job did not finish in expected timeframe")

    def test_rejects_unsupported_format(self, client):
        files = {"video": ("test.avi", io.BytesIO(b"RIFF....AVI "), "video/avi")}
        response = client.post("/api/v1/analyze", files=files)
        assert response.status_code == 422
        assert "Unsupported content type" in response.json()["detail"]

    def test_get_nonexistent_job_returns_404(self, client):
        response = client.get("/api/v1/jobs/00000000-0000-0000-0000-000000000000")
        assert response.status_code == 404

