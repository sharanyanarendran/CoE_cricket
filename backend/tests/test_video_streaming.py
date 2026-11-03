"""Tests for the byte-range video streaming endpoint and video retention."""

from __future__ import annotations

import io
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from backend.app.main import create_app
from backend.app.core.config import get_settings


@pytest.fixture
def client():
    app = create_app()
    with TestClient(app) as c:
        yield c


class TestVideoStreamingApi:
    def test_video_endpoint_404_when_missing(self, client):
        resp = client.get("/api/v1/analysis/00000000-0000-0000-0000-000000000000/video")
        assert resp.status_code == 404
        assert "not available" in resp.json()["detail"].lower()

    def test_video_streaming_full_and_range_requests(self, client, tmp_path, monkeypatch):
        import uuid
        # Create a mock job results directory with a known source.mp4
        job_id = str(uuid.uuid4())
        settings = get_settings()
        job_dir = Path(settings.results_dir) / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        source_vid = job_dir / "source.mp4"

        # Write 1000 bytes of test data
        video_bytes = bytes(range(256)) * 4  # 1024 bytes
        source_vid.write_bytes(video_bytes)

        try:
            # 1. Full video request (no Range header)
            resp = client.get(f"/api/v1/analysis/{job_id}/video")
            assert resp.status_code == 200
            assert resp.headers["accept-ranges"] == "bytes"
            assert resp.headers["content-type"] == "video/mp4"
            assert len(resp.content) == 1024
            assert resp.content == video_bytes

            # 2. Byte range request: first 100 bytes (0-99)
            resp_range = client.get(
                f"/api/v1/analysis/{job_id}/video",
                headers={"Range": "bytes=0-99"}
            )
            assert resp_range.status_code == 206
            assert resp_range.headers["content-range"] == "bytes 0-99/1024"
            assert resp_range.headers["content-length"] == "100"
            assert resp_range.headers["accept-ranges"] == "bytes"
            assert len(resp_range.content) == 100
            assert resp_range.content == video_bytes[:100]

            # 3. Middle byte range request (200-499)
            resp_mid = client.get(
                f"/api/v1/analysis/{job_id}/video",
                headers={"Range": "bytes=200-499"}
            )
            assert resp_mid.status_code == 206
            assert resp_mid.headers["content-range"] == "bytes 200-499/1024"
            assert resp_mid.headers["content-length"] == "300"
            assert len(resp_mid.content) == 300
            assert resp_mid.content == video_bytes[200:500]

            # 4. Suffix range request (last 50 bytes: -50)
            resp_suffix = client.get(
                f"/api/v1/analysis/{job_id}/video",
                headers={"Range": "bytes=-50"}
            )
            assert resp_suffix.status_code == 206
            assert resp_suffix.headers["content-range"] == "bytes 974-1023/1024"
            assert resp_suffix.headers["content-length"] == "50"
            assert len(resp_suffix.content) == 50
            assert resp_suffix.content == video_bytes[-50:]

            # 5. Invalid range (start >= size)
            resp_inv = client.get(
                f"/api/v1/analysis/{job_id}/video",
                headers={"Range": "bytes=2000-3000"}
            )
            assert resp_inv.status_code == 416
            assert "Range Not Satisfiable" in resp_inv.json()["detail"]

        finally:
            # Clean up
            import shutil
            shutil.rmtree(job_dir, ignore_errors=True)

    def test_video_retention_and_cleanup_lifecycle(self, tmp_path):
        """Verifies that retained videos are kept for the full 7-day retention period.

        Directories containing a source.mp4 MUST NOT be pruned when results_ttl_hours
        (24h) expires. They are only pruned after video_retention_days (7d) expires.
        """
        import os
        import time
        from backend.app.main import sweep_expired_results

        now = time.time()
        day = 86400

        # 1. Directory with source.mp4, 2 days old (past 24h results TTL, but within 7d video window)
        dir_retained_2d = tmp_path / "job_retained_2d"
        dir_retained_2d.mkdir()
        (dir_retained_2d / "source.mp4").write_bytes(b"video_bytes")
        (dir_retained_2d / "result.json").write_text("{}")
        os.utime(dir_retained_2d, (now - 2 * day, now - 2 * day))

        # 2. Directory without source.mp4, 2 days old (past 24h results TTL -> should be deleted)
        dir_ephemeral_2d = tmp_path / "job_ephemeral_2d"
        dir_ephemeral_2d.mkdir()
        (dir_ephemeral_2d / "result.json").write_text("{}")
        os.utime(dir_ephemeral_2d, (now - 2 * day, now - 2 * day))

        # 3. Directory with source.mp4, 8 days old (past 7d retention window -> should be deleted)
        dir_retained_8d = tmp_path / "job_retained_8d"
        dir_retained_8d.mkdir()
        (dir_retained_8d / "source.mp4").write_bytes(b"video_bytes")
        (dir_retained_8d / "result.json").write_text("{}")
        os.utime(dir_retained_8d, (now - 8 * day, now - 8 * day))

        # 4. Fresh directory, 1 hour old (should not be deleted)
        dir_fresh = tmp_path / "job_fresh_1h"
        dir_fresh.mkdir()
        (dir_fresh / "result.json").write_text("{}")
        os.utime(dir_fresh, (now - 3600, now - 3600))

        # Run sweep
        removed = sweep_expired_results(
            results_dir=tmp_path,
            results_ttl_hours=24,
            video_retention_days=7,
        )

        assert "job_retained_2d" not in removed, "Retained video directory within 7 days must NOT be deleted"
        assert dir_retained_2d.exists(), "Retained video directory must exist on disk"

        assert "job_ephemeral_2d" in removed, "Ephemeral directory past 24h results TTL must be deleted"
        assert not dir_ephemeral_2d.exists()

        assert "job_retained_8d" in removed, "Directory past 7d video retention must be deleted"
        assert not dir_retained_8d.exists()

        assert "job_fresh_1h" not in removed, "Fresh directory must NOT be deleted"
        assert dir_fresh.exists()
