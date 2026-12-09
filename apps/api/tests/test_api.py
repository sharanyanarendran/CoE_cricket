"""Unit and integration tests for CricLens FastAPI endpoints."""

import asyncio
from pathlib import Path
import pytest
from httpx import ASGITransport, AsyncClient

from criclens_api.main import app
from fixtures.synthetic_generator import SyntheticSwingGenerator


@pytest.mark.asyncio
async def test_health_check() -> None:
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        resp = await client.get("/healthz")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "healthy"
        assert data["app"] == "CricLens"


@pytest.mark.asyncio
async def test_submit_and_poll_analysis(tmp_path: Path) -> None:
    # 1. Render a real lightweight synthetic video file to upload
    gen = SyntheticSwingGenerator(height_cm=175.0, distance_m=5.0, total_frames=30)
    seq = gen.generate_sequence()
    video_path = str(tmp_path / "test_input.mp4")
    gen.render_to_video_file(seq, video_path)

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        # 2. POST /v1/analyses
        with open(video_path, "rb") as f:
            resp = await client.post(
                "/v1/analyses",
                files={"video": ("test_input.mp4", f, "video/mp4")},
                data={
                    "height_cm": "175.0",
                    "handedness": "right",
                    "age_band": "senior",
                    "fps": "30.0",
                },
            )
        assert resp.status_code == 202
        body = resp.json()
        assert "analysis_id" in body
        job_id = body["analysis_id"]

        # 3. Poll until completed (in-process queue executes in background)
        status_val = "pending"
        result_data = {}
        for _ in range(30):
            await asyncio.sleep(0.5)
            poll_resp = await client.get(f"/v1/analyses/{job_id}")
            assert poll_resp.status_code == 200
            result_data = poll_resp.json()
            status_val = result_data["status"]
            if status_val in ("completed", "failed"):
                break

        assert status_val == "completed", f"Job failed or timed out: {result_data.get('error')}"
        assert "phases" in result_data
        assert "result" in result_data
        assert "report" in result_data
        assert result_data["report"]["app_name"] == "CricLens"
        assert len(result_data["report"]["items"]) == 4

        # 4. Check overlay video endpoint
        overlay_resp = await client.get(f"/v1/analyses/{job_id}/overlay")
        assert overlay_resp.status_code == 200
        assert overlay_resp.headers["content-type"] == "video/mp4"
