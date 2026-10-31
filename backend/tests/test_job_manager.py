"""Tests for InMemoryJobManager."""

from __future__ import annotations

import asyncio
import uuid
import pytest

from backend.app.services.job_manager import InMemoryJobManager


class TestInMemoryJobManager:
    def setup_method(self):
        self.manager = InMemoryJobManager(ttl_minutes=60)

    @pytest.mark.asyncio
    async def test_create_job(self):
        video_id = uuid.uuid4()
        job = await self.manager.create_job(video_id, "MOCK")
        assert job.status == "QUEUED"
        assert job.video_id == video_id
        assert job.inference_mode == "MOCK"

    @pytest.mark.asyncio
    async def test_get_existing_job(self):
        video_id = uuid.uuid4()
        job = await self.manager.create_job(video_id, "MOCK")
        retrieved = await self.manager.get_job(str(job.job_id))
        assert retrieved is not None
        assert retrieved.job_id == job.job_id

    @pytest.mark.asyncio
    async def test_get_nonexistent_job_returns_none(self):
        result = await self.manager.get_job("non-existent-id")
        assert result is None

    @pytest.mark.asyncio
    async def test_update_job_status(self):
        video_id = uuid.uuid4()
        job = await self.manager.create_job(video_id, "MOCK")
        await self.manager.update_job(
            str(job.job_id), "COMPLETED", 100.0, "COMPLETED", result={"test": True}
        )
        updated = await self.manager.get_job(str(job.job_id))
        assert updated is not None
        assert updated.status == "COMPLETED"
        assert updated.progress_pct == 100.0
        assert updated.result == {"test": True}

