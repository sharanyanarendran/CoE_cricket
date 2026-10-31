"""
InMemoryJobManager: Thread-safe async job state machine.

DOCUMENTED LIMITATIONS:
- Jobs exist only in process memory. A server restart clears all jobs.
- Not suitable for multi-process or multi-node deployment.
- Production upgrade path: Replace with Celery workers + Redis + PostgreSQL job store.
- Maximum concurrent jobs are configurable but not enforced across processes.

For the initial development version, in-memory storage is acceptable.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

from backend.app.schemas.jobs import JobRecord, JobStatus

logger = logging.getLogger(__name__)


def _now() -> datetime:
    return datetime.now(timezone.utc)


class InMemoryJobManager:
    """
    Concurrency-safe in-memory job repository using asyncio.Lock.

    Limitations (see module docstring):
    - In-memory only. Jobs are lost on restart.
    - Single-process only.
    """

    def __init__(self, ttl_minutes: int = 60):
        self._jobs: dict[str, JobRecord] = {}
        self._lock = asyncio.Lock()
        self._ttl = timedelta(minutes=ttl_minutes)
        logger.warning(
            "InMemoryJobManager initialized. "
            "LIMITATION: Job state is process-local and will be lost on restart. "
            "See docs/architecture.md for the production upgrade path."
        )

    async def create_job(self, video_id: uuid.UUID, inference_mode: str) -> JobRecord:
        job_id = uuid.uuid4()
        now = _now()
        record = JobRecord(
            job_id=job_id,
            video_id=video_id,
            status="QUEUED",
            progress_pct=0.0,
            current_stage="QUEUED",
            inference_mode=inference_mode,
            created_at=now,
            updated_at=now,
            expires_at=now + self._ttl,
        )
        async with self._lock:
            self._jobs[str(job_id)] = record
        logger.info(f"Job {job_id} created (video_id={video_id})")
        return record

    async def get_job(self, job_id: str) -> JobRecord | None:
        async with self._lock:
            return self._jobs.get(job_id)

    async def update_job(
        self,
        job_id: str,
        status: JobStatus,
        progress_pct: float,
        stage: str,
        result: dict[str, Any] | None = None,
        error_message: str | None = None,
    ) -> None:
        async with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                logger.warning(f"Attempted to update non-existent job {job_id}")
                return
            record.status = status
            record.progress_pct = progress_pct
            record.current_stage = stage
            record.updated_at = _now()
            if result is not None:
                record.result = result
            if error_message is not None:
                record.error_message = error_message

    async def evict_expired_jobs(self) -> int:
        """Remove expired jobs. Returns count of evicted jobs."""
        now = _now()
        async with self._lock:
            expired = [jid for jid, r in self._jobs.items() if r.expires_at < now]
            for jid in expired:
                del self._jobs[jid]
        if expired:
            logger.info(f"Evicted {len(expired)} expired jobs.")
        return len(expired)

    async def list_jobs(self) -> list[JobRecord]:
        async with self._lock:
            return list(self._jobs.values())
