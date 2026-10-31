"""Pydantic v2 schemas for async job management."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field


JobStatus = Literal[
    "QUEUED",
    "VALIDATING_VIDEO",
    "EXTRACTING_FRAMES",
    "RECOGNIZING_SHOT",
    "ESTIMATING_POSE",
    "SEGMENTING_PHASES",
    "CALCULATING_BIOMECHANICS",
    "ASSESSING_TECHNIQUE",
    "GENERATING_FEEDBACK",
    "COMPLETED",
    "ABSTAINED",
    "FAILED",
]


class JobProgressUpdate(BaseModel):
    status: JobStatus
    progress_pct: float = Field(ge=0.0, le=100.0)
    message: str


class JobRecord(BaseModel):
    job_id: UUID
    video_id: UUID
    status: JobStatus = "QUEUED"
    progress_pct: float = 0.0
    current_stage: str = "QUEUED"
    inference_mode: Literal["MOCK", "PRODUCTION_LOCAL", "PRODUCTION_GPU"] = "MOCK"
    created_at: datetime
    updated_at: datetime
    expires_at: datetime
    result: dict[str, Any] | None = None
    error_message: str | None = None


class JobStatusResponse(BaseModel):
    job_id: str
    status: JobStatus
    progress_pct: float
    current_stage: str
    inference_mode: str
    created_at: datetime
    updated_at: datetime
    result: dict[str, Any] | None = None
    error_message: str | None = None

    # Documented limitation always included in every job status response
    persistence_disclaimer: str = (
        "Job state is held in process memory only. "
        "Restarting the server will clear all active and completed jobs. "
        "For production use, replace InMemoryJobManager with a persistent queue (e.g., Celery + Redis)."
    )
