"""
Analysis API endpoints.
POST /api/v1/analyze  — Ingest video and start async analysis job.
GET  /api/v1/jobs/{job_id} — Poll job status or retrieve final analysis results.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Request, UploadFile

from backend.app.core.config import Settings, get_settings
from backend.app.schemas.analysis import AnalysisSubmitResponse
from backend.app.schemas.jobs import JobStatusResponse
from backend.app.services.job_manager import InMemoryJobManager
from backend.app.services.video_validator import VideoValidator, VideoValidationError, temp_video_file
from backend.app.services.pipeline_orchestrator import AnalysisPipelineOrchestrator

router = APIRouter()
logger = logging.getLogger(__name__)


def get_job_manager(request: Request) -> InMemoryJobManager:
    return request.app.state.job_manager


def get_orchestrator(request: Request) -> AnalysisPipelineOrchestrator:
    return request.app.state.orchestrator


@router.post("/analyze", response_model=AnalysisSubmitResponse, tags=["Analysis"])
async def submit_analysis(
    request: Request,
    background_tasks: BackgroundTasks,
    video: UploadFile = File(..., description="Video file (MP4 or QuickTime MOV, max 100 MB)"),
    fps: int = Form(default=60),
    camera_view: str = Form(default="UNSPECIFIED"),
    batsman_handedness: str = Form(default="UNKNOWN"),
    device_model: str | None = Form(default=None),
    settings: Settings = Depends(get_settings),
):
    validator = VideoValidator()

    # 1. Content type check
    content_type = video.content_type or "video/mp4"
    try:
        validator.validate_content_type(content_type)
    except VideoValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    # 2. Read bytes and check size
    content = await video.read()
    try:
        validator.validate_file_size(len(content))
    except VideoValidationError as exc:
        raise HTTPException(status_code=413, detail=str(exc))

    # 3. Create job
    video_id = uuid.uuid4()
    job_manager: InMemoryJobManager = get_job_manager(request)
    job = await job_manager.create_job(video_id, settings.inference_mode)
    job_id = str(job.job_id)

    context = {
        "batsman_handedness": batsman_handedness,
        "camera_view": camera_view,
        "fps": fps,
        "device_model": device_model,
        "filename": video.filename or "video.mp4",
        "file_size_bytes": len(content),
    }

    orchestrator: AnalysisPipelineOrchestrator = get_orchestrator(request)

    # 4. Background task execution with guaranteed temporary file cleanup
    async def run_pipeline():
        suffix = ".mov" if "quicktime" in content_type else ".mp4"
        async with temp_video_file(content, suffix=suffix) as tmp_path:
            await orchestrator.run(job_id, tmp_path, context)

    background_tasks.add_task(run_pipeline)

    return AnalysisSubmitResponse(
        job_id=job_id,
        video_id=str(video_id),
        status="QUEUED",
        message="Analysis job queued successfully.",
        poll_url=f"/api/v1/jobs/{job_id}",
    )


@router.get("/jobs/{job_id}", response_model=JobStatusResponse, tags=["Analysis"])
async def get_job_status(
    job_id: str,
    request: Request,
):
    job_manager: InMemoryJobManager = get_job_manager(request)
    job = await job_manager.get_job(job_id)
    if job is None:
        raise HTTPException(
            status_code=404,
            detail=f"Job '{job_id}' not found. It may have expired or the server was restarted.",
        )
    return JobStatusResponse(
        job_id=str(job.job_id),
        status=job.status,
        progress_pct=job.progress_pct,
        current_stage=job.current_stage,
        inference_mode=job.inference_mode,
        created_at=job.created_at,
        updated_at=job.updated_at,
        result=job.result,
        error_message=job.error_message,
    )

