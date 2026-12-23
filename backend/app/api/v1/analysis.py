"""
Analysis API.

POST /api/v1/analysis            submit video (+ player metadata, consent)   [primary]
GET  /api/v1/analysis/{id}       status / result
GET  /api/v1/analysis/{id}/overlay   skeleton-overlay MP4
GET  /api/v1/analysis/{id}/report    compact human-readable report (JSON)
POST /api/v1/analyze, GET /api/v1/jobs/{id}   legacy aliases kept for backward compatibility
"""

from __future__ import annotations

import json
import logging
import uuid
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse

from backend.app.core.config import Settings, get_settings
from backend.app.schemas.analysis import AnalysisSubmitResponse
from backend.app.schemas.jobs import JobStatusResponse
from backend.app.services.job_manager import InMemoryJobManager
from backend.app.services.pipeline_orchestrator import AnalysisPipelineOrchestrator, overlay_path, result_path, source_path
from backend.app.services.video_validator import VideoValidationError, VideoValidator, temp_video_file

router = APIRouter()
logger = logging.getLogger(__name__)

CameraView = Literal["SIDE_ON_OFF_SIDE", "SIDE_ON_LEG_SIDE", "FRONT_ON", "OBLIQUE_45", "UNSPECIFIED"]
Handedness = Literal["RIGHT", "LEFT", "UNKNOWN"]


def require_api_key(x_api_key: str | None = Header(default=None), settings: Settings = Depends(get_settings)) -> None:
    if settings.api_key and x_api_key != settings.api_key:
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")


def get_job_manager(request: Request) -> InMemoryJobManager:
    return request.app.state.job_manager


def get_orchestrator(request: Request) -> AnalysisPipelineOrchestrator:
    return request.app.state.orchestrator


def _probe_duration(path: Path) -> float:
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise VideoValidationError("Video could not be decoded.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    cap.release()
    if fps <= 0 or n <= 0:
        raise VideoValidationError("Video has no readable frames.")
    return n / fps


async def _submit(request: Request, background_tasks: BackgroundTasks, video: UploadFile, settings: Settings,
                  context: dict) -> AnalysisSubmitResponse:
    validator = VideoValidator()
    content_type = video.content_type or "video/mp4"
    try:
        validator.validate_content_type(content_type)
    except VideoValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    # Stream with a hard cap so an oversized upload cannot exhaust memory.
    limit = min(settings.max_video_size_bytes, 104_857_600)
    chunks, total = [], 0
    while True:
        chunk = await video.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > limit:
            raise HTTPException(status_code=413, detail=f"File exceeds maximum of {limit:,} bytes.")
        chunks.append(chunk)
    content = b"".join(chunks)
    if total == 0:
        raise HTTPException(status_code=422, detail="Empty upload.")

    jm = get_job_manager(request)
    video_id = uuid.uuid4()
    job = await jm.create_job(video_id, settings.inference_mode)
    job_id = str(job.job_id)
    context = {**context, "filename": video.filename or "video.mp4", "file_size_bytes": total}
    orch = get_orchestrator(request)

    async def run_pipeline():
        suffix = ".mov" if "quicktime" in content_type else ".mp4"
        async with temp_video_file(content, suffix=suffix) as tmp_path:  # deleted on exit, success or failure
            if settings.inference_mode != "MOCK":
                try:
                    validator.validate_duration(_probe_duration(tmp_path))
                except VideoValidationError as exc:
                    await jm.update_job(job_id, "FAILED", 0.0, "FAILED", error_message=f"INVALID_VIDEO: {exc}")
                    return
            await orch.run(job_id, tmp_path, context)

    background_tasks.add_task(run_pipeline)
    return AnalysisSubmitResponse(job_id=job_id, video_id=str(video_id), status="QUEUED",
                                  message="Analysis job queued successfully.", poll_url=f"/api/v1/analysis/{job_id}")


@router.post("/analysis", response_model=AnalysisSubmitResponse, tags=["Analysis"], dependencies=[Depends(require_api_key)])
async def submit_analysis_v2(
    request: Request,
    background_tasks: BackgroundTasks,
    video: UploadFile = File(..., description="MP4 or QuickTime MOV, max 100 MB"),
    player_height_cm: float | None = Form(default=None, ge=80, le=250),
    player_weight_kg: float | None = Form(default=None, ge=20, le=250),
    batsman_handedness: Handedness = Form(default="UNKNOWN"),
    camera_view: CameraView = Form(default="UNSPECIFIED"),
    player_id: str | None = Form(default=None, max_length=64),
    fps: int = Form(default=60),
    consent: bool = Form(default=False, description="User consent to process this video"),
    settings: Settings = Depends(get_settings),
):
    if settings.require_consent and not consent:
        raise HTTPException(status_code=422, detail="Consent is required to process video (consent=true).")
    ctx = {"player_height_cm": player_height_cm, "player_weight_kg": player_weight_kg,
           "batsman_handedness": batsman_handedness, "camera_view": camera_view, "player_id": player_id, "fps": fps}
    return await _submit(request, background_tasks, video, settings, ctx)


@router.post("/analyze", response_model=AnalysisSubmitResponse, tags=["Analysis"], dependencies=[Depends(require_api_key)])
async def submit_analysis(
    request: Request,
    background_tasks: BackgroundTasks,
    video: UploadFile = File(...),
    fps: int = Form(default=60),
    camera_view: str = Form(default="UNSPECIFIED"),
    batsman_handedness: str = Form(default="UNKNOWN"),
    player_id: str | None = Form(default=None, max_length=64),
    device_model: str | None = Form(default=None),
    settings: Settings = Depends(get_settings),
):
    norm_player = player_id.strip() if (player_id and player_id.strip()) else None
    ctx = {
        "batsman_handedness": batsman_handedness,
        "camera_view": camera_view,
        "fps": fps,
        "player_id": norm_player,
        "device_model": device_model,
    }
    return await _submit(request, background_tasks, video, settings, ctx)


async def _status(job_id: str, request: Request, settings: Settings) -> JobStatusResponse:
    job = await get_job_manager(request).get_job(job_id)
    if job is not None:
        return JobStatusResponse(
            job_id=str(job.job_id), status=job.status, progress_pct=job.progress_pct, current_stage=job.current_stage,
            inference_mode=job.inference_mode, created_at=job.created_at, updated_at=job.updated_at,
            result=job.result, error_message=job.error_message)
    p = result_path(settings, job_id) if _safe_id(job_id) else None
    if p and p.exists():  # survives restart
        from datetime import datetime, timezone

        res = json.loads(p.read_text())
        now = datetime.fromtimestamp(p.stat().st_mtime, timezone.utc)
        st = "ABSTAINED" if res.get("shot_result", {}).get("status") == "ABSTAIN" else "COMPLETED"
        return JobStatusResponse(job_id=job_id, status=st, progress_pct=100.0, current_stage=st,
                                 inference_mode=res.get("inference_mode", "MOCK"), created_at=now, updated_at=now, result=res)
    raise HTTPException(status_code=404, detail=f"Analysis '{job_id}' not found. It may have expired.")


def _safe_id(job_id: str) -> bool:
    try:
        uuid.UUID(job_id)
        return True
    except ValueError:
        return False


@router.get("/analysis/{job_id}", response_model=JobStatusResponse, tags=["Analysis"], dependencies=[Depends(require_api_key)])
async def get_analysis(job_id: str, request: Request, settings: Settings = Depends(get_settings)):
    return await _status(job_id, request, settings)


@router.get("/jobs/{job_id}", response_model=JobStatusResponse, tags=["Analysis"], dependencies=[Depends(require_api_key)])
async def get_job_status(job_id: str, request: Request, settings: Settings = Depends(get_settings)):
    return await _status(job_id, request, settings)


@router.get("/analysis/{job_id}/overlay", tags=["Analysis"], dependencies=[Depends(require_api_key)])
async def get_overlay(job_id: str, settings: Settings = Depends(get_settings)):
    if not _safe_id(job_id):
        raise HTTPException(status_code=404, detail="Not found.")
    p = overlay_path(settings, job_id)
    if not p.exists():
        raise HTTPException(status_code=404, detail="Overlay not available for this analysis.")
    return FileResponse(p, media_type="video/mp4", filename=f"criclens_{job_id}.mp4")


@router.get("/analysis/{job_id}/video", tags=["Analysis"], dependencies=[Depends(require_api_key)])
async def get_source_video(job_id: str, request: Request, settings: Settings = Depends(get_settings)):
    """Serve the original uploaded video with HTTP byte-range support for efficient seeking.

    Returns 206 Partial Content for Range requests, 200 for full requests,
    and 404 if the video was not retained (RETAIN_UPLOADED_VIDEO=False).
    """
    if not _safe_id(job_id):
        raise HTTPException(status_code=404, detail="Not found.")
    p = source_path(settings, job_id)
    if not p.exists():
        raise HTTPException(
            status_code=404,
            detail="Source video not available. It may not have been retained or the job has expired."
        )

    file_size = p.stat().st_size
    range_header = request.headers.get("range")

    if range_header:
        # Parse byte range: "bytes=start-end"
        import re
        from starlette.responses import StreamingResponse

        m = re.match(r"bytes=(?:(\d+)-(\d*)|-(\d+))$", range_header.strip())
        if not m:
            raise HTTPException(status_code=416, detail="Invalid Range header.")
        if m.group(3) is not None:
            suffix = int(m.group(3))
            start = max(0, file_size - suffix)
            end = file_size - 1
        else:
            start = int(m.group(1))
            end = int(m.group(2)) if m.group(2) else file_size - 1
            end = min(end, file_size - 1)
        if start > end or start >= file_size:
            raise HTTPException(
                status_code=416,
                detail=f"Range Not Satisfiable. File size: {file_size} bytes."
            )
        chunk_size = end - start + 1

        def _iter_file(path: Path, s: int, length: int, buf: int = 65536):
            with open(path, "rb") as fh:
                fh.seek(s)
                remaining = length
                while remaining > 0:
                    data = fh.read(min(buf, remaining))
                    if not data:
                        break
                    remaining -= len(data)
                    yield data

        return StreamingResponse(
            _iter_file(p, start, chunk_size),
            status_code=206,
            media_type="video/mp4",
            headers={
                "Content-Range": f"bytes {start}-{end}/{file_size}",
                "Content-Length": str(chunk_size),
                "Accept-Ranges": "bytes",
                "Cache-Control": "no-cache",
            },
        )

    # Full file response
    return FileResponse(
        p,
        media_type="video/mp4",
        headers={"Accept-Ranges": "bytes", "Content-Length": str(file_size)},
    )


@router.get("/analysis/{job_id}/report", tags=["Analysis"], dependencies=[Depends(require_api_key)])
async def get_report(job_id: str, request: Request, settings: Settings = Depends(get_settings)):
    st = await _status(job_id, request, settings)
    if st.result is None:
        raise HTTPException(status_code=409, detail=f"Analysis not complete (status={st.status}).")
    r = st.result
    shot = r.get("shot_result", {})
    a, fb = r.get("assessment", {}), r.get("feedback", {})
    return {
        "analysis_id": job_id,
        "status": st.status,
        "shot": {"status": shot.get("status"), "shot_id": shot.get("shot_id"), "display_name": shot.get("display_name"),
                 "confidence": shot.get("confidence"), "top_predictions": shot.get("top_predictions"),
                 "abstain_reason": shot.get("abstain_reason")},
        "player": r.get("player"),
        "checks": [{k: e.get(k) for k in ("display_name", "phase", "status", "measured_value", "unit", "expected_range",
                                          "deviation", "confidence", "evidence_timestamp_ms", "validation_status")}
                   for e in a.get("rule_evaluations", [])],
        "feedback": fb,
        "warnings": r.get("warnings", []),
        "model_versions": r.get("model_versions"),
        "timings_ms": r.get("timings_ms"),
        "disclaimers": [fb.get("unvalidated_rules_disclaimer"), fb.get("technique_score_disclaimer"),
                        r.get("biomechanics", {}).get("dimensionality_notice")],
    }


@router.get("/analysis/{job_id}/report.pdf", tags=["Analysis"], dependencies=[Depends(require_api_key)])
async def get_report_pdf(job_id: str, request: Request, settings: Settings = Depends(get_settings)):
    """Generate and download a 2-page executive PDF biomechanical & coaching dossier."""
    from fastapi.responses import Response
    from backend.app.services.pdf_report_service import generate_analysis_pdf

    st = await _status(job_id, request, settings)
    if st.result is None:
        raise HTTPException(status_code=409, detail=f"Analysis not complete (status={st.status}).")
    pdf_bytes = generate_analysis_pdf(job_id, st.result)
    shot = (st.result.get("shot_result") or {}).get("shot_id") or "analysis"
    player = ((st.result.get("player") or {}).get("player_id") or "batter").replace(" ", "_")
    fname = f"criclens_{player}_{shot}_{job_id[:8]}.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


@router.delete("/analysis/{job_id}", tags=["Privacy"], dependencies=[Depends(require_api_key)])
async def delete_analysis(job_id: str, request: Request, settings: Settings = Depends(get_settings)):
    """Privacy control: delete stored result + overlay for an analysis."""
    if not _safe_id(job_id):
        raise HTTPException(status_code=404, detail="Not found.")
    import shutil

    d = Path(settings.results_dir) / job_id
    existed = d.exists()
    shutil.rmtree(d, ignore_errors=True)
    jm = get_job_manager(request)
    async with jm._lock:  # noqa: SLF001
        existed = jm._jobs.pop(job_id, None) is not None or existed  # noqa: SLF001
    if not existed:
        raise HTTPException(status_code=404, detail="Not found.")
    return {"deleted": True}
