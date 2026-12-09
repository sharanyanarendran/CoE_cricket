"""
Batch Net-Session API (SaaS Coach Bulk Processing Pipeline).

POST /api/v1/batch                  Submit 1..20 batting clips with per-clip player metadata
GET  /api/v1/batch                  List recent academy batch sessions
GET  /api/v1/batch/{batch_id}       Live batch status, per-clip results, and squad KPIs
GET  /api/v1/batch/{batch_id}/export.csv   Download squad session CSV report
"""

from __future__ import annotations

import asyncio
import csv
import io
import json
import logging
import uuid
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse

from backend.app.api.v1.analysis import _probe_duration, get_job_manager, get_orchestrator, require_api_key
from backend.app.core.config import Settings, get_settings
from backend.app.services.batch_manager import BatchManager
from backend.app.services.video_validator import VideoValidationError, VideoValidator, temp_video_file

router = APIRouter(prefix="/batch", tags=["Batch"])
logger = logging.getLogger(__name__)

MAX_BATCH_CLIPS = 20
_BATCH_SEMAPHORE = asyncio.Semaphore(2)


def get_batch_manager(request: Request) -> BatchManager:
    bm = getattr(request.app.state, "batch_manager", None)
    if bm is None:
        bm = BatchManager()
        request.app.state.batch_manager = bm
    return bm


@router.post("", dependencies=[Depends(require_api_key)])
async def submit_batch(
    request: Request,
    background_tasks: BackgroundTasks,
    videos: list[UploadFile] = File(..., description="1 to 20 MP4/MOV batting clips"),
    session_name: str = Form(default="Academy Net Session"),
    coach_name: str | None = Form(default=None),
    metadata_json: str | None = Form(default=None, description="Optional JSON array of per-clip metadata"),
    default_handedness: str = Form(default="RIGHT"),
    default_camera_view: str = Form(default="SIDE_ON_OFF_SIDE"),
    fps: int = Form(default=60),
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    if not videos:
        raise HTTPException(status_code=422, detail="At least one video file is required.")
    if len(videos) > MAX_BATCH_CLIPS:
        raise HTTPException(status_code=422, detail=f"Maximum {MAX_BATCH_CLIPS} clips per batch session.")

    per_clip_meta: list[dict[str, Any]] = []
    if metadata_json:
        try:
            parsed = json.loads(metadata_json)
            if isinstance(parsed, list):
                per_clip_meta = parsed
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=422, detail=f"Invalid metadata_json: {exc}")

    validator = VideoValidator()
    limit = min(settings.max_video_size_bytes, 104_857_600)
    jm = get_job_manager(request)
    orch = get_orchestrator(request)
    bm = get_batch_manager(request)

    prepared: list[tuple[str, bytes, str, dict[str, Any]]] = []
    clip_records: list[dict[str, Any]] = []

    for idx, video in enumerate(videos):
        content_type = video.content_type or "video/mp4"
        try:
            validator.validate_content_type(content_type)
        except VideoValidationError as exc:
            raise HTTPException(status_code=422, detail=f"Clip '{video.filename}': {exc}")

        chunks, total = [], 0
        while True:
            chunk = await video.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > limit:
                raise HTTPException(status_code=413, detail=f"Clip '{video.filename}' exceeds max size.")
            chunks.append(chunk)
        content = b"".join(chunks)
        if total == 0:
            raise HTTPException(status_code=422, detail=f"Clip '{video.filename}' is empty.")

        meta = per_clip_meta[idx] if idx < len(per_clip_meta) and isinstance(per_clip_meta[idx], dict) else {}
        player_id = (str(meta.get("player_id") or "").strip()) or None
        handedness = str(meta.get("batsman_handedness") or default_handedness or "RIGHT")
        camera_view = str(meta.get("camera_view") or default_camera_view or "SIDE_ON_OFF_SIDE")
        height_cm = meta.get("player_height_cm")
        if height_cm is not None:
            try:
                height_cm = float(height_cm)
            except (TypeError, ValueError):
                height_cm = None
        notes = (str(meta.get("notes") or "").strip()) or None

        video_id = uuid.uuid4()
        job = await jm.create_job(video_id, settings.inference_mode)
        job_id = str(job.job_id)

        ctx = {
            "player_id": player_id,
            "batsman_handedness": handedness,
            "camera_view": camera_view,
            "player_height_cm": height_cm,
            "fps": fps,
            "filename": video.filename or f"clip_{idx + 1}.mp4",
            "file_size_bytes": total,
        }
        suffix = ".mov" if "quicktime" in content_type else ".mp4"
        prepared.append((job_id, content, suffix, ctx))
        clip_records.append({
            "job_id": job_id,
            "filename": ctx["filename"],
            "player_id": player_id,
            "batsman_handedness": handedness,
            "camera_view": camera_view,
            "player_height_cm": height_cm,
            "notes": notes,
        })

    batch = bm.create_batch(session_name=session_name, coach_name=coach_name, clips=clip_records)

    async def run_batch_jobs():
        async def _run_one(jid: str, data: bytes, suf: str, context: dict[str, Any]):
            async with _BATCH_SEMAPHORE:
                async with temp_video_file(data, suffix=suf) as tmp_path:
                    if settings.inference_mode != "MOCK":
                        try:
                            validator.validate_duration(_probe_duration(tmp_path))
                        except VideoValidationError as exc:
                            await jm.update_job(jid, "FAILED", 0.0, "FAILED", error_message=f"INVALID_VIDEO: {exc}")
                            return
                    await orch.run(jid, tmp_path, context)

        await asyncio.gather(*[_run_one(*item) for item in prepared])

    background_tasks.add_task(run_batch_jobs)

    return {
        "batch_id": batch["batch_id"],
        "session_name": batch["session_name"],
        "total_clips": len(clip_records),
        "status": "QUEUED",
        "poll_url": f"/api/v1/batch/{batch['batch_id']}",
        "clips": [{"job_id": c["job_id"], "filename": c["filename"], "player_id": c["player_id"]} for c in clip_records],
    }


@router.get("", dependencies=[Depends(require_api_key)])
async def list_batches(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> list[dict[str, Any]]:
    bm = get_batch_manager(request)
    jm = get_job_manager(request)
    return await bm.list_batches(jm, settings)


@router.get("/{batch_id}", dependencies=[Depends(require_api_key)])
async def get_batch(
    batch_id: str,
    request: Request,
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    bm = get_batch_manager(request)
    jm = get_job_manager(request)
    view = await bm.get_batch_view(batch_id, jm, settings)
    if view is None:
        raise HTTPException(status_code=404, detail=f"Batch '{batch_id}' not found.")
    return view


@router.get("/{batch_id}/export.csv", dependencies=[Depends(require_api_key)])
async def export_batch_csv(
    batch_id: str,
    request: Request,
    settings: Settings = Depends(get_settings),
):
    bm = get_batch_manager(request)
    jm = get_job_manager(request)
    view = await bm.get_batch_view(batch_id, jm, settings)
    if view is None:
        raise HTTPException(status_code=404, detail=f"Batch '{batch_id}' not found.")

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "Player", "Clip", "Status", "Shot", "Shot Confidence",
        "Biomechanical Index", "Grade", "Pass", "Warn", "Fail",
        "Primary Issue", "Kinematic Sequence", "Latency (ms)", "Job ID",
    ])
    for c in view["clips"]:
        writer.writerow([
            c["player_id"], c["filename"], c["status"], c["shot_display"],
            f"{c['shot_confidence']:.2f}" if c["shot_confidence"] is not None else "",
            c["biomechanical_index"] if c["biomechanical_index"] is not None else "",
            c["grade"] or "", c["pass_count"], c["warn_count"], c["fail_count"],
            c["primary_issue"] or "", c["sequencing_pattern"] or "",
            c["latency_ms"] if c["latency_ms"] is not None else "", c["job_id"],
        ])
    buf.seek(0)
    safe_name = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in view["session_name"])[:40]
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="criclens_{safe_name}.csv"'},
    )
