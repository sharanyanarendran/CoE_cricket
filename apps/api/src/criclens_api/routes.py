"""FastAPI route handlers for CricLens API."""

from pathlib import Path
import shutil
from typing import Any, Dict, Optional
import uuid

from fastapi import (
    APIRouter,
    File,
    Form,
    HTTPException,
    Request,
    UploadFile,
    status,
)
from fastapi.responses import FileResponse, JSONResponse

from criclens_api.queue import JobQueue
from criclens_contracts.constants import APP_NAME
from criclens_contracts.models import (
    AgeBand,
    CameraView,
    CaptureMetadata,
    Handedness,
)
from criclens_contracts.version import CONTRACT_VERSION

router = APIRouter()
UPLOAD_DIR = Path("storage/uploads")


def get_queue(request: Request) -> JobQueue:
    """Helper to extract JobQueue abstraction from application state, initializing if needed."""
    queue = getattr(request.app.state, "job_queue", None)
    if not isinstance(queue, JobQueue):
        from criclens_api.composition_root import create_composition_root
        from criclens_api.queue import InProcessJobQueue
        import os

        perception, assessment, new_queue = create_composition_root(
            perception_backend=os.getenv("POSE_BACKEND", "synthetic"),
            assessment_model=os.getenv("ASSESSMENT_MODEL", "xgboost"),
        )
        request.app.state.perception_service = perception
        request.app.state.assessment_service = assessment
        request.app.state.job_queue = new_queue
        if isinstance(new_queue, InProcessJobQueue):
            new_queue.start_worker()
        return new_queue
    return queue


@router.get("/healthz", tags=["System"])
def health_check() -> Dict[str, str]:
    """Basic service health check."""
    return {
        "status": "healthy",
        "app": APP_NAME,
        "version": CONTRACT_VERSION,
    }


@router.post(
    "/v1/analyses",
    status_code=status.HTTP_202_ACCEPTED,
    tags=["Analysis"],
)
async def submit_analysis(
    request: Request,
    video: UploadFile = File(...),
    height_cm: Optional[float] = Form(default=None),
    age_band: AgeBand = Form(default="open"),
    handedness: Handedness = Form(default="right"),
    camera_view: CameraView = Form(default="off_side_side_on"),
    fps: float = Form(default=30.0),
) -> Dict[str, Any]:
    """Submits a side-on cricket video for pose estimation, segmentation, and biomechanical assessment."""
    queue = get_queue(request)

    # Save video to storage
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    temp_filename = f"{uuid.uuid4()}_{video.filename or 'upload.mp4'}"
    local_path = UPLOAD_DIR / temp_filename

    try:
        with open(local_path, "wb") as buffer:
            shutil.copyfileobj(video.file, buffer)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to persist video upload: {e}",
        )
    finally:
        await video.close()

    try:
        metadata = CaptureMetadata(
            height_cm=height_cm,
            age_band=age_band,
            handedness=handedness,
            camera_view=camera_view,
            fps=fps,
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Invalid capture metadata: {e}",
        )

    job_id = queue.enqueue(str(local_path), metadata)
    return {
        "analysis_id": job_id,
        "status": "pending",
        "message": "Video successfully enqueued for cover drive analysis.",
    }


@router.get("/v1/analyses/{analysis_id}", tags=["Analysis"])
def get_analysis_status(request: Request, analysis_id: str) -> Dict[str, Any]:
    """Retrieves current processing status, biomechanical phases, and coach feedback."""
    queue = get_queue(request)
    job = queue.get_job(analysis_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Analysis with ID '{analysis_id}' was not found.",
        )

    response: Dict[str, Any] = {
        "analysis_id": job.id,
        "status": job.status,
        "created_at": job.created_at,
        "metadata": job.metadata.model_dump(),
    }

    if job.status == "failed":
        response["error"] = job.error_message
    elif job.status == "completed":
        response["phases"] = job.segmentation.model_dump() if job.segmentation else None
        response["features"] = (
            {k: v.model_dump() for k, v in job.feature_bundle.features.items()}
            if job.feature_bundle
            else {}
        )
        response["result"] = (
            job.assessment_result.model_dump() if job.assessment_result else None
        )
        response["report"] = (
            job.feedback_report.model_dump() if job.feedback_report else None
        )
        response["overlay_available"] = bool(job.overlay_path and Path(job.overlay_path).exists())

    return response


@router.get("/v1/analyses/{analysis_id}/overlay", tags=["Analysis"])
def get_overlay_video(request: Request, analysis_id: str) -> FileResponse:
    """Streams the rendered skeleton and phase overlay MP4 video."""
    queue = get_queue(request)
    job = queue.get_job(analysis_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Analysis not found")

    if not job.overlay_path or not Path(job.overlay_path).exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Overlay video not yet generated or unavailable.",
        )

    return FileResponse(
        path=job.overlay_path,
        media_type="video/mp4",
        filename=f"criclens_overlay_{analysis_id}.mp4",
    )
