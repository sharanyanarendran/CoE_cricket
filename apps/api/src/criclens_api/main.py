"""FastAPI entry point and lifecycle manager for CricLens."""

from contextlib import asynccontextmanager
import logging
import os
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from criclens_api.composition_root import create_composition_root
from criclens_api.queue import InProcessJobQueue
from criclens_api.routes import router
from criclens_contracts.constants import APP_NAME
from criclens_contracts.version import CONTRACT_VERSION

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("criclens_api")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Manages application lifecycle: initializes composition root and background queue."""
    pose_backend = os.getenv("POSE_BACKEND", "mediapipe")
    assess_model = os.getenv("ASSESSMENT_MODEL", "xgboost")

    perception, assessment, queue = create_composition_root(
        perception_backend=pose_backend,
        assessment_model=assess_model,
        storage_dir=os.getenv("STORAGE_DIR", "storage/overlays"),
    )

    app.state.perception_service = perception
    app.state.assessment_service = assessment
    app.state.job_queue = queue

    if isinstance(queue, InProcessJobQueue):
        queue.start_worker()

    logger.info("CricLens API started successfully (version %s)", CONTRACT_VERSION)
    try:
        yield
    finally:
        if isinstance(queue, InProcessJobQueue):
            await queue.stop_worker()
        logger.info("CricLens API shutdown complete.")


app = FastAPI(
    title=f"{APP_NAME} Biomechanical Assessment API",
    description="Explainable computer vision and biomechanical coaching analysis for cricket strokes.",
    version=CONTRACT_VERSION,
    lifespan=lifespan,
)

# Enable CORS for local Vite and Docker web environments
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)
