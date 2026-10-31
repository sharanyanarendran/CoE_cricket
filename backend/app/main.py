"""
CricLens FastAPI Application Entry Point.
Pair B ownership.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.core.config import get_settings
from backend.app.core.logging import configure_logging
from backend.app.services.job_manager import InMemoryJobManager
from backend.app.services.gemini_feedback_service import GeminiFeedbackService
from backend.app.services.pipeline_orchestrator import AnalysisPipelineOrchestrator
from backend.app.api.v1 import health, analysis, manifest

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    configure_logging(settings.debug)

    logger.info(f"Starting {settings.app_name} v{settings.app_version}")
    logger.info(f"Configured inference mode: {settings.inference_mode}")

    app.state.job_manager = InMemoryJobManager(ttl_minutes=settings.job_ttl_minutes)
    app.state.gemini_service = GeminiFeedbackService(
        api_key=settings.gemini_api_key,
        model=settings.gemini_model,
    )
    app.state.orchestrator = AnalysisPipelineOrchestrator(
        job_manager=app.state.job_manager,
        gemini_service=app.state.gemini_service,
        settings=settings,
    )

    yield

    logger.info("CricLens API shutting down.")


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="Cricket batting analysis API. Production architecture with typed contracts.",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    prefix = "/api/v1"
    app.include_router(health.router, prefix=prefix)
    app.include_router(analysis.router, prefix=prefix)
    app.include_router(manifest.router, prefix=prefix)

    return app


app = create_app()

