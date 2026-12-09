"""
CricLens FastAPI Application Entry Point.
Pair B ownership.
"""

from __future__ import annotations

import asyncio
import logging
import shutil
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.core.config import get_settings
from backend.app.core.logging import configure_logging
from backend.app.services.job_manager import InMemoryJobManager
from backend.app.services.gemini_feedback_service import GeminiFeedbackService
from backend.app.services.pipeline_orchestrator import AnalysisPipelineOrchestrator
from backend.app.api.v1 import health, analysis, manifest, history, batch
from backend.app.services.history_service import HistoryService
from backend.app.services.batch_manager import BatchManager

logger = logging.getLogger(__name__)


def sweep_expired_results(results_dir: str | Path, results_ttl_hours: int = 24, video_retention_days: int = 7) -> list[str]:
    """Sweeps results directory applying video retention lifecycle rules.

    - Directories with a source.mp4: retained for video_retention_days (default 7 days).
    - Directories without source.mp4: deleted after results_ttl_hours (default 24 hours).
    Returns list of removed directory names.
    """
    removed = []
    root = Path(results_dir)
    if not root.exists():
        return removed
    now = time.time()
    result_cutoff = now - results_ttl_hours * 3600
    video_retention_cutoff = now - video_retention_days * 86400
    for d in root.iterdir():
        if not d.is_dir():
            continue
        dir_mtime = d.stat().st_mtime
        source_vid = d / "source.mp4"
        if source_vid.exists():
            # Source video is retained — only delete if the full video retention window has elapsed
            if dir_mtime < video_retention_cutoff:
                shutil.rmtree(d, ignore_errors=True)
                removed.append(d.name)
                logger.info("Cleanup: removed retained job dir %s (past video_retention_days)", d.name)
        elif dir_mtime < result_cutoff:
            # No video retained — apply standard results TTL
            shutil.rmtree(d, ignore_errors=True)
            removed.append(d.name)
    return removed


async def _cleanup_loop(app: FastAPI, settings) -> None:
    """Periodically delete stored results/overlays older than RESULTS_TTL_HOURS and evict expired jobs."""
    while True:
        try:
            await app.state.job_manager.evict_expired_jobs()
            sweep_expired_results(
                settings.results_dir,
                results_ttl_hours=settings.results_ttl_hours,
                video_retention_days=getattr(settings, "video_retention_days", 7),
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("cleanup error: %r", exc)
        await asyncio.sleep(getattr(settings, "cleanup_interval_seconds", 600))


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
        timeout_seconds=settings.gemini_timeout_seconds,
    )
    app.state.history_service = None
    if getattr(settings, "history_enabled", True):
        app.state.history_service = HistoryService(db_path=settings.history_db_path)
    app.state.batch_manager = BatchManager()

    app.state.orchestrator = AnalysisPipelineOrchestrator(
        job_manager=app.state.job_manager,
        gemini_service=app.state.gemini_service,
        settings=settings,
        history_service=app.state.history_service,
    )

    cleanup = asyncio.create_task(_cleanup_loop(app, settings))
    yield
    cleanup.cancel()

    logger.info("CricLens API shutting down.")


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="Cricket batting analysis API. Production architecture with typed contracts.",
        lifespan=lifespan,
    )

    hits: dict[str, deque] = defaultdict(deque)

    @app.middleware("http")
    async def rate_limit(request: Request, call_next):
        """Sliding-window limit per client IP on upload endpoints."""
        if request.method == "POST" and request.url.path.startswith("/api/v1/analy") and settings.rate_limit_per_minute > 0:
            ip = request.client.host if request.client else "unknown"
            now = time.monotonic()
            q = hits[ip]
            while q and now - q[0] > 60:
                q.popleft()
            if len(q) >= settings.rate_limit_per_minute:
                return JSONResponse({"detail": "Rate limit exceeded. Try again shortly."}, status_code=429,
                                    headers={"Retry-After": "30"})
            q.append(now)
        return await call_next(request)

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
    app.include_router(history.router, prefix=prefix)
    app.include_router(batch.router, prefix=prefix)

    # ── Ghost Overlay: serve canonical benchmark profiles ──────────────────
    from fastapi.responses import FileResponse
    from fastapi import HTTPException

    _BENCHMARK_PATH = Path(__file__).resolve().parents[2] / "data" / "benchmarks" / "canonical_kinematic_profiles.json"

    @app.get("/api/v1/benchmarks/kinematic-profiles", include_in_schema=True,
             summary="Canonical kinematic profiles for Ghost Overlay DTW comparison")
    async def get_kinematic_profiles():
        if not _BENCHMARK_PATH.exists():
            raise HTTPException(status_code=404, detail="Benchmark profiles not found.")
        return FileResponse(str(_BENCHMARK_PATH), media_type="application/json")

    static_dir = Path(__file__).resolve().parent / "static"
    if static_dir.exists():
        from fastapi.staticfiles import StaticFiles

        @app.get("/", include_in_schema=False)
        async def serve_home():
            home = static_dir / "home.html"
            return FileResponse(str(home if home.exists() else static_dir / "index.html"))

        @app.get("/lab", include_in_schema=False)
        async def serve_lab():
            return FileResponse(str(static_dir / "index.html"))

        @app.get("/batch", include_in_schema=False)
        async def serve_batch():
            return FileResponse(str(static_dir / "batch.html"))

        @app.get("/history", include_in_schema=False)
        async def serve_history():
            return FileResponse(str(static_dir / "history.html"))

        app.mount("/", StaticFiles(directory=str(static_dir), html=True), name="static")

    return app


app = create_app()

