"""
Health check endpoint.
Provides observability into system status, inference mode, and Gemini configuration.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends

from backend.app.core.config import Settings, get_settings

router = APIRouter()


@router.get("/health", tags=["System"])
async def health_check(settings: Settings = Depends(get_settings)) -> dict:
    return {
        "status": "ok",
        "app_name": settings.app_name,
        "version": settings.app_version,
        "inference_mode": settings.inference_mode,
        "gemini_configured": bool(settings.gemini_api_key),
        "persistence_warning": (
            "Job state is held in process memory only. "
            "Restarting the server will clear all active and completed jobs. "
            "For production deployments, migrate to Redis/PostgreSQL."
        ),
    }

