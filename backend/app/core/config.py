"""
CricLens Backend Configuration.
All secrets are loaded from environment variables. Never hardcoded.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # Application
    app_name: str = "CricLens API"
    app_version: str = "0.1.0"
    debug: bool = False

    # Inference Mode
    inference_mode: Literal["MOCK", "PRODUCTION_LOCAL", "PRODUCTION_GPU"] = "MOCK"

    # Gemini API — server-side only. Never sent to mobile client.
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-2.5-flash"
    gemini_timeout_seconds: float = 30.0

    # Real inference
    ai_device: str | None = None  # None = auto (cuda > mps > cpu)
    # Project-root-relative (resolved by ai.pose_estimation.weights, not the CWD). Override with YOLO_WEIGHTS.
    # Keep in sync with ai.pose_estimation.weights.DEFAULT_YOLO_WEIGHTS. Provision: scripts/provision_weights.py
    yolo_weights: str = "ai/models/weights/yolo11n-pose.pt"
    pose_max_frames: int = 360
    pose_imgsz: int = 640
    shot_abstain_threshold: float | None = None  # None = per-shot manifest threshold
    results_dir: str = "data/results"
    results_ttl_hours: int = 24
    pipeline_timeout_seconds: float = 300.0

    # Security / privacy
    api_key: str | None = None  # if set, clients must send X-API-Key
    rate_limit_per_minute: int = 30
    require_consent: bool = True

    # Job Management
    job_ttl_minutes: int = 60
    max_concurrent_jobs: int = 10

    # Video Validation
    max_video_size_bytes: int = 104_857_600  # 100 MB
    min_video_duration_seconds: float = 1.5
    max_video_duration_seconds: float = 15.0

    # Temp file cleanup
    temp_dir: str = "/tmp/criclens"

    # Video Retention (Stage 2 — Video Playback with Pose Overlay)
    # When True, the original uploaded video is copied to data/results/<job_id>/source.mp4
    # so the interactive Canvas player can serve it as the primary source.
    # Set to False only if disk space is very constrained; overlay.mp4 will be used as fallback.
    retain_uploaded_video: bool = True

    # Cleanup lifecycle — directories whose source.mp4 is still retained are never deleted
    # until their retention window expires.
    cleanup_interval_seconds: int = 600  # 10 minutes between cleanup sweeps
    video_retention_days: int = 7        # Source video kept this many days after analysis

    # History & Performance Tracking (Stage 3)
    history_enabled: bool = True
    history_db_path: str = "data/criclens_history.db"
    history_retention_days: int = 30

    # CORS
    allowed_origins: list[str] = ["http://localhost:3000", "http://localhost:8081"]


@lru_cache
def get_settings() -> Settings:
    return Settings()
