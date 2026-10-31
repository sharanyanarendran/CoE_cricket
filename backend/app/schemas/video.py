"""Pydantic v2 schema for video metadata — mirrors contracts/video.schema.json."""

from __future__ import annotations

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field, model_validator


class Resolution(BaseModel):
    width: int = Field(ge=480)
    height: int = Field(ge=480)


class VideoMetadata(BaseModel):
    video_id: UUID
    filename: str
    mime_type: Literal["video/mp4", "video/quicktime"]
    fps: Literal[30, 60, 120]
    duration_seconds: float = Field(ge=1.5, le=15.0)
    resolution: Resolution
    file_size_bytes: int | None = Field(default=None, le=104_857_600)
    camera_view: Literal[
        "SIDE_ON_OFF_SIDE", "SIDE_ON_LEG_SIDE", "FRONT_ON", "OBLIQUE_45", "UNSPECIFIED"
    ] = "UNSPECIFIED"
    batsman_handedness: Literal["RIGHT", "LEFT", "UNKNOWN"] = "UNKNOWN"
    submitted_at: datetime
    device_model: str | None = None
