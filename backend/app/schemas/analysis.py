"""Pydantic v2 schemas for analysis requests and responses."""

from __future__ import annotations

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field


class AnalysisRequest(BaseModel):
    """
    Metadata submitted alongside the video upload.
    The actual video binary is received as a multipart file upload.
    """
    fps: Literal[30, 60, 120] = 60
    camera_view: Literal[
        "SIDE_ON_OFF_SIDE", "SIDE_ON_LEG_SIDE", "FRONT_ON", "OBLIQUE_45", "UNSPECIFIED"
    ] = "UNSPECIFIED"
    batsman_handedness: Literal["RIGHT", "LEFT", "UNKNOWN"] = "UNKNOWN"
    player_id: str | None = None
    device_model: str | None = None


class AnalysisSubmitResponse(BaseModel):
    job_id: str
    video_id: str
    status: str = "QUEUED"
    message: str = "Analysis job queued successfully."
    poll_url: str
