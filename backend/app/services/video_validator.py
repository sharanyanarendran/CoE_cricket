"""
Video validation and temporary file lifecycle management.
Ensures uploaded videos conform to size, duration, and format constraints.
Guarantees temp file cleanup on completion or failure.
"""

from __future__ import annotations

import logging
import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator

import aiofiles

logger = logging.getLogger(__name__)

ALLOWED_MIME_TYPES = {"video/mp4", "video/quicktime"}
MAX_SIZE_BYTES = 104_857_600  # 100 MB
MIN_DURATION_SECONDS = 0.8
MAX_DURATION_SECONDS = 15.0


class VideoValidationError(Exception):
    """Raised when a video fails validation."""
    pass


class VideoValidator:
    """Validates uploaded video files against CricLens ingestion constraints."""

    def validate_content_type(self, content_type: str) -> None:
        if content_type not in ALLOWED_MIME_TYPES:
            raise VideoValidationError(
                f"Unsupported content type '{content_type}'. "
                f"Accepted: {sorted(ALLOWED_MIME_TYPES)}"
            )

    def validate_file_size(self, size_bytes: int) -> None:
        if size_bytes > MAX_SIZE_BYTES:
            raise VideoValidationError(
                f"File size {size_bytes:,} bytes exceeds maximum of {MAX_SIZE_BYTES:,} bytes (100 MB)."
            )

    def validate_duration(self, duration_seconds: float) -> None:
        if duration_seconds < MIN_DURATION_SECONDS:
            raise VideoValidationError(
                f"Video duration {duration_seconds:.2f}s is below minimum of {MIN_DURATION_SECONDS}s."
            )
        if duration_seconds > MAX_DURATION_SECONDS:
            raise VideoValidationError(
                f"Video duration {duration_seconds:.2f}s exceeds maximum of {MAX_DURATION_SECONDS}s."
            )


@asynccontextmanager
async def temp_video_file(
    content: bytes,
    suffix: str = ".mp4",
) -> AsyncGenerator[Path, None]:
    """
    Context manager that writes video bytes to a temp file and guarantees cleanup.
    The file is deleted whether the block succeeds or raises an exception.
    """
    tmp_path = None
    try:
        fd, tmp_path_str = tempfile.mkstemp(suffix=suffix, prefix="criclens_")
        os.close(fd)
        tmp_path = Path(tmp_path_str)
        async with aiofiles.open(tmp_path, "wb") as f:
            await f.write(content)
        logger.debug(f"Temp video written to {tmp_path}")
        yield tmp_path
    finally:
        if tmp_path and tmp_path.exists():
            tmp_path.unlink()
            logger.debug(f"Temp video deleted: {tmp_path}")
