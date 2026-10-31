"""Unit tests for video validation logic."""

from __future__ import annotations

import pytest

from backend.app.services.video_validator import VideoValidator, VideoValidationError


class TestVideoValidator:
    def setup_method(self):
        self.validator = VideoValidator()

    def test_accepts_mp4(self):
        self.validator.validate_content_type("video/mp4")

    def test_accepts_quicktime(self):
        self.validator.validate_content_type("video/quicktime")

    def test_rejects_avi(self):
        with pytest.raises(VideoValidationError, match="Unsupported content type"):
            self.validator.validate_content_type("video/avi")

    def test_rejects_empty_content_type(self):
        with pytest.raises(VideoValidationError):
            self.validator.validate_content_type("")

    def test_accepts_valid_file_size(self):
        self.validator.validate_file_size(50_000_000)

    def test_rejects_oversized_file(self):
        with pytest.raises(VideoValidationError, match="exceeds maximum"):
            self.validator.validate_file_size(200_000_000)

    def test_accepts_valid_duration(self):
        self.validator.validate_duration(5.0)

    def test_rejects_too_short(self):
        with pytest.raises(VideoValidationError, match="below minimum"):
            self.validator.validate_duration(0.5)

    def test_rejects_too_long(self):
        with pytest.raises(VideoValidationError, match="exceeds maximum"):
            self.validator.validate_duration(20.0)

    def test_boundary_minimum_duration(self):
        self.validator.validate_duration(1.5)

    def test_boundary_maximum_duration(self):
        self.validator.validate_duration(15.0)

