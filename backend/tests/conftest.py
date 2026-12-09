"""
Pytest configuration for backend integration tests.
Ensures unit/integration tests run isolated from local developer .env files.
"""

from __future__ import annotations

import pytest
from backend.app.core.config import get_settings


@pytest.fixture(autouse=True)
def _isolate_test_environment(monkeypatch):
    """Ensure tests run with default test settings unless explicitly configured."""
    monkeypatch.setenv("INFERENCE_MODE", "MOCK")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
