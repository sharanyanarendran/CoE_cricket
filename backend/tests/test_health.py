"""Integration tests for the health endpoint."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend.app.main import create_app


@pytest.fixture
def client():
    app = create_app()
    with TestClient(app) as c:
        yield c


class TestHealthEndpoint:
    def test_health_returns_200(self, client):
        response = client.get("/api/v1/health")
        assert response.status_code == 200

    def test_health_response_structure(self, client):
        response = client.get("/api/v1/health")
        data = response.json()
        assert data["status"] == "ok"
        assert "inference_mode" in data
        assert "gemini_configured" in data
        assert "persistence_warning" in data

    def test_inference_mode_is_mock_by_default(self, client):
        response = client.get("/api/v1/health")
        data = response.json()
        assert data["inference_mode"] == "MOCK"

    def test_gemini_not_configured_without_api_key(self, client):
        response = client.get("/api/v1/health")
        data = response.json()
        assert data["gemini_configured"] is False

