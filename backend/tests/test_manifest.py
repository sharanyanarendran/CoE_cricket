"""Tests for the shot manifest endpoint."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend.app.main import create_app


@pytest.fixture
def client():
    app = create_app()
    with TestClient(app) as c:
        yield c


class TestManifestEndpoint:
    def test_manifest_returns_200(self, client):
        response = client.get("/api/v1/shots/manifest")
        assert response.status_code == 200

    def test_manifest_contains_shots(self, client):
        response = client.get("/api/v1/shots/manifest")
        data = response.json()
        assert "shots" in data
        assert len(data["shots"]) > 0

    def test_manifest_shots_have_coverage_status(self, client):
        response = client.get("/api/v1/shots/manifest")
        shots = response.json()["shots"]
        for shot in shots:
            assert "coverage" in shot
            assert "coverage_status" in shot["coverage"]
            assert "minimum_confidence_threshold" in shot["coverage"]

    def test_manifest_has_version(self, client):
        response = client.get("/api/v1/shots/manifest")
        data = response.json()
        assert "manifest_version" in data

