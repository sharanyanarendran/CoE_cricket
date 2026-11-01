"""Configuration tests for the YOLO_WEIGHTS setting (default, env override, sync with the AI package)."""

from __future__ import annotations

import pytest

from ai.pose_estimation.weights import DEFAULT_YOLO_WEIGHTS
from backend.app.core.config import Settings


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    # Settings reads ".env" from the CWD; run from an empty dir so a developer's .env cannot leak in.
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("YOLO_WEIGHTS", raising=False)


class TestYoloWeightsSetting:
    def test_default_is_project_relative_provisioned_path(self):
        assert Settings().yolo_weights == "ai/models/weights/yolo11n-pose.pt"

    def test_default_in_sync_with_ai_package_constant(self):
        assert Settings().yolo_weights == DEFAULT_YOLO_WEIGHTS

    def test_env_var_override_preserved(self, monkeypatch):
        monkeypatch.setenv("YOLO_WEIGHTS", "/opt/models/custom-pose.pt")
        assert Settings().yolo_weights == "/opt/models/custom-pose.pt"

    def test_env_var_is_case_insensitive(self, monkeypatch):
        monkeypatch.setenv("yolo_weights", "custom/relative.pt")
        assert Settings().yolo_weights == "custom/relative.pt"

    def test_dotenv_override_preserved(self, tmp_path):
        (tmp_path / ".env").write_text("YOLO_WEIGHTS=from/dotenv.pt\n")
        assert Settings().yolo_weights == "from/dotenv.pt"

    def test_env_example_documents_same_default(self):
        from pathlib import Path

        text = (Path(__file__).resolve().parents[2] / ".env.example").read_text()
        assert f"YOLO_WEIGHTS={DEFAULT_YOLO_WEIGHTS}" in text
