"""
Tests for YOLO-Pose weight resolution / pre-flight verification (ai/pose_estimation/weights.py)
and the constructor ordering of YoloPoseEstimationService.

NOTE: the service-level tests substitute lightweight stand-ins for `cv2` and `ultralytics` in sys.modules
purely to verify CALL ORDERING (weights verified before any model init, no download fallback, resolved path
handed to the loader). They do NOT exercise real YOLO weight loading - that needs ultralytics + torch installed.
"""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path

import pytest

from ai.pose_estimation.weights import (
    DEFAULT_YOLO_WEIGHTS,
    PROJECT_ROOT,
    ModelWeightsMissingError,
    require_weights,
    resolve_weights_path,
)


class TestResolveWeightsPath:
    def test_project_root_is_repo_root(self):
        assert (PROJECT_ROOT / "ai" / "pose_estimation" / "weights.py").is_file()
        assert (PROJECT_ROOT / "configs" / "shot_manifest.json").is_file()

    def test_relative_resolves_against_project_root(self):
        assert resolve_weights_path("ai/models/weights/x.pt") == (PROJECT_ROOT / "ai/models/weights/x.pt").resolve()

    def test_relative_is_independent_of_cwd(self, tmp_path, monkeypatch):
        before = resolve_weights_path(DEFAULT_YOLO_WEIGHTS)
        monkeypatch.chdir(tmp_path)
        assert resolve_weights_path(DEFAULT_YOLO_WEIGHTS) == before
        assert str(tmp_path) not in str(before)

    def test_absolute_path_honoured(self, tmp_path):
        p = tmp_path / "custom.pt"
        assert resolve_weights_path(str(p)) == p

    def test_default_points_at_provisioned_location(self):
        assert DEFAULT_YOLO_WEIGHTS == "ai/models/weights/yolo11n-pose.pt"


class TestRequireWeights:
    def test_returns_resolved_path_when_file_present(self, tmp_path):
        p = tmp_path / "w.pt"
        p.write_bytes(b"x" * 16)
        assert require_weights(p) == p

    def test_missing_raises_actionable_error(self, tmp_path):
        missing = tmp_path / "nope.pt"
        with pytest.raises(ModelWeightsMissingError) as ei:
            require_weights(missing)
        msg = str(ei.value)
        assert "does not exist" in msg
        assert "scripts/provision_weights.py" in msg
        assert "YOLO_WEIGHTS" in msg
        assert "will not auto-download" in msg and "mock" in msg

    def test_error_is_a_filenotfounderror(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            require_weights(tmp_path / "nope.pt")

    def test_relative_missing_path_is_reported_repo_relative(self):
        with pytest.raises(ModelWeightsMissingError) as ei:
            require_weights("ai/models/weights/definitely_not_here.pt")
        assert "'ai/models/weights/definitely_not_here.pt'" in str(ei.value)
        assert str(Path.home()) not in str(ei.value)  # no absolute machine path leaked for in-repo paths

    def test_empty_file_rejected(self, tmp_path):
        p = tmp_path / "empty.pt"
        p.write_bytes(b"")
        with pytest.raises(ModelWeightsMissingError, match="empty file"):
            require_weights(p)

    def test_directory_rejected(self, tmp_path):
        with pytest.raises(ModelWeightsMissingError, match="directory"):
            require_weights(tmp_path)


@pytest.fixture
def service_module(monkeypatch):
    """Import yolo_pose with stand-ins for cv2/ultralytics; record any model-init attempts."""
    calls: list[str] = []

    class _FakeInner:
        kpt_shape = [17, 3]

    class _FakeYOLO:
        def __init__(self, path):
            calls.append(path)
            self.model = _FakeInner()

    fake_ultra = types.ModuleType("ultralytics")
    fake_ultra.YOLO = _FakeYOLO
    monkeypatch.setitem(sys.modules, "cv2", types.ModuleType("cv2"))
    monkeypatch.setitem(sys.modules, "ultralytics", fake_ultra)
    monkeypatch.delitem(sys.modules, "ai.pose_estimation.yolo_pose", raising=False)
    mod = importlib.import_module("ai.pose_estimation.yolo_pose")
    yield mod, calls
    sys.modules.pop("ai.pose_estimation.yolo_pose", None)


class TestServiceConstructorOrdering:
    def test_missing_weights_fail_before_any_model_init(self, service_module, tmp_path):
        mod, calls = service_module
        with pytest.raises(ModelWeightsMissingError):
            mod.YoloPoseEstimationService(weights=str(tmp_path / "missing.pt"))
        assert calls == [], "YOLO() must never be called (it would auto-download) when weights are missing"

    def test_missing_default_weights_fail_before_any_model_init(self, service_module, monkeypatch, tmp_path):
        mod, calls = service_module
        monkeypatch.setattr("ai.pose_estimation.yolo_pose.require_weights",
                            lambda w: require_weights(tmp_path / "absent-default.pt"))
        with pytest.raises(ModelWeightsMissingError):
            mod.YoloPoseEstimationService()
        assert calls == []

    def test_loader_receives_resolved_absolute_path(self, service_module, tmp_path):
        mod, calls = service_module
        w = tmp_path / "ok.pt"
        w.write_bytes(b"x" * 8)
        mod.YoloPoseEstimationService(weights=str(w))
        assert calls == [str(w)]

    def test_relative_weights_passed_to_loader_as_root_anchored_path(self, service_module, tmp_path, monkeypatch):
        mod, calls = service_module
        rel = "ai/models/weights/_tmp_test_weights.pt"
        target = PROJECT_ROOT / rel
        target.write_bytes(b"x" * 8)
        try:
            monkeypatch.chdir(tmp_path)  # CWD must not matter
            mod.YoloPoseEstimationService(weights=rel)
        finally:
            target.unlink(missing_ok=True)
        assert calls == [str(target.resolve())]

    def test_default_argument_is_shared_constant(self, service_module):
        mod, _ = service_module
        import inspect

        assert inspect.signature(mod.YoloPoseEstimationService.__init__).parameters["weights"].default \
            == DEFAULT_YOLO_WEIGHTS
