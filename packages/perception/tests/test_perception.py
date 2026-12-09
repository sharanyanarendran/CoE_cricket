"""Unit and integration tests for criclens_perception."""

import os
from pathlib import Path
import pytest

from criclens_contracts.models import CaptureMetadata
from criclens_perception.backends.registry import get_backend, list_backends
from criclens_perception.canonicalise import PoseCanonicaliser
from criclens_perception.features.registry import list_features
from criclens_perception.ingest import VideoIngestGater
from criclens_perception.pipeline import PerceptionPipeline
from fixtures.golden_samples import get_golden_sample
from fixtures.synthetic_generator import SyntheticSwingGenerator


def test_backends_registry() -> None:
    backends = list_backends()
    assert "mediapipe" in backends
    assert "synthetic" in backends
    assert "rtmpose" in backends

    synth = get_backend("synthetic")
    assert synth.name == "synthetic"


def test_rtmpose_clean_error_message() -> None:
    rtmpose = get_backend("rtmpose")
    with pytest.raises(RuntimeError) as exc_info:
        rtmpose.estimate_poses("dummy.mp4", CaptureMetadata())
    assert "RTMPose backend requires `rtmlib`" in str(exc_info.value) or "Failed to initialize" in str(exc_info.value)


def test_feature_auto_discovery() -> None:
    features = list_features()
    expected = [
        "front_foot_alignment_angle",
        "front_knee_flexion",
        "head_over_front_knee_offset_norm",
        "lead_elbow_angle",
        "stride_length_over_leg_length",
        "trunk_lean",
        "wrist_speed_peak",
    ]
    for exp in expected:
        assert exp in features, f"Missing auto-discovered feature: {exp}"


def test_canonicalise_properties() -> None:
    sample = get_golden_sample("ideal_right_175")
    canonicaliser = PoseCanonicaliser()
    canon_seq = canonicaliser.canonicalise(sample.pose_sequence)

    assert len(canon_seq.frames) == len(sample.pose_sequence.frames)
    assert canon_seq.torso_length_ref > 0.0
    assert canon_seq.leg_length_ref > 0.0
    assert not canon_seq.is_mirrored

    # Verify origin centering at mid-hip
    mid_hip = canon_seq.frames[0].keypoints["mid_hip"]
    assert pytest.approx(mid_hip.x, abs=1e-3) == 0.0
    assert pytest.approx(mid_hip.y, abs=1e-3) == 0.0


def test_canonicalise_left_hander_mirroring() -> None:
    sample_left = get_golden_sample("left_hander_165")
    canonicaliser = PoseCanonicaliser()
    canon_seq = canonicaliser.canonicalise(sample_left.pose_sequence)

    assert canon_seq.is_mirrored is True
    # For left hander, lead leg was mirrored and swapped to left_knee in canonical frame
    assert "left_knee" in canon_seq.frames[0].keypoints


def test_ingest_gater_file_checks(tmp_path: Path) -> None:
    gater = VideoIngestGater()
    non_existent = str(tmp_path / "non_existent.mp4")
    report = gater.inspect_file(non_existent, CaptureMetadata())
    assert not report.passed
    assert "does not exist" in report.issues[0]


def test_perception_pipeline_e2e_synthetic(tmp_path: Path) -> None:
    pipeline = PerceptionPipeline(
        default_backend="synthetic",
        render_debug_overlay=True,
        output_dir=str(tmp_path / "overlays"),
    )

    metadata = CaptureMetadata(height_cm=175.0, handedness="right")
    dummy_video_path = str(tmp_path / "synthetic_run.mp4")

    canon_seq, seg, bundle, overlay_path = pipeline.process_video(
        dummy_video_path, metadata
    )

    assert len(canon_seq.frames) == 60
    assert seg.overall_confidence > 0.5
    assert len(bundle.features) >= 7
    assert bundle.features["front_knee_flexion"].valid
    assert overlay_path is not None
    assert Path(overlay_path).exists()
