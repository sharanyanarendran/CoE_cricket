"""
Tests for real TorchShotRecognitionService loading and inference.
"""

from __future__ import annotations

import json
from pathlib import Path
import jsonschema
import pytest
import torch

from ai.shot_recognition.common import PROJECT_ROOT
from ai.shot_recognition.inference import TorchShotRecognitionService
from ai.shot_recognition.models import FrameCNN, build_model

CHECKPOINT_PATH = PROJECT_ROOT / "ai/shot_recognition/models/frame_cnn_resnet18/best.pt"
FIXTURE_VIDEO = PROJECT_ROOT / "tests/fixtures/sample_cricket_clip.mp4"
SCHEMA_PATH = PROJECT_ROOT / "contracts/shot_result.schema.json"


def test_checkpoint_architecture_and_state_dict():
    assert CHECKPOINT_PATH.exists(), f"Missing checkpoint: {CHECKPOINT_PATH}"
    ck = torch.load(CHECKPOINT_PATH, map_location="cpu")

    # Checkpoint metadata checks
    assert ck.get("kind") == "frame_cnn"
    assert ck.get("backbone") == "resnet18"
    assert ck.get("frames") == 8
    assert ck.get("frame_size") == 160
    assert len(ck.get("classes", [])) == 10

    # Build model using existing architecture definition
    model = build_model(
        kind=ck["kind"],
        num_classes=len(ck["classes"]),
        backbone=ck["backbone"],
        pretrained=False,
        dropout=ck.get("dropout", 0.3),
    )
    assert isinstance(model, FrameCNN)

    # State dict must match strictly with 0 missing and 0 unexpected keys
    load_result = model.load_state_dict(ck["state_dict"], strict=True)
    assert len(load_result.missing_keys) == 0
    assert len(load_result.unexpected_keys) == 0


def test_real_shot_recognition_inference():
    service = TorchShotRecognitionService(checkpoint=CHECKPOINT_PATH)
    assert service.model_version == "frame_cnn_resnet18"
    assert len(service._classes) == 10

    result = service.recognize(FIXTURE_VIDEO, {"inference_mode": "PRODUCTION_LOCAL"})

    # Must be real result, not mock
    assert result["inference_mode"] == "PRODUCTION_LOCAL"
    assert result["status"] in ("RECOGNIZED", "ABSTAIN")
    assert "top_predictions" in result
    assert "probability_distribution" in result
    assert "latency_ms" in result
    assert result["latency_ms"] > 0

    # Validate against JSON contract
    with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
        schema = json.load(f)
    jsonschema.validate(instance=result, schema=schema)


def test_shot_recognition_abstain_on_none():
    service = TorchShotRecognitionService(checkpoint=CHECKPOINT_PATH)
    result = service.recognize(None, {"inference_mode": "PRODUCTION_LOCAL"})
    assert result["status"] == "ABSTAIN"
    assert result["abstain_reason"] == "VIDEO_TOO_SHORT"

    with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
        schema = json.load(f)
    jsonschema.validate(instance=result, schema=schema)
