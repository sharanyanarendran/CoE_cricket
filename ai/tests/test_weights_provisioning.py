"""
Unit & integration tests verifying weight provisioning and integrity.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def test_weights_manifest_entries():
    manifest_path = PROJECT_ROOT / "ai/weights_manifest.json"
    assert manifest_path.exists(), "ai/weights_manifest.json must exist"
    with open(manifest_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert "weights" in data
    weights_by_name = {w["name"]: w for w in data["weights"]}
    assert "yolo11n-pose" in weights_by_name
    assert "shot-frame-cnn-resnet18" in weights_by_name

    yolo_entry = weights_by_name["yolo11n-pose"]
    assert yolo_entry["sha256"] == "869e83fcdffdc7371fa4e34cd8e51c838cc729571d1635e5141e3075e9319dc0"

    shot_entry = weights_by_name["shot-frame-cnn-resnet18"]
    assert shot_entry["sha256"] == "9ce080070fd6df49d8357023a8ca7b10ffa8806bbbca3f92b790c3cd06e6db01"


def test_provision_weights_check_tool():
    script_path = PROJECT_ROOT / "scripts/provision_weights.py"
    proc = subprocess.run(
        [sys.executable, str(script_path), "--check"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"provision_weights.py --check failed: {proc.stderr}"
    assert "[yolo11n-pose] OK" in proc.stdout
    assert "[shot-frame-cnn-resnet18] OK" in proc.stdout
