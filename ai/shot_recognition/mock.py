"""
MockShotRecognitionService: Deterministic mock for testing and development.
Loads shot categories from configs/shot_manifest.json.
Supports coverage-aware abstain logic.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ai.interfaces import IShotRecognitionService

PROJECT_ROOT = Path(__file__).parent.parent.parent


class MockShotRecognitionService(IShotRecognitionService):
    """
    Deterministic mock that returns pre-defined fixtures.
    Shot categories are loaded from the manifest, never hardcoded.
    """

    def __init__(
        self,
        manifest_path: Path | None = None,
        forced_shot_id: str | None = None,
        forced_confidence: float = 0.92,
        force_abstain: bool = False,
        abstain_reason: str = "LOW_CONFIDENCE",
    ):
        if manifest_path is None:
            manifest_path = PROJECT_ROOT / "configs" / "shot_manifest.json"
        with open(manifest_path) as f:
            manifest = json.load(f)

        self._shots = {s["shot_id"]: s for s in manifest["shots"]}
        self._forced_shot_id = forced_shot_id
        self._forced_confidence = forced_confidence
        self._force_abstain = force_abstain
        self._abstain_reason = abstain_reason

    def recognize(self, video_path: Path, context: dict[str, Any]) -> dict[str, Any]:
        if self._force_abstain:
            return {
                "status": "ABSTAIN",
                "abstain_reason": self._abstain_reason,
                "abstain_detail": f"Mock forced abstain: {self._abstain_reason}",
                "coverage_status": "UNSUPPORTED_ZERO_SHOT",
                "inference_mode": "MOCK",
            }

        shot_id = self._forced_shot_id or "cover_drive"
        shot = self._shots.get(shot_id)

        if shot is None:
            return {
                "status": "ABSTAIN",
                "abstain_reason": "UNSUPPORTED_SHOT_CATEGORY",
                "abstain_detail": f"Shot ID '{shot_id}' not found in manifest.",
                "coverage_status": "UNSUPPORTED_ZERO_SHOT",
                "inference_mode": "MOCK",
            }

        coverage = shot["coverage"]
        coverage_status = coverage["coverage_status"]
        min_threshold = coverage["minimum_confidence_threshold"]

        # Coverage-aware abstain logic: all shots are UNSUPPORTED_ZERO_SHOT until trained
        if coverage_status == "UNSUPPORTED_ZERO_SHOT":
            return {
                "status": "ABSTAIN",
                "abstain_reason": "UNSUPPORTED_SHOT_CATEGORY",
                "abstain_detail": f"Shot '{shot_id}' has zero training samples.",
                "coverage_status": coverage_status,
                "inference_mode": "MOCK",
            }

        if coverage_status == "LOW_DATA_EXPERIMENTAL" and self._forced_confidence < min_threshold:
            return {
                "status": "ABSTAIN",
                "abstain_reason": "INSUFFICIENT_TRAINING_DATA_COVERAGE",
                "abstain_detail": (
                    f"Shot '{shot_id}' is LOW_DATA_EXPERIMENTAL and confidence "
                    f"{self._forced_confidence:.2f} < threshold {min_threshold:.2f}."
                ),
                "coverage_status": coverage_status,
                "inference_mode": "MOCK",
            }

        # Build top_predictions from all shots (mocked distribution)
        top_predictions = [
            {"shot_id": sid, "confidence": round(self._forced_confidence * 0.1, 3)}
            for sid in self._shots
            if sid != shot_id
        ]
        top_predictions = [
            {"shot_id": shot_id, "confidence": round(self._forced_confidence, 3)}
        ] + top_predictions[:2]

        return {
            "status": "RECOGNIZED",
            "shot_id": shot_id,
            "display_name": shot["display_name"],
            "confidence": round(self._forced_confidence, 3),
            "top_predictions": top_predictions,
            "coverage_status": coverage_status,
            "inference_mode": "MOCK",
        }

    def get_supported_shots(self) -> list[dict[str, Any]]:
        return list(self._shots.values())
