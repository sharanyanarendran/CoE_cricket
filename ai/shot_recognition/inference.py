"""
TorchShotRecognitionService: real inference using the promoted checkpoint.

The promoted model is recorded in ai/shot_recognition/models/production.json
({"checkpoint": "<run>/best.pt", "version": "...", "metrics": {...}}). Class -> shot mapping and
coverage come from configs/shot_manifest.json. Abstains when confidence is below the manifest
threshold, coverage is zero, or the video is undecodable / too short.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ai.interfaces import IShotRecognitionService
from ai.shot_recognition.common import PROJECT_ROOT, pick_device, read_json, sample_frames, to_tensor_batch
from ai.shot_recognition.models import build_model

MODELS_DIR = PROJECT_ROOT / "ai/shot_recognition/models"


class TorchShotRecognitionService(IShotRecognitionService):
    def __init__(self, checkpoint: Path | None = None, manifest_path: Path | None = None,
                 device: str | None = None, abstain_threshold: float | None = None):
        manifest_path = manifest_path or PROJECT_ROOT / "configs/shot_manifest.json"
        self._shots = {s["dataset_label"]: s for s in read_json(manifest_path)["shots"]}
        prod = MODELS_DIR / "production.json"
        if checkpoint is None:
            if not prod.exists():
                raise FileNotFoundError("No promoted shot model (ai/shot_recognition/models/production.json). Train first.")
            meta = read_json(prod)
            checkpoint = MODELS_DIR / meta["checkpoint"]
            self.model_version = meta.get("version", meta["checkpoint"])
        else:
            self.model_version = Path(checkpoint).parent.name
        self._device = pick_device(device)
        ck = torch.load(checkpoint, map_location="cpu")
        self._classes: list[str] = ck["classes"]
        self._frames = int(ck["frames"])
        self._size = int(ck["frame_size"])
        self._kind = ck["kind"]
        self._model = build_model(ck["kind"], len(self._classes), backbone=ck["backbone"], pretrained=False,
                                  dropout=ck.get("dropout", 0.3))
        self._model.load_state_dict(ck["state_dict"])
        self._model.to(self._device).eval()
        self._abstain_override = abstain_threshold

    def get_supported_shots(self) -> list[dict[str, Any]]:
        return list(self._shots.values())

    def predict_probs(self, video_path: Path) -> np.ndarray:
        frames = sample_frames(video_path, self._frames, self._size)
        x = to_tensor_batch(frames).unsqueeze(0).to(self._device)
        with torch.no_grad():
            return torch.softmax(self._model(x), 1)[0].cpu().numpy()

    def recognize(self, video_path: Path | None, context: dict[str, Any]) -> dict[str, Any]:
        base = {"inference_mode": context.get("inference_mode", "PRODUCTION_LOCAL"),
                "model_version": self.model_version}
        if video_path is None:
            return {**base, "status": "ABSTAIN", "abstain_reason": "VIDEO_TOO_SHORT",
                    "abstain_detail": "No video provided.", "coverage_status": "UNSUPPORTED_ZERO_SHOT"}
        t0 = time.time()
        try:
            probs = self.predict_probs(video_path)
        except ValueError as exc:
            return {**base, "status": "ABSTAIN", "abstain_reason": "VIDEO_TOO_SHORT",
                    "abstain_detail": str(exc), "coverage_status": "UNSUPPORTED_ZERO_SHOT"}
        order = np.argsort(probs)[::-1]
        top = [{"shot_id": self._shots[self._classes[i]]["shot_id"], "confidence": round(float(probs[i]), 4)}
               for i in order[:3]]
        best = self._shots[self._classes[order[0]]]
        conf = float(probs[order[0]])
        cov = best["coverage"]
        thr = self._abstain_override if self._abstain_override is not None else cov["minimum_confidence_threshold"]
        distribution = {self._shots[c]["shot_id"]: round(float(p), 4) for c, p in zip(self._classes, probs)}
        common = {**base, "top_predictions": top, "probability_distribution": distribution,
                  "coverage_status": cov["coverage_status"], "latency_ms": round((time.time() - t0) * 1000, 1)}
        if cov["coverage_status"] == "UNSUPPORTED_ZERO_SHOT":
            return {**common, "status": "ABSTAIN", "abstain_reason": "UNSUPPORTED_SHOT_CATEGORY",
                    "abstain_detail": f"No training coverage for '{best['shot_id']}'."}
        if conf < thr:
            return {**common, "status": "ABSTAIN", "abstain_reason": "LOW_CONFIDENCE",
                    "abstain_detail": f"Top prediction {conf:.2f} < threshold {thr:.2f}.", "confidence": round(conf, 4)}
        return {**common, "status": "RECOGNIZED", "shot_id": best["shot_id"], "display_name": best["display_name"],
                "confidence": round(conf, 4)}
