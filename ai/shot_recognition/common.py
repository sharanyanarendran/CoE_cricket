"""Shared helpers: frame sampling, preprocessing, device selection, manifest IO."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def pick_device(preferred: str | None = None) -> str:
    import torch

    if preferred and preferred != "auto":
        return preferred
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def sample_frames(video_path: str | Path, num_frames: int = 8, size: int = 224) -> np.ndarray:
    """Uniformly sample `num_frames` RGB frames, resized to size x size. Returns uint8 (T,H,W,3).

    Raises ValueError for unreadable / empty videos.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video {video_path}")
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames: list[np.ndarray] = []
    if n <= 0:  # fall back to sequential read
        buf = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            buf.append(f)
        n = len(buf)
        idxs = np.linspace(0, max(n - 1, 0), num_frames).round().astype(int) if n else []
        frames = [buf[i] for i in idxs]
    else:
        idxs = np.linspace(0, n - 1, num_frames).round().astype(int)
        last = None
        for i in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, f = cap.read()
            if not ok:
                f = last
            if f is None:
                continue
            last = f
            frames.append(f)
    cap.release()
    if not frames:
        raise ValueError(f"No decodable frames in {video_path}")
    while len(frames) < num_frames:
        frames.append(frames[-1])
    out = [cv2.cvtColor(cv2.resize(f, (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB) for f in frames]
    return np.stack(out).astype(np.uint8)


def to_tensor_batch(frames_u8: np.ndarray):
    """(T,H,W,3) uint8 -> torch float (T,3,H,W) ImageNet-normalised."""
    import torch

    x = frames_u8.astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(x).permute(0, 3, 1, 2).contiguous()


def read_json(path: Path | str) -> dict:
    with open(path) as f:
        return json.load(f)


def write_json(path: Path | str, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)


def class_names_from_manifest(manifest_path: Path | str) -> list[str]:
    """Class list comes from the dataset manifest, never hardcoded."""
    return list(read_json(manifest_path)["classes"])


def top_k(probs: Sequence[float], names: Sequence[str], k: int = 3) -> list[dict]:
    order = np.argsort(probs)[::-1][:k]
    return [{"shot_id": names[i], "confidence": round(float(probs[i]), 4)} for i in order]
