"""
YOLO-Pose weight-path resolution and pre-flight verification (Pair A).

Dependency-free on purpose (no cv2 / torch / ultralytics) so it can be imported and tested anywhere.

Policy:
  * Relative paths are resolved against the PROJECT ROOT, never the process working directory.
  * Absolute paths (e.g. from the YOLO_WEIGHTS environment variable) are honoured as-is.
  * The file must exist BEFORE the model is initialised. If it does not, raise ModelWeightsMissingError.
    We never fall back to Ultralytics' auto-download, another model, or mock inference.
"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Keep in sync with backend.app.core.config.Settings.yolo_weights (asserted by ai/tests/test_yolo_weights.py).
DEFAULT_YOLO_WEIGHTS = "ai/models/weights/yolo11n-pose.pt"


class ModelWeightsMissingError(FileNotFoundError):
    """Raised when required model weights are not present on disk. The message is actionable."""


def resolve_weights_path(weights: str | Path) -> Path:
    """Resolve a configured weights path. Relative paths are anchored at PROJECT_ROOT."""
    p = Path(str(weights)).expanduser()
    return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()


def _display(p: Path) -> str:
    try:
        return str(p.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(p)


def require_weights(weights: str | Path) -> Path:
    """Return the resolved weights path, or raise ModelWeightsMissingError with remediation steps."""
    resolved = resolve_weights_path(weights)
    if resolved.is_file() and resolved.stat().st_size > 0:
        return resolved
    if resolved.is_dir():
        problem = "is a directory, not a weights file"
    elif resolved.exists():
        problem = "is an empty file (corrupt or interrupted download)"
    else:
        problem = "does not exist"
    raise ModelWeightsMissingError(
        f"YOLO-Pose weights not usable: '{_display(resolved)}' {problem} (configured value: '{weights}'). "
        "Fix: run `python scripts/provision_weights.py` to download and verify them, "
        "or set the YOLO_WEIGHTS environment variable to an existing checkpoint path. "
        "CricLens will not auto-download a different model or fall back to mock inference."
    )
