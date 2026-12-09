"""Export pose pre-annotations and estimated phase boundaries for human review and correction."""

import json
from pathlib import Path
from typing import Any, Dict

from criclens_contracts.models import CaptureMetadata
from criclens_perception.pipeline import PerceptionPipeline


def export_preannotations_to_json(
    video_path: str,
    output_json_path: str,
    metadata: CaptureMetadata,
    backend: str = "synthetic",
) -> Dict[str, Any]:
    """Runs perception and formats pre-annotation payload for annotation tool import."""
    pipeline = PerceptionPipeline(default_backend=backend, render_debug_overlay=False)
    canonical_seq, segmentation, feature_bundle, _ = pipeline.process_video(
        video_path, metadata
    )

    data: Dict[str, Any] = {
        "video_path": video_path,
        "metadata": metadata.model_dump(),
        "total_frames": len(canonical_seq.frames),
        "fps": canonical_seq.fps,
        "phases": {
            "stance": [segmentation.stance.start_frame, segmentation.stance.end_frame],
            "backlift": [segmentation.backlift.start_frame, segmentation.backlift.end_frame],
            "stride": [segmentation.stride.start_frame, segmentation.stride.end_frame],
            "impact": [segmentation.impact.start_frame, segmentation.impact.end_frame],
            "follow_through": [segmentation.follow_through.start_frame, segmentation.follow_through.end_frame],
        },
        "phase_confidence": segmentation.overall_confidence,
        "preliminary_features": {
            k: v.value for k, v in feature_bundle.features.items() if v.valid
        },
        "keypoints_sample_impact": (
            canonical_seq.frames[segmentation.impact.start_frame].model_dump()
            if canonical_seq.frames
            else {}
        ),
    }

    out_p = Path(output_json_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data
