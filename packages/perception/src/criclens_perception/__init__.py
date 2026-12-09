"""criclens_perception - Video ingest, pose estimation, canonicalisation, and feature extraction."""

from criclens_perception.canonicalise import PoseCanonicaliser
from criclens_perception.ingest import VideoIngestGater
from criclens_perception.pipeline import PerceptionPipeline
from criclens_perception.renderer import DebugVideoRenderer
from criclens_perception.segmentation.phase_segmenter import PhaseSegmenter
from criclens_perception.tracking import PoseTrackerAndSmoother

__all__ = [
    "PerceptionPipeline",
    "VideoIngestGater",
    "PoseTrackerAndSmoother",
    "PoseCanonicaliser",
    "PhaseSegmenter",
    "DebugVideoRenderer",
]
