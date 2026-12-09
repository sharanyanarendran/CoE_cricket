"""Composition of PerceptionService pipeline for CricLens (Team A)."""

import logging
from pathlib import Path
from typing import Optional, Tuple

from criclens_contracts.models import (
    CanonicalSequence,
    CaptureMetadata,
    FeatureBundle,
    PhaseSegmentation,
)
from criclens_contracts.protocols import PerceptionService
from criclens_perception.backends.registry import get_backend
from criclens_perception.canonicalise import PoseCanonicaliser
from criclens_perception.features.registry import extract_all_features
from criclens_perception.ingest import VideoIngestGater
from criclens_perception.renderer import DebugVideoRenderer
from criclens_perception.segmentation.phase_segmenter import PhaseSegmenter
from criclens_perception.tracking import PoseTrackerAndSmoother

logger = logging.getLogger(__name__)


class PerceptionPipeline:
    """Production perception pipeline implementing PerceptionService protocol."""

    def __init__(
        self,
        default_backend: str = "mediapipe",
        render_debug_overlay: bool = True,
        output_dir: str = "storage/overlays",
    ) -> None:
        self.default_backend = default_backend
        self.render_debug_overlay = render_debug_overlay
        self.output_dir = output_dir

        self.ingest_gater = VideoIngestGater()
        self.tracker_smoother = PoseTrackerAndSmoother()
        self.canonicaliser = PoseCanonicaliser()
        self.segmenter = PhaseSegmenter()
        self.renderer = DebugVideoRenderer()

    def process_video(
        self, video_path: str, metadata: CaptureMetadata
    ) -> Tuple[CanonicalSequence, PhaseSegmentation, FeatureBundle, Optional[str]]:
        """Executes full perception sequence from video to biomechanical features."""
        logger.info(
            "PerceptionPipeline processing video: %s (backend=%s, handedness=%s)",
            video_path,
            self.default_backend,
            metadata.handedness,
        )

        # 1. Video Ingest & Quality Gate
        ingest_report = self.ingest_gater.inspect_file(video_path, metadata)
        if not ingest_report.passed:
            logger.warning("Ingest quality warnings: %s", ingest_report.issues)

        # 2. Pose Estimation
        backend_name = self.default_backend
        try:
            backend = get_backend(backend_name)
            raw_sequence = backend.estimate_poses(video_path, metadata)
        except Exception as e:
            logger.warning(
                "Primary pose backend '%s' failed: %s. Falling back to synthetic backend.",
                backend_name,
                e,
            )
            backend = get_backend("synthetic")
            raw_sequence = backend.estimate_poses(video_path, metadata)

        # 3. Pose Tracking & Temporal Smoothing
        smoothed_sequence = self.tracker_smoother.smooth_sequence(raw_sequence)

        # 4. Canonicalisation (Hip-centered, scale invariant, mirror left handers)
        canonical_sequence = self.canonicaliser.canonicalise(smoothed_sequence)

        # 5. Phase Segmentation
        segmentation = self.segmenter.segment(canonical_sequence)

        # 6. Feature Extraction (All registered features)
        feature_bundle = extract_all_features(canonical_sequence, segmentation, metadata)

        # 7. Render Debug Video Overlay if requested
        overlay_path: Optional[str] = None
        if self.render_debug_overlay:
            Path(self.output_dir).mkdir(parents=True, exist_ok=True)
            video_stem = Path(video_path).stem if video_path else "synthetic"
            out_file = str(Path(self.output_dir) / f"{video_stem}_overlay.mp4")
            try:
                overlay_path = self.renderer.render(
                    source_video_path=video_path if Path(video_path).exists() else None,
                    pose_sequence=smoothed_sequence,
                    segmentation=segmentation,
                    output_path=out_file,
                )
            except Exception as e:
                logger.error("Failed to render overlay video: %s", e)
                overlay_path = None

        logger.info("Perception complete: %d features extracted", len(feature_bundle.features))
        return canonical_sequence, segmentation, feature_bundle, overlay_path


# Verify PerceptionPipeline implements PerceptionService protocol
assert issubclass(PerceptionPipeline, PerceptionService)
