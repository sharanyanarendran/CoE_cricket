"""Video ingest and quality gating checks."""

import logging
from pathlib import Path
from typing import List, Optional, Tuple
import cv2

from criclens_contracts.models import CaptureMetadata, PoseSequence

logger = logging.getLogger(__name__)


class IngestReport:
    """Quality report generated during video ingest."""

    def __init__(
        self,
        passed: bool,
        fps: float,
        resolution: Tuple[int, int],
        frame_count: int,
        quality_score: float,
        issues: List[str],
    ) -> None:
        self.passed = passed
        self.fps = fps
        self.resolution = resolution
        self.frame_count = frame_count
        self.quality_score = quality_score
        self.issues = issues

    def __repr__(self) -> str:
        status = "PASSED" if self.passed else "FAILED"
        return (
            f"IngestReport({status}, fps={self.fps:.1f}, "
            f"res={self.resolution[0]}x{self.resolution[1]}, "
            f"frames={self.frame_count}, score={self.quality_score:.2f}, issues={self.issues})"
        )


class VideoIngestGater:
    """Validates smartphone video files prior to heavy downstream processing."""

    def __init__(
        self,
        min_fps: float = 24.0,
        min_width: int = 480,
        min_height: int = 360,
        min_frames: int = 20,
    ) -> None:
        self.min_fps = min_fps
        self.min_width = min_width
        self.min_height = min_height
        self.min_frames = min_frames

    def inspect_file(self, video_path: str, metadata: CaptureMetadata) -> IngestReport:
        """Inspects physical video file headers, container, and stream properties."""
        p = Path(video_path)
        if not p.exists():
            return IngestReport(
                passed=False,
                fps=0.0,
                resolution=(0, 0),
                frame_count=0,
                quality_score=0.0,
                issues=[f"Video file does not exist: {video_path}"],
            )

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return IngestReport(
                passed=False,
                fps=0.0,
                resolution=(0, 0),
                frame_count=0,
                quality_score=0.0,
                issues=[f"Cannot decode video container: {video_path}"],
            )

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

        # Handle fallback for fps if file metadata is 0
        if fps <= 0 or fps > 240:
            fps = metadata.fps

        issues: List[str] = []
        score = 1.0

        if width < self.min_width or height < self.min_height:
            issues.append(
                f"Resolution {width}x{height} is below recommended {self.min_width}x{self.min_height}"
            )
            score -= 0.3

        if fps < self.min_fps:
            issues.append(f"FPS {fps:.1f} is below minimum {self.min_fps:.1f} fps threshold")
            score -= 0.4

        if frame_count < self.min_frames and frame_count > 0:
            issues.append(
                f"Frame count {frame_count} is too brief to analyze complete front foot cover drive"
            )
            score -= 0.4

        passed = len(issues) == 0 or score >= 0.5
        report = IngestReport(
            passed=passed,
            fps=fps,
            resolution=(width, height),
            frame_count=max(frame_count, 0),
            quality_score=max(0.0, min(1.0, score)),
            issues=issues,
        )
        logger.info("Ingest inspection: %s", report)
        return report

    def validate_pose_sequence(self, sequence: PoseSequence) -> Tuple[bool, float, List[str]]:
        """Validates keypoint tracking confidence and continuity across frames."""
        issues: List[str] = []
        if not sequence.frames:
            return False, 0.0, ["Pose sequence contains zero frames"]

        total_frames = len(sequence.frames)
        essential_joints = ["mid_hip", "left_knee", "right_knee", "nose"]
        missing_count = 0
        total_conf = 0.0
        conf_count = 0

        for frame in sequence.frames:
            frame_missing = 0
            for ej in essential_joints:
                if ej not in frame.keypoints or frame.keypoints[ej].confidence < 0.2:
                    frame_missing += 1
                else:
                    total_conf += frame.keypoints[ej].confidence
                    conf_count += 1
            if frame_missing >= 2:
                missing_count += 1

        missing_ratio = missing_count / total_frames
        mean_conf = total_conf / max(conf_count, 1)

        if missing_ratio > 0.35:
            issues.append(
                f"High keypoint occlusion: {missing_ratio*100:.1f}% frames lost tracking"
            )

        quality_score = mean_conf * (1.0 - missing_ratio)
        passed = missing_ratio <= 0.40 and quality_score >= 0.35
        return passed, quality_score, issues
