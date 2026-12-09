"""Debug skeleton overlay and phase label video renderer."""

import logging
from pathlib import Path
from typing import Optional
import cv2
import numpy as np

from criclens_contracts.models import (
    PhaseSegmentation,
    PoseSequence,
)

logger = logging.getLogger(__name__)

CONNECTIONS = [
    ("nose", "mid_shoulder"),
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("mid_shoulder", "mid_hip"),
    ("left_hip", "right_hip"),
    ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"),
    ("left_ankle", "left_foot_index"),
    ("right_hip", "right_knee"),
    ("right_knee", "right_ankle"),
    ("right_ankle", "right_foot_index"),
]

PHASE_COLORS = {
    "stance": (180, 180, 50),        # Cyan-ish
    "backlift": (50, 200, 255),      # Orange
    "stride": (255, 150, 50),        # Blue
    "impact": (50, 50, 255),         # Red / Bright highlight
    "follow_through": (50, 220, 50), # Green
}


class DebugVideoRenderer:
    """Renders video with superimposed skeleton keypoints, bones, and current stroke phase banner."""

    def __init__(self, fps: float = 30.0) -> None:
        self.fps = fps

    def render(
        self,
        source_video_path: Optional[str],
        pose_sequence: PoseSequence,
        segmentation: PhaseSegmentation,
        output_path: str,
        width: int = 640,
        height: int = 480,
    ) -> str:
        """Renders overlay MP4."""
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(output_path, fourcc, self.fps, (width, height))

        # Open source video if available
        cap = None
        if source_video_path and Path(source_video_path).exists():
            cap = cv2.VideoCapture(source_video_path)

        for frame_idx, pframe in enumerate(pose_sequence.frames):
            # Read real frame or draw clean dark background
            base_img = None
            if cap is not None and cap.isOpened():
                ret, bgr = cap.read()
                if ret and bgr is not None:
                    base_img = cv2.resize(bgr, (width, height))

            if base_img is None:
                base_img = np.zeros((height, width, 3), dtype=np.uint8)

            img = base_img.copy()

            # Determine active phase
            active_phase = "stance"
            if (
                segmentation.follow_through.start_frame
                <= frame_idx
                <= segmentation.follow_through.end_frame
            ):
                active_phase = "follow_through"
            elif (
                segmentation.impact.start_frame
                <= frame_idx
                <= segmentation.impact.end_frame
            ):
                active_phase = "impact"
            elif (
                segmentation.stride.start_frame
                <= frame_idx
                <= segmentation.stride.end_frame
            ):
                active_phase = "stride"
            elif (
                segmentation.backlift.start_frame
                <= frame_idx
                <= segmentation.backlift.end_frame
            ):
                active_phase = "backlift"

            phase_color = PHASE_COLORS.get(active_phase, (200, 200, 200))

            # Draw bones
            k = pframe.keypoints
            for j1_name, j2_name in CONNECTIONS:
                if j1_name in k and j2_name in k:
                    j1 = k[j1_name]
                    j2 = k[j2_name]
                    if j1.confidence > 0.2 and j2.confidence > 0.2:
                        p1 = (int(j1.x), int(j1.y))
                        p2 = (int(j2.x), int(j2.y))
                        cv2.line(img, p1, p2, (240, 240, 240), 2, cv2.LINE_AA)

            # Draw joints
            for name, j in k.items():
                if j.confidence > 0.2:
                    pt = (int(j.x), int(j.y))
                    color = (0, 255, 255) if "left" in name else (255, 200, 0)
                    cv2.circle(img, pt, 4, color, -1, cv2.LINE_AA)

            # Draw Phase banner at top
            cv2.rectangle(img, (0, 0), (width, 42), (20, 20, 20), -1)
            cv2.rectangle(img, (0, 39), (width, 42), phase_color, -1)

            banner_text = f"PHASE: {active_phase.upper()} | Frame: {frame_idx}/{len(pose_sequence.frames)}"
            cv2.putText(
                img,
                banner_text,
                (16, 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                phase_color,
                2,
                cv2.LINE_AA,
            )

            out.write(img)

        if cap is not None:
            cap.release()
        out.release()

        logger.info("Rendered debug skeleton overlay video to %s", output_path)
        return output_path
