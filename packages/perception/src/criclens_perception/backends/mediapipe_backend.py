"""MediaPipe Pose backend for CricLens."""

import logging
from typing import Dict, Optional
import cv2
import mediapipe as mp

from criclens_contracts.models import (
    CaptureMetadata,
    Joint,
    PoseFrame,
    PoseSequence,
)
from criclens_perception.backends.base import BasePoseBackend
from criclens_perception.backends.registry import register_backend

logger = logging.getLogger(__name__)

# Mapping from MediaPipe Landmark Index to Canonical Name
MP_LANDMARK_MAP = {
    0: "nose",
    11: "left_shoulder",
    12: "right_shoulder",
    13: "left_elbow",
    14: "right_elbow",
    15: "left_wrist",
    16: "right_wrist",
    23: "left_hip",
    24: "right_hip",
    25: "left_knee",
    26: "right_knee",
    27: "left_ankle",
    28: "right_ankle",
    29: "left_heel",
    30: "right_heel",
    31: "left_foot_index",
    32: "right_foot_index",
}


class MediaPipePoseBackend(BasePoseBackend):
    """Production-grade pose estimation backend using Google MediaPipe Pose."""

    name: str = "mediapipe"

    def __init__(
        self,
        model_complexity: int = 1,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        self.model_complexity = model_complexity
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence

    def estimate_poses(
        self, video_path: str, metadata: CaptureMetadata
    ) -> PoseSequence:
        """Processes video with MediaPipe Pose solution."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video file at: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0 or fps > 240:
            fps = metadata.fps

        width = cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640.0
        height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480.0

        mp_pose = mp.solutions.pose
        frames = []
        frame_idx = 0

        with mp_pose.Pose(
            static_image_mode=False,
            model_complexity=self.model_complexity,
            min_detection_confidence=self.min_detection_confidence,
            min_tracking_confidence=self.min_tracking_confidence,
        ) as pose:
            while cap.isOpened():
                ret, bgr_frame = cap.read()
                if not ret or bgr_frame is None:
                    break

                rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
                results = pose.process(rgb_frame)

                keypoints: Dict[str, Joint] = {}
                if results.pose_landmarks:
                    for idx, name in MP_LANDMARK_MAP.items():
                        lm = results.pose_landmarks.landmark[idx]
                        px = float(lm.x * width)
                        py = float(lm.y * height)
                        pz = float(lm.z * width)
                        conf = float(lm.visibility if hasattr(lm, "visibility") else 1.0)
                        keypoints[name] = Joint(
                            name=name, x=px, y=py, z=pz, confidence=max(0.0, min(1.0, conf))
                        )

                    # Compute synthesized midpoints
                    if "left_hip" in keypoints and "right_hip" in keypoints:
                        lh = keypoints["left_hip"]
                        rh = keypoints["right_hip"]
                        keypoints["mid_hip"] = Joint(
                            name="mid_hip",
                            x=(lh.x + rh.x) / 2.0,
                            y=(lh.y + rh.y) / 2.0,
                            z=(lh.z + rh.z) / 2.0,
                            confidence=min(lh.confidence, rh.confidence),
                        )

                    if "left_shoulder" in keypoints and "right_shoulder" in keypoints:
                        ls = keypoints["left_shoulder"]
                        rs = keypoints["right_shoulder"]
                        keypoints["mid_shoulder"] = Joint(
                            name="mid_shoulder",
                            x=(ls.x + rs.x) / 2.0,
                            y=(ls.y + rs.y) / 2.0,
                            z=(ls.z + rs.z) / 2.0,
                            confidence=min(ls.confidence, rs.confidence),
                        )

                t_sec = frame_idx / fps
                frames.append(
                    PoseFrame(
                        frame_index=frame_idx,
                        timestamp_sec=float(t_sec),
                        keypoints=keypoints,
                    )
                )
                frame_idx += 1

        cap.release()

        logger.info(
            "MediaPipe pose estimation complete: %d frames extracted from %s",
            len(frames),
            video_path,
        )
        return PoseSequence(frames=frames, fps=fps, metadata=metadata)


# Register backend automatically upon import
register_backend("mediapipe", MediaPipePoseBackend)
