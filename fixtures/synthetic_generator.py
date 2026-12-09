"""Deterministic synthetic kinematic swing generator for cricket front foot cover drive."""

import math
from typing import Dict, List, Literal, Optional, Tuple
import cv2
import numpy as np

from criclens_contracts.constants import APP_NAME
from criclens_contracts.models import (
    CaptureMetadata,
    Handedness,
    Joint,
    PoseFrame,
    PoseSequence,
)


class SyntheticSwingGenerator:
    """Generates biomechanically grounded, deterministic 2D/3D pose sequences for a cover drive."""

    def __init__(
        self,
        height_cm: float = 175.0,
        distance_m: float = 5.0,
        handedness: Handedness = "right",
        fps: float = 30.0,
        total_frames: int = 60,
        seed: int = 42,
    ) -> None:
        self.height_cm = height_cm
        self.distance_m = distance_m
        self.handedness = handedness
        self.fps = fps
        self.total_frames = total_frames
        self.rng = np.random.RandomState(seed)

        # Body proportions (relative to height in meters)
        self.height_m = height_cm / 100.0
        # Camera projection scale factor: closer = larger pixel scale
        # At 5m distance, 1.75m height maps to ~350 pixels on 480p height
        self.scale = (1.75 / max(distance_m, 1.0)) * 1000.0

        # Segment lengths in world/pixel coordinates
        self.torso_len = 0.28 * self.height_m * self.scale
        self.thigh_len = 0.24 * self.height_m * self.scale
        self.shin_len = 0.24 * self.height_m * self.scale
        self.upper_arm_len = 0.18 * self.height_m * self.scale
        self.forearm_len = 0.16 * self.height_m * self.scale
        self.head_radius = 0.10 * self.height_m * self.scale

    def generate_sequence(
        self,
        fault_head_behind_knee: bool = False,
        fault_front_foot_misaligned: bool = False,
        fault_stiff_front_knee: bool = False,
        fault_poor_balance: bool = False,
        noise_std: float = 0.0,
    ) -> PoseSequence:
        """Generates a complete temporal sequence of PoseFrames representing a cover drive."""
        metadata = CaptureMetadata(
            height_cm=self.height_cm,
            age_band="senior",
            handedness=self.handedness,
            camera_view="off_side_side_on",
            fps=self.fps,
        )

        frames: List[PoseFrame] = []
        # Generate canonical base stroke (direction = 1.0)
        direction = 1.0

        # Phase timing marks
        f_stance_end = int(self.total_frames * 0.25)       # Frame 0 to 15
        f_backlift_end = int(self.total_frames * 0.42)     # Frame 16 to 25
        f_stride_end = int(self.total_frames * 0.60)       # Frame 26 to 36
        f_impact_end = int(self.total_frames * 0.70)       # Frame 37 to 42
        # Follow-through: Frame 43 to end

        # Base origin (center hip in image space: 640x480 frame)
        base_x = 320.0
        base_y = 260.0

        for f in range(self.total_frames):
            t_sec = f / self.fps

            # Compute kinematic state interpolation
            if f <= f_stance_end:
                # Stance: Still, balanced
                hip_x = base_x
                hip_y = base_y
                stride_progress = 0.0
                swing_progress = 0.0
                finish_lean = 0.0
            elif f <= f_backlift_end:
                # Backlift: Hands raise, weight coils back slightly
                p = (f - f_stance_end) / max(f_backlift_end - f_stance_end, 1)
                hip_x = base_x - (direction * 10.0 * p)
                hip_y = base_y - (5.0 * p)
                stride_progress = 0.0
                swing_progress = 0.3 * p
                finish_lean = 0.0
            elif f <= f_stride_end:
                # Stride: Front foot drives forward, hip drops and moves toward cover
                p = (f - f_backlift_end) / max(f_stride_end - f_backlift_end, 1)
                hip_x = (base_x - direction * 10.0) + (direction * 45.0 * p)
                hip_y = (base_y - 5.0) + (15.0 * p)
                stride_progress = p
                swing_progress = 0.3 + 0.4 * p
                finish_lean = 0.0
            elif f <= f_impact_end:
                # Impact: Maximum forward extension, head down, bat strikes
                p = (f - f_stride_end) / max(f_impact_end - f_stride_end, 1)
                hip_x = (base_x + direction * 35.0) + (direction * 5.0 * p)
                hip_y = base_y + 15.0
                stride_progress = 1.0
                swing_progress = 0.7 + 0.3 * p
                finish_lean = 0.0
            else:
                # Follow-through: Bat decelerates up high, finish hold
                p = (f - f_impact_end) / max(self.total_frames - 1 - f_impact_end, 1)
                finish_lean = 28.0 * p if fault_poor_balance else 5.0 * p
                hip_x = base_x + direction * 40.0 + (direction * finish_lean * 0.5)
                hip_y = base_y + 15.0
                stride_progress = 1.0
                swing_progress = 1.0

            # Anatomical keypoint calculations
            # Base generation is right-handed (front lead leg is left leg)
            lead_is_left = True

            # Front knee flex calculations
            nominal_knee_angle = 120.0  # healthy flexion in degrees
            if fault_stiff_front_knee and f >= f_stride_end:
                nominal_knee_angle = 158.0  # stiff leg fault

            lead_knee_rad = math.radians(nominal_knee_angle)

            # Mid hip
            mid_hip = (hip_x, hip_y)
            left_hip = (hip_x - direction * 15.0, hip_y)
            right_hip = (hip_x + direction * 15.0, hip_y)

            # Torso & Shoulders
            trunk_tilt_deg = (
                finish_lean if f > f_impact_end else (12.0 * stride_progress)
            )
            torso_angle_rad = math.radians(90.0 - (direction * trunk_tilt_deg))
            neck_x = hip_x + self.torso_len * math.cos(torso_angle_rad)
            neck_y = hip_y - self.torso_len * math.sin(torso_angle_rad)

            mid_shoulder = (neck_x, neck_y)
            left_shoulder = (neck_x - direction * 20.0, neck_y)
            right_shoulder = (neck_x + direction * 20.0, neck_y)

            # Head
            head_offset_x = 0.0
            if fault_head_behind_knee and f >= f_stride_end:
                # Head lagging behind lead knee
                head_offset_x = -direction * 35.0
            nose_x = neck_x + (direction * 15.0 * stride_progress) + head_offset_x
            nose_y = neck_y - self.head_radius
            nose = (nose_x, nose_y)

            # Front Leg kinematics (stride step forward)
            lead_stride_dist = (
                (self.thigh_len + self.shin_len) * 0.85 * stride_progress
            )
            lead_ankle_x = hip_x + (direction * lead_stride_dist)
            lead_ankle_y = hip_y + self.thigh_len + self.shin_len - 10.0

            lead_knee_x = (hip_x + lead_ankle_x) / 2.0 + (direction * 18.0 * math.sin(lead_knee_rad / 2.0))
            lead_knee_y = hip_y + self.thigh_len * math.sin(lead_knee_rad / 2.0)

            # Lead foot orientation
            foot_angle_deg = 55.0  # clean cover angle
            if fault_front_foot_misaligned and f >= f_stride_end:
                foot_angle_deg = 20.0  # misaligned closed angle
            foot_rad = math.radians(foot_angle_deg)
            lead_toe_x = lead_ankle_x + (direction * 25.0 * math.cos(foot_rad))
            lead_toe_y = lead_ankle_y + (5.0 * math.sin(foot_rad))

            # Rear Leg (stays grounded back near base_x)
            rear_ankle_x = base_x - (direction * 35.0)
            rear_ankle_y = base_y + self.thigh_len + self.shin_len
            rear_knee_x = (base_x + rear_ankle_x) / 2.0 - (direction * 10.0)
            rear_knee_y = base_y + self.thigh_len

            if lead_is_left:
                l_knee, r_knee = (lead_knee_x, lead_knee_y), (rear_knee_x, rear_knee_y)
                l_ankle, r_ankle = (lead_ankle_x, lead_ankle_y), (rear_ankle_x, rear_ankle_y)
                l_toe, r_toe = (lead_toe_x, lead_toe_y), (rear_ankle_x - direction * 15.0, rear_ankle_y)
            else:
                r_knee, l_knee = (lead_knee_x, lead_knee_y), (rear_knee_x, rear_knee_y)
                r_ankle, l_ankle = (lead_ankle_x, lead_ankle_y), (rear_ankle_x, rear_ankle_y)
                r_toe, l_toe = (lead_toe_x, lead_toe_y), (rear_ankle_x - direction * 15.0, rear_ankle_y)

            # Arms & Bat swing kinematics
            lead_shoulder = left_shoulder if lead_is_left else right_shoulder
            rear_shoulder = right_shoulder if lead_is_left else left_shoulder

            # Elbow and wrists
            if swing_progress < 0.3:
                # Backlift
                lead_elbow_x = lead_shoulder[0] - direction * 25.0
                lead_elbow_y = lead_shoulder[1] + 15.0
                lead_wrist_x = lead_shoulder[0] - direction * 35.0
                lead_wrist_y = lead_shoulder[1] - 10.0
            elif swing_progress < 0.7:
                # Downswing into impact
                lead_elbow_x = lead_shoulder[0] + direction * 20.0
                lead_elbow_y = lead_shoulder[1] + 35.0
                lead_wrist_x = lead_shoulder[0] + direction * 45.0
                lead_wrist_y = lead_shoulder[1] + 60.0
            else:
                # High elbow follow-through
                lead_elbow_x = lead_shoulder[0] + direction * 35.0
                lead_elbow_y = lead_shoulder[1] - 15.0
                lead_wrist_x = lead_shoulder[0] + direction * 45.0
                lead_wrist_y = lead_shoulder[1] - 35.0

            rear_wrist_x = lead_wrist_x - direction * 8.0
            rear_wrist_y = lead_wrist_y + 5.0
            rear_elbow_x = rear_shoulder[0] + direction * 5.0
            rear_elbow_y = rear_shoulder[1] + 25.0

            if lead_is_left:
                l_elbow, r_elbow = (lead_elbow_x, lead_elbow_y), (rear_elbow_x, rear_elbow_y)
                l_wrist, r_wrist = (lead_wrist_x, lead_wrist_y), (rear_wrist_x, rear_wrist_y)
            else:
                r_elbow, l_elbow = (lead_elbow_x, lead_elbow_y), (rear_elbow_x, rear_elbow_y)
                r_wrist, l_wrist = (lead_wrist_x, lead_wrist_y), (rear_wrist_x, rear_wrist_y)

            # Dictionary of joints
            raw_pts = {
                "nose": nose,
                "left_shoulder": left_shoulder,
                "right_shoulder": right_shoulder,
                "left_elbow": l_elbow,
                "right_elbow": r_elbow,
                "left_wrist": l_wrist,
                "right_wrist": r_wrist,
                "left_hip": left_hip,
                "right_hip": right_hip,
                "left_knee": l_knee,
                "right_knee": r_knee,
                "left_ankle": l_ankle,
                "right_ankle": r_ankle,
                "left_foot_index": l_toe,
                "right_foot_index": r_toe,
                "mid_hip": mid_hip,
                "mid_shoulder": mid_shoulder,
            }

            keypoints: Dict[str, Joint] = {}
            for name, (px, py) in raw_pts.items():
                if noise_std > 0.0:
                    px += float(self.rng.normal(0, noise_std))
                    py += float(self.rng.normal(0, noise_std))
                keypoints[name] = Joint(
                    name=name,
                    x=float(px),
                    y=float(py),
                    z=0.0,
                    confidence=0.98,
                )

            frames.append(
                PoseFrame(
                    frame_index=f,
                    timestamp_sec=float(t_sec),
                    keypoints=keypoints,
                )
            )

        if self.handedness == "left":
            swap_names = [
                ("left_shoulder", "right_shoulder"),
                ("left_elbow", "right_elbow"),
                ("left_wrist", "right_wrist"),
                ("left_hip", "right_hip"),
                ("left_knee", "right_knee"),
                ("left_ankle", "right_ankle"),
                ("left_heel", "right_heel"),
                ("left_foot_index", "right_foot_index"),
            ]
            mirrored_frames = []
            for fr in frames:
                mirrored_kpts = {}
                for name, j in fr.keypoints.items():
                    mirrored_kpts[name] = Joint(
                        name=name,
                        x=float(2.0 * base_x - j.x),
                        y=j.y,
                        z=j.z,
                        confidence=j.confidence,
                    )
                for l_n, r_n in swap_names:
                    if l_n in mirrored_kpts and r_n in mirrored_kpts:
                        lv = mirrored_kpts[l_n]
                        rv = mirrored_kpts[r_n]
                        mirrored_kpts[l_n] = Joint(
                            name=l_n, x=rv.x, y=rv.y, z=rv.z, confidence=rv.confidence
                        )
                        mirrored_kpts[r_n] = Joint(
                            name=r_n, x=lv.x, y=lv.y, z=lv.z, confidence=lv.confidence
                        )
                mirrored_frames.append(
                    PoseFrame(
                        frame_index=fr.frame_index,
                        timestamp_sec=fr.timestamp_sec,
                        keypoints=mirrored_kpts,
                    )
                )
            frames = mirrored_frames

        return PoseSequence(frames=frames, fps=self.fps, metadata=metadata)

    def render_to_video_file(
        self,
        pose_seq: PoseSequence,
        output_path: str,
        width: int = 640,
        height: int = 480,
    ) -> str:
        """Renders pose sequence stick figure into a valid MP4 video file using OpenCV."""
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(output_path, fourcc, pose_seq.fps, (width, height))

        connections = [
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

        for frame in pose_seq.frames:
            img = np.zeros((height, width, 3), dtype=np.uint8)

            # Draw bones
            for j1_name, j2_name in connections:
                if j1_name in frame.keypoints and j2_name in frame.keypoints:
                    pt1 = (
                        int(frame.keypoints[j1_name].x),
                        int(frame.keypoints[j1_name].y),
                    )
                    pt2 = (
                        int(frame.keypoints[j2_name].x),
                        int(frame.keypoints[j2_name].y),
                    )
                    cv2.line(img, pt1, pt2, (255, 255, 255), 3)

            # Draw joints
            for j in frame.keypoints.values():
                cv2.circle(img, (int(j.x), int(j.y)), 5, (0, 220, 255), -1)

            # Add frame index caption
            cv2.putText(
                img,
                f"Frame: {frame.frame_index}",
                (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 120),
                2,
            )

            out.write(img)

        out.release()
        return output_path
