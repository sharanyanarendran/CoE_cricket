"""Kinematic velocity and event-based phase segmenter for cricket front foot cover drive."""

import logging
import math
from typing import List, Tuple
import numpy as np

from criclens_contracts.models import (
    CanonicalSequence,
    PhaseInterval,
    PhaseSegmentation,
)

logger = logging.getLogger(__name__)


class PhaseSegmenter:
    """Segments a canonical sequence into stance, backlift, stride, impact, and follow-through."""

    def __init__(self, min_phase_frames: int = 3) -> None:
        self.min_phase_frames = min_phase_frames

    def segment(self, sequence: CanonicalSequence) -> PhaseSegmentation:
        """Computes phase boundary frame indices using wrist speed and foot kinematics."""
        frames = sequence.frames
        total_frames = len(frames)
        fps = sequence.fps

        if total_frames < 10:
            # Degenerate brief sequence fallback
            st = PhaseInterval(phase="stance", start_frame=0, end_frame=max(0, total_frames // 5), confidence=0.4)
            bl = PhaseInterval(phase="backlift", start_frame=total_frames // 5, end_frame=2 * total_frames // 5, confidence=0.4)
            sd = PhaseInterval(phase="stride", start_frame=2 * total_frames // 5, end_frame=3 * total_frames // 5, confidence=0.4)
            im = PhaseInterval(phase="impact", start_frame=3 * total_frames // 5, end_frame=4 * total_frames // 5, confidence=0.4)
            ft = PhaseInterval(phase="follow_through", start_frame=4 * total_frames // 5, end_frame=total_frames - 1, confidence=0.4)
            return PhaseSegmentation(
                stance=st,
                backlift=bl,
                stride=sd,
                impact=im,
                follow_through=ft,
                overall_confidence=0.4,
            )

        # 1. Compute lead wrist speed profile
        wrist_speeds: List[float] = [0.0]
        lead_ankle_x: List[float] = []

        for i in range(total_frames):
            k = frames[i].keypoints
            # Lead wrist is left_wrist in canonical frame
            lead_wrist = k.get("left_wrist")
            lead_ankle = k.get("left_ankle")

            if lead_ankle is not None:
                lead_ankle_x.append(lead_ankle.x)
            else:
                lead_ankle_x.append(0.0)

            if i > 0:
                k_prev = frames[i - 1].keypoints
                prev_wrist = k_prev.get("left_wrist")
                if lead_wrist is not None and prev_wrist is not None:
                    dx = lead_wrist.x - prev_wrist.x
                    dy = lead_wrist.y - prev_wrist.y
                    speed = math.hypot(dx, dy) * fps
                    wrist_speeds.append(speed)
                else:
                    wrist_speeds.append(0.0)

        speeds = np.array(wrist_speeds)
        # Smooth wrist speed
        kernel_size = 5
        if total_frames >= kernel_size:
            kernel = np.ones(kernel_size) / kernel_size
            smooth_speeds = np.convolve(speeds, kernel, mode="same")
        else:
            smooth_speeds = speeds

        # 2. Identify impact: maximum swing speed in the middle-to-late section (35% to 85% of sequence)
        search_start = int(total_frames * 0.35)
        search_end = int(total_frames * 0.85)
        window = smooth_speeds[search_start:search_end]
        if len(window) > 0:
            impact_frame = int(search_start + np.argmax(window))
        else:
            impact_frame = int(total_frames * 0.65)

        # 3. Identify stride initiation and completion
        # Ankle starts advancing forward before impact
        ankle_diffs = np.diff(np.array(lead_ankle_x), prepend=lead_ankle_x[0])
        stride_candidates = np.where(ankle_diffs[:impact_frame] > 0.005)[0]
        if len(stride_candidates) > 0:
            stride_start = int(stride_candidates[0])
        else:
            stride_start = max(1, int(impact_frame * 0.6))

        # Stride ends when front foot plants (just before impact)
        stride_end = max(stride_start + 1, impact_frame - 2)

        # 4. Identify backlift start
        # Hands start upward/backward acceleration before stride
        backlift_candidates = np.where(smooth_speeds[:stride_start] > 0.1 * np.max(smooth_speeds))[0]
        if len(backlift_candidates) > 0:
            backlift_start = int(backlift_candidates[0])
        else:
            backlift_start = max(1, int(stride_start * 0.5))

        # Enforce chronological ordering and minimum durations
        f_stance_end = max(1, backlift_start - 1)
        f_backlift_start = f_stance_end + 1
        f_backlift_end = max(f_backlift_start + 1, stride_start - 1)
        f_stride_start = f_backlift_end + 1
        f_stride_end = max(f_stride_start + 1, stride_end)
        f_impact_start = f_stride_end + 1
        f_impact_end = min(total_frames - 2, max(f_impact_start + 2, impact_frame + 2))
        f_follow_start = f_impact_end + 1
        f_follow_end = total_frames - 1

        # Fallback guard to guarantee intervals are valid
        if f_follow_start > f_follow_end:
            f_follow_start = f_follow_end
        if f_impact_start > f_impact_end:
            f_impact_start = max(0, f_impact_end - 1)

        # Confidence calculation based on peak prominence
        peak_speed = float(np.max(smooth_speeds)) if len(smooth_speeds) > 0 else 0.0
        baseline_speed = float(np.median(smooth_speeds[:f_stance_end])) if f_stance_end > 0 else 0.01
        prominence = peak_speed / max(baseline_speed, 0.01)
        confidence = float(min(0.96, max(0.55, 0.5 + 0.1 * min(prominence / 3.0, 4.0))))

        stance = PhaseInterval(phase="stance", start_frame=0, end_frame=f_stance_end, confidence=confidence)
        backlift = PhaseInterval(phase="backlift", start_frame=f_backlift_start, end_frame=f_backlift_end, confidence=confidence)
        stride = PhaseInterval(phase="stride", start_frame=f_stride_start, end_frame=f_stride_end, confidence=confidence)
        impact = PhaseInterval(phase="impact", start_frame=f_impact_start, end_frame=f_impact_end, confidence=confidence)
        follow_through = PhaseInterval(phase="follow_through", start_frame=f_follow_start, end_frame=f_follow_end, confidence=confidence)

        return PhaseSegmentation(
            stance=stance,
            backlift=backlift,
            stride=stride,
            impact=impact,
            follow_through=follow_through,
            overall_confidence=confidence,
        )
