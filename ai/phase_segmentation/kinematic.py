"""
KinematicPhaseSegmentationService: temporal phase segmentation from pose motion only.

Phases (contract): STANCE, BACKLIFT, STRIDE, SHOT_EXECUTION, FOLLOW_THROUGH.

Method: body-size-normalised speed of both wrists and the hip centre is smoothed.
  * SHOT_EXECUTION is centred on the peak wrist-speed frame (a kinematic proxy;
    NO ball/bat tracking exists, so this is never reported as ball-bat contact).
  * Movement onset = first frame where speed exceeds a fraction of peak.
  * BACKLIFT = onset -> max wrist elevation before the peak (bat-raise proxy).
  * STRIDE   = end of backlift -> start of the execution window.
  * STANCE   = start -> onset.   FOLLOW_THROUGH = end of execution window -> end.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ai.biomechanics.features import frame_to_array, robust_torso_height, smooth_series
from ai.interfaces import IPhaseSegmentationService

CONTACT_DETECTION_STATUS = "PROXY_ESTIMATED_NO_BALL_BAT_TRACKING"
PHASES = ["STANCE", "BACKLIFT", "STRIDE", "SHOT_EXECUTION", "FOLLOW_THROUGH"]


def _invalid(total: int, fps: float, reason: str) -> dict[str, Any]:
    return {
        "total_frames": total,
        "fps": fps,
        "segmentation_valid": False,
        "contact_detection_status": CONTACT_DETECTION_STATUS,
        "phases": [
            {
                "phase_name": n, "start_frame": 0, "end_frame": 0,
                "start_timestamp_ms": 0.0, "end_timestamp_ms": 0.0,
                "phase_confidence": 0.0, "phase_valid": False, "invalidity_reason": reason,
            }
            for n in PHASES
        ],
    }


class KinematicPhaseSegmentationService(IPhaseSegmentationService):
    def __init__(self, onset_fraction: float = 0.15, min_frames: int = 12, exec_half_window_s: float = 0.12):
        self._onset_fraction = onset_fraction
        self._min_frames = min_frames
        self._half = exec_half_window_s

    def segment(self, pose_result: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        frames = pose_result.get("frames", [])
        fps = float(pose_result.get("fps") or context.get("fps", 30.0))
        n = len(frames)
        if n < self._min_frames:
            return _invalid(n, fps, f"Only {n} frames; need at least {self._min_frames}.")

        w = float(pose_result.get("frame_width", 1.0))
        h = float(pose_result.get("frame_height", 1.0))
        torso = robust_torso_height(frames, w, h)
        if not torso:
            return _invalid(n, fps, "Torso keypoints not visible; cannot normalise motion.")

        wrist_xy = np.full((n, 2, 2), np.nan)
        hip_xy = np.full((n, 2), np.nan)
        wrist_y = [None] * n
        for i, f in enumerate(frames):
            xy, _ = frame_to_array(f, w, h)
            wrist_xy[i, 0], wrist_xy[i, 1] = xy[9], xy[10]
            if not np.isnan(xy[[11, 12]]).any():
                hip_xy[i] = xy[[11, 12]].mean(0)
            ys = [xy[9][1], xy[10][1]]
            ys = [v for v in ys if not np.isnan(v)]
            wrist_y[i] = None if not ys else -float(np.mean(ys)) / torso  # up = positive

        def speed(track: np.ndarray) -> np.ndarray:
            sm = np.stack([smooth_series(list(track[:, k])) for k in range(2)], axis=1)
            if np.isnan(sm).any():
                return np.zeros(n)
            v = np.linalg.norm(np.diff(sm, axis=0, prepend=sm[:1]), axis=1) * fps / torso
            return v

        sp = speed(wrist_xy[:, 0]) + speed(wrist_xy[:, 1]) + 0.5 * speed(hip_xy)
        sp = smooth_series(list(sp), 5)
        peak = int(np.argmax(sp))
        peak_val = float(sp[peak])
        if peak_val < 1e-6:
            return _invalid(n, fps, "No measurable movement detected in clip.")

        thresh = self._onset_fraction * peak_val
        above = np.flatnonzero(sp[: peak + 1] > thresh)
        onset = int(above[0]) if len(above) else 0

        half = max(2, int(round(self._half * fps)))
        ex_start = max(onset + 2, peak - half)
        ex_end = min(n - 1, peak + half)

        wy = smooth_series(wrist_y)
        if onset < ex_start - 1 and not np.isnan(wy).all():
            seg = wy[onset:ex_start]
            lift = onset + int(np.argmax(seg))
        else:
            lift = (onset + ex_start) // 2
        lift = int(np.clip(lift, onset + 1, max(onset + 1, ex_start - 1)))

        bounds = [
            ("STANCE", 0, max(0, onset - 1)),
            ("BACKLIFT", onset, lift),
            ("STRIDE", min(lift + 1, ex_start - 1), max(min(lift + 1, ex_start - 1), ex_start - 1)),
            ("SHOT_EXECUTION", ex_start, ex_end),
            ("FOLLOW_THROUGH", min(ex_end + 1, n - 1), n - 1),
        ]
        sharp = float(np.clip(peak_val / (np.median(sp) + 1e-6) / 10.0, 0.0, 1.0))
        phases = []
        for name, s, e in bounds:
            e = max(e, s)
            phases.append({
                "phase_name": name,
                "start_frame": int(s), "end_frame": int(e),
                "start_timestamp_ms": round(s / fps * 1000.0, 2),
                "end_timestamp_ms": round(e / fps * 1000.0, 2),
                "phase_confidence": round(0.4 + 0.5 * sharp, 3),
                "phase_valid": True,
            })
        return {
            "total_frames": n,
            "fps": fps,
            "segmentation_valid": True,
            "contact_detection_status": CONTACT_DETECTION_STATUS,
            "phases": phases,
            "peak_motion_frame": peak,
            "method": "WRIST_AND_HIP_SPEED_KINEMATIC_PROXY",
        }
