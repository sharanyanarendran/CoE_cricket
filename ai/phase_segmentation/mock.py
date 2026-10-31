"""
MockPhaseSegmentationService: Deterministic mock for testing and development.
Returns a fixed 5-phase segmentation without any ML model dependency.
contact_detection_status is always PROXY_ESTIMATED_NO_BALL_BAT_TRACKING.
"""

from __future__ import annotations

from typing import Any

from ai.interfaces import IPhaseSegmentationService

CONTACT_DETECTION_STATUS = "PROXY_ESTIMATED_NO_BALL_BAT_TRACKING"

# Default phase proportions (fraction of total frames) for the mock
_DEFAULT_PHASE_PROPORTIONS = [
    ("STANCE",         0.00, 0.15),
    ("BACKLIFT",       0.15, 0.35),
    ("STRIDE",         0.35, 0.55),
    ("SHOT_EXECUTION", 0.55, 0.75),
    ("FOLLOW_THROUGH", 0.75, 1.00),
]


class MockPhaseSegmentationService(IPhaseSegmentationService):
    """
    Deterministic mock that partitions total_frames into 5 canonical phases
    using fixed proportions. No ML model is invoked.

    contact_detection_status is always PROXY_ESTIMATED_NO_BALL_BAT_TRACKING —
    the system never tracks ball or bat contact.
    """

    def __init__(
        self,
        phase_confidence: float = 0.85,
        force_invalid: bool = False,
        invalid_reason: str = "Mock forced invalid segmentation",
    ):
        self._phase_confidence = phase_confidence
        self._force_invalid = force_invalid
        self._invalid_reason = invalid_reason

    def segment(self, pose_result: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        frames = pose_result.get("frames", [])
        fps = context.get("fps", 30.0)
        total_frames = len(frames) if frames else 1

        if self._force_invalid:
            return {
                "total_frames": total_frames,
                "fps": fps,
                "segmentation_valid": False,
                "contact_detection_status": CONTACT_DETECTION_STATUS,
                "phases": [
                    {
                        "phase_name": name,
                        "start_frame": 0,
                        "end_frame": 0,
                        "start_timestamp_ms": 0.0,
                        "end_timestamp_ms": 0.0,
                        "phase_confidence": 0.0,
                        "phase_valid": False,
                        "invalidity_reason": self._invalid_reason,
                    }
                    for name, _, _ in _DEFAULT_PHASE_PROPORTIONS
                ],
            }

        phases = []
        for phase_name, start_ratio, end_ratio in _DEFAULT_PHASE_PROPORTIONS:
            start_f = int(total_frames * start_ratio)
            end_f = max(start_f, int(total_frames * end_ratio) - 1)
            start_ms = (start_f / fps) * 1000.0
            end_ms = (end_f / fps) * 1000.0
            phases.append({
                "phase_name": phase_name,
                "start_frame": start_f,
                "end_frame": end_f,
                "start_timestamp_ms": round(start_ms, 2),
                "end_timestamp_ms": round(end_ms, 2),
                "phase_confidence": self._phase_confidence,
                "phase_valid": True,
            })

        return {
            "total_frames": total_frames,
            "fps": fps,
            "segmentation_valid": True,
            "contact_detection_status": CONTACT_DETECTION_STATUS,
            "phases": phases,
        }
