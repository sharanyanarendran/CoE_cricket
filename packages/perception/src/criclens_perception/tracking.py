"""Batter tracking and keypoint temporal smoothing with confidence gating."""

import math
from typing import Dict, Optional
import numpy as np

from criclens_contracts.models import Joint, PoseFrame, PoseSequence


class OneEuroPointFilter:
    """One Euro filter for adaptive noise filtering on 2D/3D kinematic points."""

    def __init__(
        self,
        min_cutoff: float = 1.0,
        beta: float = 0.007,
        d_cutoff: float = 1.0,
    ) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff

        self.x_prev: Optional[np.ndarray] = None
        self.dx_prev: Optional[np.ndarray] = None
        self.t_prev: Optional[float] = None

    def _smoothing_factor(self, dt: float, cutoff: float) -> float:
        r = 2.0 * math.pi * cutoff * dt
        return r / (r + 1.0)

    def filter(self, x: np.ndarray, t: float) -> np.ndarray:
        if self.t_prev is None or self.x_prev is None:
            self.x_prev = x.copy()
            self.dx_prev = np.zeros_like(x)
            self.t_prev = t
            return x

        dt = max(t - self.t_prev, 1e-4)

        # Estimate derivative
        dx = (x - self.x_prev) / dt
        a_d = self._smoothing_factor(dt, self.d_cutoff)
        dx_hat = a_d * dx + (1.0 - a_d) * (self.dx_prev if self.dx_prev is not None else dx)

        # Adaptive cutoff
        cutoff = self.min_cutoff + self.beta * float(np.linalg.norm(dx_hat))
        a = self._smoothing_factor(dt, cutoff)
        x_hat = a * x + (1.0 - a) * self.x_prev

        self.x_prev = x_hat
        self.dx_prev = dx_hat
        self.t_prev = t
        return x_hat


class PoseTrackerAndSmoother:
    """Applies confidence-gated One Euro filtering across joints in a pose sequence."""

    def __init__(
        self,
        min_cutoff: float = 1.0,
        beta: float = 0.007,
        confidence_gate: float = 0.35,
    ) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.confidence_gate = confidence_gate

    def smooth_sequence(self, sequence: PoseSequence) -> PoseSequence:
        """Filters jitter while maintaining fast kinematic transitions."""
        if not sequence.frames:
            return sequence

        filters: Dict[str, OneEuroPointFilter] = {}
        smoothed_frames = []

        for frame in sequence.frames:
            smoothed_kpts: Dict[str, Joint] = {}
            t = frame.timestamp_sec

            for name, joint in frame.keypoints.items():
                if name not in filters:
                    filters[name] = OneEuroPointFilter(
                        min_cutoff=self.min_cutoff,
                        beta=self.beta,
                    )

                # Confidence gating: if detection confidence is too low, smooth aggressively or freeze
                pt = np.array([joint.x, joint.y, joint.z], dtype=np.float64)
                if joint.confidence >= self.confidence_gate:
                    filtered_pt = filters[name].filter(pt, t)
                else:
                    # Gated fallback: use previous position if available
                    prev = filters[name].x_prev
                    filtered_pt = prev if prev is not None else pt

                smoothed_kpts[name] = Joint(
                    name=name,
                    x=float(filtered_pt[0]),
                    y=float(filtered_pt[1]),
                    z=float(filtered_pt[2]),
                    confidence=joint.confidence,
                )

            smoothed_frames.append(
                PoseFrame(
                    frame_index=frame.frame_index,
                    timestamp_sec=frame.timestamp_sec,
                    keypoints=smoothed_kpts,
                )
            )

        return PoseSequence(
            frames=smoothed_frames,
            fps=sequence.fps,
            metadata=sequence.metadata,
        )
