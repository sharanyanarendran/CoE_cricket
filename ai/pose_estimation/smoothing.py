"""
Confidence-gated One Euro temporal filter for smooth, low-lag pose keypoints.

Adapts the cutoff frequency dynamically based on keypoint velocity:
  - Slow / stationary phases (e.g. stance): heavy smoothing removes jitter.
  - High-velocity phases (e.g. downswing / impact): high cutoff preserves speed & timing.
  - Low-confidence detections (< confidence_gate): freezes to the previous valid point.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


class OneEuroPointFilter:
    """Adaptive velocity-dependent One Euro filter for 2D/3D points."""

    def __init__(
        self,
        min_cutoff: float = 1.0,
        beta: float = 0.007,
        d_cutoff: float = 1.0,
    ) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)

        self.x_prev: np.ndarray | None = None
        self.dx_prev: np.ndarray | None = None
        self.t_prev: float | None = None

    @staticmethod
    def _smoothing_factor(dt: float, cutoff: float) -> float:
        r = 2.0 * math.pi * cutoff * dt
        return r / (r + 1.0)

    def filter(self, x: np.ndarray, t: float) -> np.ndarray:
        x_arr = np.asarray(x, dtype=np.float64)
        if self.t_prev is None or self.x_prev is None:
            self.x_prev = x_arr.copy()
            self.dx_prev = np.zeros_like(x_arr)
            self.t_prev = float(t)
            return x_arr.copy()

        dt = max(float(t) - self.t_prev, 1e-4)

        dx = (x_arr - self.x_prev) / dt
        a_d = self._smoothing_factor(dt, self.d_cutoff)
        dx_hat = a_d * dx + (1.0 - a_d) * (self.dx_prev if self.dx_prev is not None else dx)

        cutoff = self.min_cutoff + self.beta * float(np.linalg.norm(dx_hat))
        a = self._smoothing_factor(dt, cutoff)
        x_hat = a * x_arr + (1.0 - a) * self.x_prev

        self.x_prev = x_hat
        self.dx_prev = dx_hat
        self.t_prev = float(t)
        return x_hat


def apply_one_euro_smoothing(
    xs: np.ndarray,
    ys: np.ndarray,
    cs: np.ndarray,
    timestamps_s: np.ndarray,
    confidence_gate: float = 0.30,
    min_cutoff: float = 1.2,
    beta: float = 0.015,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply confidence-gated One Euro filtering across an (N, K) keypoint array."""
    n, num_kps = xs.shape
    xs_out = xs.copy()
    ys_out = ys.copy()
    if n < 2:
        return xs_out, ys_out

    for j in range(num_kps):
        flt = OneEuroPointFilter(min_cutoff=min_cutoff, beta=beta)
        for i in range(n):
            t = float(timestamps_s[i])
            if cs[i, j] >= confidence_gate:
                pt = flt.filter(np.array([xs[i, j], ys[i, j]], dtype=np.float64), t)
                xs_out[i, j] = pt[0]
                ys_out[i, j] = pt[1]
            elif flt.x_prev is not None:
                xs_out[i, j] = flt.x_prev[0]
                ys_out[i, j] = flt.x_prev[1]
    return xs_out, ys_out
