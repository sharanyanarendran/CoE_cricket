"""
KinematicPhaseSegmentationService: temporal phase segmentation from pose motion only.

Phases (contract): STANCE, BACKLIFT, STRIDE, SHOT_EXECUTION, FOLLOW_THROUGH.

Method: body-size-normalised speed of both wrists and the hip centre is smoothed.
  * SHOT_EXECUTION is centred on the peak wrist-speed frame (a kinematic proxy;
    NO ball/bat tracking exists, so this is never reported as ball-bat contact).
  * Movement onset = first frame where speed exceeds a fraction of peak.
  * BACKLIFT = onset -> max wrist elevation before the execution window (bat-raise proxy).
  * STRIDE   = end of backlift -> start of the execution window.
  * STANCE   = analysed start -> onset.   FOLLOW_THROUGH = end of execution window -> analysed end.

Evidence gating (no fabricated boundaries)
  * Tracking discontinuities (the tracked person "teleports" by more than ``JUMP_TORSO`` torso
    heights between frames, i.e. an identity switch / wrong detection) split the clip into
    tracking segments. Only the best segment is analysed; excluded frames are reported.
  * Short (<= 2 frame) position spikes are removed with a median filter before speed is computed.
  * A phase shorter than ``min_phase_frames`` (>= ``MIN_PHASE_FRAMES`` frames and >= ``MIN_PHASE_S``
    seconds) cannot be resolved by the smoothed signal. It is emitted with ``phase_valid=False`` and an
    ``invalidity_reason`` rather than being given an invented boundary.
  * Valid phases are guaranteed ordered, contiguous-or-gapped and NON-overlapping
    (see ``validate_phase_ordering``).

``MIN_PHASE_FRAMES``/``MIN_PHASE_S``/``JUMP_TORSO``/``MIN_PEAK_TO_MEDIAN``/``FLAT_LIFT_TORSO`` are
engineering parameters tied to signal resolution (5-frame smoothing). They are NOT cricket coaching
standards and have not been tuned against labelled phase data.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ai.biomechanics.features import frame_to_array, robust_torso_height, smooth_series
from ai.interfaces import IPhaseSegmentationService

CONTACT_DETECTION_STATUS = "PROXY_ESTIMATED_NO_BALL_BAT_TRACKING"
PHASES = ["STANCE", "BACKLIFT", "STRIDE", "SHOT_EXECUTION", "FOLLOW_THROUGH"]

MIN_PHASE_FRAMES = 3
MIN_PHASE_S = 0.08
JUMP_TORSO = 1.4            # max plausible tracked-body displacement per frame, in torso heights
MIN_PEAK_TO_MEDIAN = 1.22   # below this the motion peak is indistinguishable from static noise
FLAT_LIFT_TORSO = 0.06      # wrist-elevation range (torso units) needed to localise the bat-raise apex


def _invalid(total: int, fps: float, reason: str, warnings: list[dict[str, str]] | None = None,
             extra: dict[str, Any] | None = None) -> dict[str, Any]:
    out = {
        "total_frames": total,
        "fps": fps,
        "segmentation_valid": False,
        "contact_detection_status": CONTACT_DETECTION_STATUS,
        "invalidity_reason": reason,
        "warnings": warnings or [],
        "phases": [
            {
                "phase_name": n, "start_frame": 0, "end_frame": 0,
                "start_timestamp_ms": 0.0, "end_timestamp_ms": 0.0, "duration_ms": 0.0,
                "phase_confidence": 0.0, "phase_valid": False, "invalidity_reason": reason,
            }
            for n in PHASES
        ],
    }
    if extra:
        out.update(extra)
    return out


def validate_phase_ordering(phases: list[dict[str, Any]]) -> list[str]:
    """Return a list of problems with a phase list ([] == physically consistent).

    Checks, over *valid* phases only: canonical order, start <= end, and no overlap between a phase
    and the next valid phase (the next must start strictly after the previous ends).
    """
    problems: list[str] = []
    order = {n: i for i, n in enumerate(PHASES)}
    valid = [p for p in phases if p.get("phase_valid")]
    for p in valid:
        if p["start_frame"] > p["end_frame"]:
            problems.append(f"{p['phase_name']}: start_frame {p['start_frame']} > end_frame {p['end_frame']}")
        if p["start_timestamp_ms"] > p["end_timestamp_ms"]:
            problems.append(f"{p['phase_name']}: start time after end time")
    for prev, cur in zip(valid, valid[1:]):
        if order.get(prev["phase_name"], 0) >= order.get(cur["phase_name"], 0):
            problems.append(f"{prev['phase_name']} listed before/after {cur['phase_name']} out of order")
        if cur["start_frame"] <= prev["end_frame"]:
            problems.append(
                f"{prev['phase_name']} (ends {prev['end_frame']}) overlaps {cur['phase_name']} "
                f"(starts {cur['start_frame']})")
    return problems


def _median_filter(arr: np.ndarray, window: int = 5) -> np.ndarray:
    """Edge-padded running median; removes position spikes shorter than window/2 frames."""
    if len(arr) < window:
        return arr
    pad = window // 2
    padded = np.pad(arr, pad, mode="edge")
    return np.array([np.median(padded[i:i + window]) for i in range(len(arr))])


class KinematicPhaseSegmentationService(IPhaseSegmentationService):
    def __init__(self, onset_fraction: float = 0.15, min_frames: int = 12, exec_half_window_s: float = 0.12):
        self._onset_fraction = onset_fraction
        self._min_frames = min_frames
        self._half = exec_half_window_s

    # ------------------------------------------------------------------
    @staticmethod
    def _tracking_segments(frames: list[dict], centres: np.ndarray, torso: float) -> tuple[list[tuple[int, int]], list[int]]:
        """Split [0, n) at frames where the tracked body centre jumps implausibly. Returns (segments, break_frames)."""
        n = len(frames)
        breaks: list[int] = []
        last_i, last_c = None, None
        for i in range(n):
            c = centres[i]
            if np.isnan(c).any():
                continue
            if last_c is not None:
                gap = i - last_i
                if float(np.linalg.norm(c - last_c)) / torso > JUMP_TORSO * gap:
                    breaks.append(i)
            last_i, last_c = i, c
        edges = [0] + breaks + [n]
        return [(edges[k], edges[k + 1] - 1) for k in range(len(edges) - 1)], breaks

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
        centres = np.full((n, 2), np.nan)
        wrist_y: list[float | None] = [None] * n
        for i, f in enumerate(frames):
            xy, _ = frame_to_array(f, w, h)
            wrist_xy[i, 0], wrist_xy[i, 1] = xy[9], xy[10]
            if not np.isnan(xy[[11, 12]]).any():
                hip_xy[i] = xy[[11, 12]].mean(0)
                centres[i] = hip_xy[i]
            elif not np.isnan(xy[[5, 6]]).any():
                centres[i] = xy[[5, 6]].mean(0)
            ys = [v for v in (xy[9][1], xy[10][1]) if not np.isnan(v)]
            wrist_y[i] = None if not ys else -float(np.mean(ys)) / torso  # up = positive

        warnings: list[dict[str, str]] = []

        # ---- 1. reject tracking discontinuities, analyse the best contiguous segment ----
        segs, breaks = self._tracking_segments(frames, centres, torso)

        def seg_score(se: tuple[int, int]) -> tuple[int, int]:
            a, b = se
            valid = sum(1 for i in range(a, b + 1) if frames[i].get("pose_valid", True))
            return (valid, b - a + 1)

        a, b = max(segs, key=seg_score)
        excluded = [list(se) for se in segs if se != (a, b)]
        if breaks:
            warnings.append({
                "code": "TRACKING_DISCONTINUITY",
                "message": (f"The tracked person jumped between frames at {breaks}; this usually means the "
                            f"detector switched to a different person. Only frames {a}-{b} were analysed; "
                            f"frames {excluded} were excluded."),
            })
        m = b - a + 1
        if m < self._min_frames:
            return _invalid(n, fps, f"Longest continuous tracking segment has only {m} frames; "
                                    f"need at least {self._min_frames}.", warnings,
                            {"analysed_frame_range": [a, b], "excluded_frame_ranges": excluded})

        min_f = max(MIN_PHASE_FRAMES, int(math.ceil(MIN_PHASE_S * fps)))

        # ---- 2. motion signal inside the segment ----
        def speed(track: np.ndarray) -> np.ndarray:
            cols = []
            for k in range(2):
                s = smooth_series(list(track[a:b + 1, k]), 1)  # interpolate gaps only
                if np.isnan(s).any():
                    return np.zeros(m)
                cols.append(smooth_series(list(_median_filter(s, 5)), 5))
            sm = np.stack(cols, axis=1)
            return np.linalg.norm(np.diff(sm, axis=0, prepend=sm[:1]), axis=1) * fps / torso

        sp = speed(wrist_xy[:, 0]) + speed(wrist_xy[:, 1]) + 0.5 * speed(hip_xy)
        sp = smooth_series(list(sp), 5)
        peak = int(np.argmax(sp))
        peak_val = float(sp[peak])
        extra = {"analysed_frame_range": [a, b], "excluded_frame_ranges": excluded}
        if peak_val < 1e-6:
            return _invalid(n, fps, "No measurable movement detected in clip.", warnings, extra)
        ratio = peak_val / (float(np.median(sp)) + 1e-6)
        if ratio < MIN_PEAK_TO_MEDIAN:
            return _invalid(n, fps, f"No distinct motion peak (peak/median speed {ratio:.1f} < "
                                    f"{MIN_PEAK_TO_MEDIAN:.1f}); cannot locate the shot execution.", warnings, extra)

        # Onset must clear the resting-noise floor, capped so short active clips still resolve pre-execution.
        med = float(np.median(sp))
        sigma = 1.4826 * float(np.median(np.abs(sp - med)))
        p25 = float(np.percentile(sp, 25))
        thresh = min(0.60 * peak_val, max(self._onset_fraction * peak_val, p25 + 1.5 * sigma))

        half = max(2, int(round(self._half * fps)))
        ex_start = max(0, peak - half)
        ex_end = min(m - 1, peak + half)
        above = np.flatnonzero(sp[: peak + 1] > thresh)
        onset = int(above[0]) if len(above) else ex_start
        onset = min(onset, ex_start)  # motion cannot begin after the execution window starts

        # ---- 3. boundaries (local indices) with evidence gating ----
        reasons: dict[str, str] = {}
        stance = (0, onset - 1)
        if onset < min_f:
            reasons["STANCE"] = (f"Only {onset} frame(s) before movement onset; need {min_f} "
                                 f"(clip appears to start mid-movement).")

        backlift = stride = None
        window = ex_start - onset  # frames onset .. ex_start-1
        if window < 2 * min_f:
            if window <= 0:
                msg = ("No pre-execution movement rose above the resting-motion noise floor, so backlift and "
                       "stride cannot be located from pose motion (slow movements may be below detectability).")
            else:
                msg = (f"Pre-execution movement window is {window} frame(s) ({window / fps * 1000:.0f} ms); "
                       f"need {2 * min_f} to separate backlift from stride.")
            reasons["BACKLIFT"] = reasons["STRIDE"] = msg
        else:
            wy = smooth_series(wrist_y[a:b + 1])
            lo, hi = onset + min_f - 1, ex_start - 1 - min_f
            seg = wy[lo:hi + 1] if not np.isnan(wy).all() else np.array([])
            if len(seg) > 0 and float(np.nanmax(seg) - np.nanmin(seg)) >= FLAT_LIFT_TORSO:
                lift = lo + int(np.argmax(seg))
                backlift, stride = (onset, lift), (lift + 1, ex_start - 1)
            else:
                # Multi-cue fallback: use hip forward-speed inflection to separate backlift from stride
                hip_sp = speed(hip_xy)
                hseg = hip_sp[lo:hi + 1] if len(hip_sp) > hi else np.array([])
                if len(hseg) > 0 and float(np.nanmax(hseg) - np.nanmin(hseg)) > 0.05:
                    lift = lo + int(np.argmax(hseg))
                    backlift, stride = (onset, lift), (lift + 1, ex_start - 1)
                else:
                    msg = ("Wrist elevation shows no distinct bat-raise apex before the execution window; "
                           "backlift/stride boundary is ambiguous.")
                    reasons["BACKLIFT"] = reasons["STRIDE"] = msg
                    warnings.append({"code": "AMBIGUOUS_BACKLIFT_STRIDE", "message": msg})

        execution = (ex_start, ex_end)
        if ex_end - ex_start + 1 < min_f:
            reasons["SHOT_EXECUTION"] = f"Execution window truncated to {ex_end - ex_start + 1} frame(s) by clip edge."
        follow = (ex_end + 1, m - 1)
        if m - 1 - (ex_end + 1) + 1 < min_f:
            reasons["FOLLOW_THROUGH"] = "Clip ends before enough follow-through frames were observed."

        spans = {
            "STANCE": stance, "BACKLIFT": backlift, "STRIDE": stride,
            "SHOT_EXECUTION": execution, "FOLLOW_THROUGH": follow,
        }
        sharp = float(np.clip(ratio / 10.0, 0.0, 1.0))
        phases = []
        for name in PHASES:
            span = spans[name]
            valid = name not in reasons and span is not None
            if span is None or not valid:
                # Unresolved phase: zero-length marker at the nearest boundary, never an invented interval.
                anchor = {"STANCE": 0, "BACKLIFT": onset, "STRIDE": max(onset, ex_start - 1),
                          "SHOT_EXECUTION": ex_start, "FOLLOW_THROUGH": min(m - 1, ex_end + 1)}[name]
                s = e = a + int(np.clip(anchor, 0, m - 1))
            else:
                s, e = a + span[0], a + span[1]
            phases.append({
                "phase_name": name,
                "start_frame": int(s), "end_frame": int(e),
                "start_timestamp_ms": round(s / fps * 1000.0, 2),
                "end_timestamp_ms": round(e / fps * 1000.0, 2),
                "duration_ms": round((e - s + 1) / fps * 1000.0, 2) if valid else 0.0,
                "phase_confidence": round(0.4 + 0.5 * sharp, 3) if valid else 0.0,
                "phase_valid": bool(valid),
                **({} if valid else {"invalidity_reason": reasons.get(name, "Phase not resolved.")}),
            })

        problems = validate_phase_ordering(phases)
        if problems:  # defensive: never emit inconsistent phases
            return _invalid(n, fps, "Internal phase-ordering check failed: " + "; ".join(problems), warnings, extra)

        unassigned = []
        if "BACKLIFT" in reasons and window > 0:
            unassigned.append([a + onset, a + ex_start - 1])
        return {
            "total_frames": n,
            "fps": fps,
            "segmentation_valid": phases[3]["phase_valid"],
            "contact_detection_status": CONTACT_DETECTION_STATUS,
            "phases": phases,
            "peak_motion_frame": a + peak,
            "method": "WRIST_AND_HIP_SPEED_KINEMATIC_PROXY",
            "min_phase_frames": min_f,
            "analysed_frame_range": [a, b],
            "excluded_frame_ranges": excluded,
            "unassigned_frame_ranges": unassigned,
            "warnings": warnings,
        }
