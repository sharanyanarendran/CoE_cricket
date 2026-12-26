"""
Skeleton overlay renderer: original video + COCO-17 skeleton + joint-angle labels + phase label + confidence bar.
Output is H.264/yuv420p MP4 (iOS-playable) when ffmpeg is available, else mp4v.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ai.biomechanics.normalisation import COCO_17_INDEX

EDGES = [
    ("left_shoulder", "right_shoulder"), ("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"), ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"), ("left_hip", "right_hip"), ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"), ("right_hip", "right_knee"), ("right_knee", "right_ankle"),
    ("nose", "left_eye"), ("nose", "right_eye"), ("left_eye", "left_ear"), ("right_eye", "right_ear"),
]
# (feature on front/back side, joint keypoint) used for angle labels
ANGLE_LABELS = [("front_knee_flexion", "F_knee"), ("back_knee_flexion", "B_knee"),
                ("front_elbow_angle", "F_elbow"), ("back_elbow_angle", "B_elbow")]
PHASE_COLORS = {"STANCE": (200, 200, 200), "BACKLIFT": (255, 200, 80), "STRIDE": (80, 220, 255),
                "SHOT_EXECUTION": (80, 255, 120), "FOLLOW_THROUGH": (255, 120, 220)}
CONF_MIN = 0.3


def _phase_for(frame_idx: int, phases: list[dict]) -> str | None:
    for p in phases:
        if p.get("phase_valid") and p["start_frame"] <= frame_idx <= p["end_frame"]:
            return p["phase_name"]
    return None


def _draw_dashed_line(
    img: np.ndarray,
    p1: tuple[int, int],
    p2: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int = 2,
    dash_len: int = 7,
) -> None:
    dist = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
    if dist < 2.0:
        return
    steps = max(1, int(dist // dash_len))
    for i in range(0, steps, 2):
        t0 = i / steps
        t1 = min(1.0, (i + 1) / steps)
        x0 = int(p1[0] + (p2[0] - p1[0]) * t0)
        y0 = int(p1[1] + (p2[1] - p1[1]) * t0)
        x1 = int(p1[0] + (p2[0] - p1[0]) * t1)
        y1 = int(p1[1] + (p2[1] - p1[1]) * t1)
        cv2.line(img, (x0, y0), (x1, y1), color, thickness, cv2.LINE_AA)


def _compute_angle_deg(a: tuple[int, int], b: tuple[int, int], c: tuple[int, int]) -> float | None:
    v1 = np.array([a[0] - b[0], a[1] - b[1]], dtype=np.float64)
    v2 = np.array([c[0] - b[0], c[1] - b[1]], dtype=np.float64)
    n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
    if n1 < 1e-3 or n2 < 1e-3:
        return None
    cos_a = max(-1.0, min(1.0, float(np.dot(v1, v2) / (n1 * n2))))
    return float(np.degrees(np.arccos(cos_a)))


def _draw_counterfactual_ghost(
    img: np.ndarray,
    pts: dict[str, tuple[int, int]],
    front: str,
) -> None:
    """Draw personalized 'Idealized You' counterfactual ghost during STRIDE / SHOT_EXECUTION."""
    hip = pts.get(f"{front}_hip")
    knee = pts.get(f"{front}_knee")
    ankle = pts.get(f"{front}_ankle")
    nose = pts.get("nose")
    ls, rs = pts.get("left_shoulder"), pts.get("right_shoulder")
    lh, rh = pts.get("left_hip"), pts.get("right_hip")
    if not (hip and knee and ankle and nose and ls and rs and lh and rh):
        return

    mid_sh = ((ls[0] + rs[0]) // 2, (ls[1] + rs[1]) // 2)
    mid_hip = ((lh[0] + rh[0]) // 2, (lh[1] + rh[1]) // 2)
    torso_h = max(20.0, float(np.hypot(mid_sh[0] - mid_hip[0], mid_sh[1] - mid_hip[1])))

    dir_sign = 1.0 if ankle[0] >= mid_hip[0] else -1.0
    knee_angle = _compute_angle_deg(hip, knee, ankle) or 125.0
    knee_shift_x = dir_sign * max(0.0, (knee_angle - 125.0) * 0.45)
    hip_drop_y = max(0.0, (knee_angle - 125.0) * 0.35)

    g_knee = (int(knee[0] + knee_shift_x), int(knee[1] + hip_drop_y * 0.25))
    g_hip = (int(hip[0] + knee_shift_x * 0.5), int(hip[1] + hip_drop_y))
    g_mid_hip = (int(mid_hip[0] + knee_shift_x * 0.5), int(mid_hip[1] + hip_drop_y))
    clamped_dx = max(-0.35 * torso_h, min(0.35 * torso_h, float(g_knee[0] - nose[0])))
    g_mid_sh = (int(mid_sh[0] + clamped_dx * 0.75), int(mid_sh[1] + hip_drop_y * 0.65))
    g_nose = (int(nose[0] + clamped_dx), int(nose[1] + hip_drop_y * 0.65))

    ghost_overlay = img.copy()
    ghost_col = (180, 240, 120)
    chain = [g_nose, g_mid_sh, g_mid_hip, g_hip, g_knee, ankle]
    for p1, p2 in zip(chain[:-1], chain[1:]):
        _draw_dashed_line(ghost_overlay, p1, p2, ghost_col, thickness=2, dash_len=7)
    for pt in chain[:-1]:
        cv2.circle(ghost_overlay, pt, 4, ghost_col, 1, cv2.LINE_AA)
    # Head-over-front-knee plumb line
    _draw_dashed_line(ghost_overlay, nose, (nose[0], knee[1]), (80, 220, 255), thickness=1, dash_len=6)
    cv2.addWeighted(ghost_overlay, 0.72, img, 0.28, 0, img)


def render_overlay(video_path: Path, pose_result: dict[str, Any], phase_seg: dict[str, Any],
                   biomech: dict[str, Any], out_path: Path, max_side: int = 960) -> Path:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open {video_path}")
    fps = float(pose_result.get("fps") or cap.get(cv2.CAP_PROP_FPS) or 30.0)
    w0, h0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale = min(1.0, max_side / max(w0, h0))
    w, h = int(w0 * scale) // 2 * 2, int(h0 * scale) // 2 * 2
    frames = {f["frame_index"]: f for f in pose_result.get("frames", [])}
    feats = {f["frame_index"]: f for f in biomech.get("per_frame_features", [])}
    phases = phase_seg.get("phases", [])
    handed = biomech.get("batsman_handedness", "RIGHT")
    front, back = ("right", "left") if handed == "LEFT" else ("left", "right")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".raw.mp4")
    writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    idx = 0
    last_idx = max(frames) if frames else -1
    while idx <= last_idx:
        ok, img = cap.read()
        if not ok:
            break
        img = cv2.resize(img, (w, h))
        f = frames.get(idx)
        if f:
            pts = {}
            for kp in f["keypoints"]:
                if kp["confidence"] >= CONF_MIN and not kp.get("occluded"):
                    pts[kp["name"]] = (int(kp["x_norm"] * w), int(kp["y_norm"] * h))
            for a, b in EDGES:
                if a in pts and b in pts:
                    cv2.line(img, pts[a], pts[b], (60, 255, 120), 2, cv2.LINE_AA)
            for name, p in pts.items():
                cv2.circle(img, p, 4, (0, 170, 255), -1, cv2.LINE_AA)
            cur_phase = _phase_for(idx, phases)
            if cur_phase in ("STRIDE", "SHOT_EXECUTION"):
                _draw_counterfactual_ghost(img, pts, front)
            ff = feats.get(idx, {}).get("features", {})
            for feat, joint in ANGLE_LABELS:
                side = front if joint[0] == "F" else back
                name = f"{side}_{joint[2:]}"
                val = ff.get(feat)
                if val is not None and name in pts:
                    x, y = pts[name]
                    cv2.putText(img, f"{val:.0f}", (x + 6, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 3, cv2.LINE_AA)
                    cv2.putText(img, f"{val:.0f}", (x + 6, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 1, cv2.LINE_AA)
            conf = f.get("pose_confidence", 0.0)
            cv2.rectangle(img, (10, h - 22), (10 + int(120 * conf), h - 10), (60, 220, 120) if conf >= 0.5 else (60, 60, 230), -1)
            cv2.rectangle(img, (10, h - 22), (130, h - 10), (255, 255, 255), 1)
            cv2.putText(img, f"pose conf {conf:.2f}", (138, h - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        ph = _phase_for(idx, phases)
        if ph:
            col = PHASE_COLORS.get(ph, (255, 255, 255))
            cv2.rectangle(img, (0, 0), (w, 30), (20, 20, 30), -1)
            cv2.putText(img, ph.replace("_", " "), (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.65, col, 2, cv2.LINE_AA)
        writer.write(img)
        idx += 1
    cap.release()
    writer.release()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if shutil.which("ffmpeg"):
        r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                            "-movflags", "+faststart", str(out_path)], capture_output=True)
        if r.returncode == 0:
            tmp.unlink(missing_ok=True)
            return out_path
    tmp.replace(out_path)
    return out_path
