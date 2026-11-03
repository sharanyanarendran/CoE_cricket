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
