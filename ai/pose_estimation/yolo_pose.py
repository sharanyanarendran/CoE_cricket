"""
YoloPoseEstimationService: real Ultralytics YOLO-Pose inference (COCO-17).

- Verifies the checkpoint keypoint schema (kpt_shape must be [17, 3]).
- Tracks the batsman across frames (largest-box / centre-proximity seeding, then
  IoU + centre-distance association) so identity stays consistent.
- Runs per-video quality control and attaches a `quality` block to the output.
- Output conforms to contracts/pose_result.schema.json (extra keys are additive).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ai.biomechanics.normalisation import COCO_17_NAMES
from ai.interfaces import IPoseEstimationService
from ai.pose_estimation.weights import DEFAULT_YOLO_WEIGHTS, require_weights

logger = logging.getLogger(__name__)

KEYPOINT_CONF_MIN = 0.3
POSE_VALID_MIN_MEAN_CONF = 0.42
TORSO_JOINTS = ["left_shoulder", "right_shoulder", "left_hip", "right_hip"]
LOWER_JOINTS = ["left_knee", "right_knee", "left_ankle", "right_ankle"]
CORE_JOINTS = TORSO_JOINTS + LOWER_JOINTS
MAX_INTERP_GAP = 3


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / ua) if ua > 0 else 0.0


class BatsmanTracker:
    """Batter-locked single-target tracker with scale continuity and brief occlusion coasting."""

    def __init__(self, max_coast_frames: int = 4):
        self.last_box: np.ndarray | None = None
        self.last_area: float | None = None
        self.ambiguous_frames = 0
        self.miss_streak = 0
        self._max_coast = max_coast_frames

    def select(self, boxes: np.ndarray, confs: np.ndarray, frame_wh: tuple[int, int]) -> int | None:
        if len(boxes) == 0:
            self.miss_streak += 1
            return None
        w, h = frame_wh
        if self.last_box is None:
            # Seed: prefer large, central, confident person.
            scores = []
            for b, c in zip(boxes, confs):
                area = (b[2] - b[0]) * (b[3] - b[1]) / (w * h)
                cx = (b[0] + b[2]) / 2 / w
                cy = (b[1] + b[3]) / 2 / h
                center_weight = max(0.2, 1.0 - 0.8 * abs(cx - 0.5) - 0.3 * abs(cy - 0.55))
                scores.append(area * center_weight * float(c))
            order = np.argsort(scores)[::-1]
            if len(order) > 1 and scores[order[1]] > 0.65 * scores[order[0]]:
                self.ambiguous_frames += 1
            idx = int(order[0])
        else:
            diag = float(np.hypot(w, h))
            scores = []
            for b, c in zip(boxes, confs):
                iou = _iou(self.last_box, b)
                d = float(np.hypot(
                    (b[0] + b[2]) / 2 - (self.last_box[0] + self.last_box[2]) / 2,
                    (b[1] + b[3]) / 2 - (self.last_box[1] + self.last_box[3]) / 2,
                )) / diag
                area = max(1.0, float((b[2] - b[0]) * (b[3] - b[1])))
                scale_sim = min(area, self.last_area) / max(area, self.last_area) if self.last_area else 1.0
                scores.append(iou + 0.25 * scale_sim - 1.2 * d + 0.1 * float(c))
            idx = int(np.argmax(scores))
            # Allow slightly looser re-acquisition after brief coasting
            min_score = -0.35 if self.miss_streak > 0 else -0.20
            if scores[idx] < min_score:
                self.miss_streak += 1
                if self.miss_streak > self._max_coast:
                    self.last_box = None
                    self.last_area = None
                return None
        self.miss_streak = 0
        self.last_box = boxes[idx].copy()
        self.last_area = max(1.0, float((self.last_box[2] - self.last_box[0]) * (self.last_box[3] - self.last_box[1])))
        return idx


class YoloPoseEstimationService(IPoseEstimationService):
    def __init__(
        self,
        weights: str = DEFAULT_YOLO_WEIGHTS,
        device: str | None = None,
        imgsz: int = 640,
        max_frames: int = 360,
        stride: int = 1,
    ):
        # Verify BEFORE touching ultralytics: YOLO(<missing name>) would silently auto-download a model.
        weights_path = require_weights(weights)

        from ultralytics import YOLO  # lazy: heavy import

        self._model = YOLO(str(weights_path))
        kpt_shape = getattr(self._model.model, "kpt_shape", None)
        if kpt_shape is None or list(kpt_shape) != [17, 3]:
            raise ValueError(
                f"Checkpoint '{weights}' has kpt_shape={kpt_shape}; CricLens requires COCO-17 [17, 3]."
            )
        self._weights = weights
        self._device = device
        self._imgsz = imgsz
        self._max_frames = max_frames
        self._stride = max(1, stride)

    # ------------------------------------------------------------------
    def estimate(self, video_path: Path | None, context: dict[str, Any]) -> dict[str, Any]:
        if video_path is None:
            raise ValueError("YoloPoseEstimationService requires a video path.")
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        native_fps = cap.get(cv2.CAP_PROP_FPS) or float(context.get("fps", 30.0))
        fps = float(native_fps if native_fps > 1 else context.get("fps", 30.0))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        tracker = BatsmanTracker()
        frames: list[dict[str, Any]] = []
        blur_scores: list[float] = []
        brightness: list[float] = []
        multi_person_frames = 0
        idx = 0
        kept = 0
        while kept < self._max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % self._stride != 0:
                idx += 1
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            blur_scores.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
            brightness.append(float(gray.mean()))

            res = self._model.predict(frame, imgsz=self._imgsz, verbose=False, device=self._device)[0]
            frames.append(self._frame_record(res, idx, fps, width, height, tracker))
            if res.boxes is not None and len(res.boxes) > 1:
                multi_person_frames += 1
            idx += 1
            kept += 1
        cap.release()

        frames = self._interpolate_and_smooth(frames)
        quality = self._quality_control(
            frames, blur_scores, brightness, multi_person_frames, tracker.ambiguous_frames, width, height, fps
        )
        return {
            "keypoint_schema": "COCO_17",
            "keypoint_names": COCO_17_NAMES,
            "frames": frames,
            "inference_mode": context.get("inference_mode", "PRODUCTION_LOCAL"),
            "model_weights": self._weights,
            "frame_width": width,
            "frame_height": height,
            "fps": fps,
            "quality": quality,
        }

    # ------------------------------------------------------------------
    @staticmethod
    def _recompute_frame_validity(frame: dict[str, Any]) -> None:
        kps = {k["name"]: k for k in frame["keypoints"]}
        mean_conf = float(np.mean([k["confidence"] for k in frame["keypoints"]]))
        torso_ok = all(kps[j]["confidence"] >= KEYPOINT_CONF_MIN for j in TORSO_JOINTS)
        lower_visible = sum(1 for j in LOWER_JOINTS if kps[j]["confidence"] >= KEYPOINT_CONF_MIN)
        frame["pose_confidence"] = round(mean_conf, 4)
        frame["pose_valid"] = bool(mean_conf >= POSE_VALID_MIN_MEAN_CONF and torso_ok and lower_visible >= 2)

    @classmethod
    def _interpolate_and_smooth(cls, frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Fill short (<= MAX_INTERP_GAP) occlusion/motion-blur dropouts and lightly smooth jitter."""
        n = len(frames)
        if n < 3:
            return frames
        num_kps = len(COCO_17_NAMES)
        xs = np.zeros((n, num_kps), dtype=float)
        ys = np.zeros((n, num_kps), dtype=float)
        cs = np.zeros((n, num_kps), dtype=float)
        for i, f in enumerate(frames):
            for j, kp in enumerate(f["keypoints"]):
                xs[i, j] = kp["x_norm"]
                ys[i, j] = kp["y_norm"]
                cs[i, j] = kp["confidence"]

        interp_mask = np.zeros((n, num_kps), dtype=bool)
        for j in range(num_kps):
            valid_idx = np.flatnonzero(cs[:, j] >= KEYPOINT_CONF_MIN)
            if len(valid_idx) < 2:
                continue
            for a, b in zip(valid_idx[:-1], valid_idx[1:]):
                gap = b - a - 1
                if 1 <= gap <= MAX_INTERP_GAP:
                    for t in range(a + 1, b):
                        alpha = (t - a) / (b - a)
                        xs[t, j] = (1.0 - alpha) * xs[a, j] + alpha * xs[b, j]
                        ys[t, j] = (1.0 - alpha) * ys[a, j] + alpha * ys[b, j]
                        cs[t, j] = float(np.clip(0.75 * min(cs[a, j], cs[b, j]), 0.35, 0.85))
                        interp_mask[t, j] = True

        # Confidence-weighted 3-frame smoothing [0.2, 0.6, 0.2] on valid keypoints
        xs_sm = xs.copy()
        ys_sm = ys.copy()
        for j in range(num_kps):
            for i in range(1, n - 1):
                if cs[i, j] < KEYPOINT_CONF_MIN:
                    continue
                w0 = 0.2 * cs[i - 1, j] if cs[i - 1, j] >= KEYPOINT_CONF_MIN else 0.0
                w1 = 0.6 * cs[i, j]
                w2 = 0.2 * cs[i + 1, j] if cs[i + 1, j] >= KEYPOINT_CONF_MIN else 0.0
                wsum = w0 + w1 + w2
                if wsum > 0:
                    xs_sm[i, j] = (w0 * xs[i - 1, j] + w1 * xs[i, j] + w2 * xs[i + 1, j]) / wsum
                    ys_sm[i, j] = (w0 * ys[i - 1, j] + w1 * ys[i, j] + w2 * ys[i + 1, j]) / wsum

        for i, f in enumerate(frames):
            for j, kp in enumerate(f["keypoints"]):
                kp["x_norm"] = float(np.clip(xs_sm[i, j], 0.0, 1.0))
                kp["y_norm"] = float(np.clip(ys_sm[i, j], 0.0, 1.0))
                kp["confidence"] = float(np.clip(cs[i, j], 0.0, 1.0))
                kp["occluded"] = bool(cs[i, j] < KEYPOINT_CONF_MIN)
                if interp_mask[i, j]:
                    kp["interpolated"] = True
            cls._recompute_frame_validity(f)
        return frames

    # ------------------------------------------------------------------
    def _frame_record(self, res, idx: int, fps: float, w: int, h: int, tracker: BatsmanTracker) -> dict:
        ts = round(idx / fps * 1000.0, 2)
        empty = {
            "frame_index": idx,
            "timestamp_ms": ts,
            "pose_confidence": 0.0,
            "pose_valid": False,
            "keypoints": [
                {"name": n, "x_norm": 0.0, "y_norm": 0.0, "confidence": 0.0, "occluded": True}
                for n in COCO_17_NAMES
            ],
        }
        if res.boxes is None or res.keypoints is None or len(res.boxes) == 0:
            return empty
        boxes = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        sel = tracker.select(boxes, confs, (w, h))
        if sel is None:
            return empty
        kp = res.keypoints.data.cpu().numpy()[sel]  # (17, 3) pixel x,y,conf
        kps = []
        for name, (x, y, c) in zip(COCO_17_NAMES, kp):
            visible = c >= KEYPOINT_CONF_MIN
            kps.append({
                "name": name,
                "x_norm": float(np.clip(x / w, 0.0, 1.0)),
                "y_norm": float(np.clip(y / h, 0.0, 1.0)),
                "confidence": float(np.clip(c, 0.0, 1.0)),
                "occluded": bool(not visible),
            })
        rec = {
            "frame_index": idx,
            "timestamp_ms": ts,
            "pose_confidence": 0.0,
            "pose_valid": False,
            "keypoints": kps,
            "bbox_norm": [float(boxes[sel][0] / w), float(boxes[sel][1] / h),
                          float(boxes[sel][2] / w), float(boxes[sel][3] / h)],
        }
        self._recompute_frame_validity(rec)
        return rec

    @staticmethod
    def _estimate_camera_obliqueness(frames: list[dict[str, Any]], w: int, h: int) -> dict[str, Any]:
        """Estimate camera angle from shoulder-width to torso-height ratio in 2D image plane."""
        ratios = []
        for f in frames:
            kps = {k["name"]: k for k in f["keypoints"]}
            if all(kps[j]["confidence"] >= KEYPOINT_CONF_MIN for j in TORSO_JOINTS):
                ls = np.array([kps["left_shoulder"]["x_norm"] * w, kps["left_shoulder"]["y_norm"] * h])
                rs = np.array([kps["right_shoulder"]["x_norm"] * w, kps["right_shoulder"]["y_norm"] * h])
                lh = np.array([kps["left_hip"]["x_norm"] * w, kps["left_hip"]["y_norm"] * h])
                rh = np.array([kps["right_hip"]["x_norm"] * w, kps["right_hip"]["y_norm"] * h])
                torso = float(np.linalg.norm((ls + rs) / 2.0 - (lh + rh) / 2.0))
                if torso > 10.0:
                    ratios.append(float(np.linalg.norm(ls - rs)) / torso)
        if not ratios:
            return {"estimated_view": "UNKNOWN", "shoulder_torso_ratio": None}
        med = float(np.median(ratios))
        if med < 0.45:
            view = "SIDE_ON_LIKELY"
        elif med < 0.72:
            view = "OBLIQUE_LIKELY"
        else:
            view = "FRONT_ON_LIKELY"
        return {"estimated_view": view, "shoulder_torso_ratio": round(med, 3)}

    @classmethod
    def _quality_control(cls, frames, blur, bright, multi_frames, ambiguous, w, h, fps) -> dict[str, Any]:
        n = max(len(frames), 1)
        valid_ratio = sum(1 for f in frames if f["pose_valid"]) / n
        mean_conf = float(np.mean([f["pose_confidence"] for f in frames])) if frames else 0.0
        detected_frames = [f for f in frames if f["pose_confidence"] > 0.05]
        eval_frames = detected_frames if detected_frames else frames
        missing_core = float(np.mean([
            1.0 - np.mean([
                next(k for k in f["keypoints"] if k["name"] == j)["confidence"] >= KEYPOINT_CONF_MIN
                for j in TORSO_JOINTS
            ]) for f in eval_frames
        ])) if eval_frames else 1.0
        valid_frame_count = sum(1 for f in frames if f["pose_valid"])
        interpolated_count = sum(
            1 for f in frames for k in f["keypoints"] if k.get("interpolated")
        )
        median_blur = float(np.median(blur)) if blur else 0.0
        median_bright = float(np.median(bright)) if bright else 0.0
        obliqueness = cls._estimate_camera_obliqueness(frames, w, h)
        flags: list[str] = []
        if valid_ratio < 0.20 and valid_frame_count < 10:
            flags.append("LOW_POSE_CONFIDENCE")
        if missing_core > 0.45:
            flags.append("MISSING_IMPORTANT_JOINTS")
        if median_blur < 40.0:
            flags.append("SEVERE_MOTION_BLUR_OR_LOW_DETAIL")
        if median_bright < 40.0 or median_bright > 225.0:
            flags.append("POOR_LIGHTING")
        if multi_frames / n > 0.5 and ambiguous / n > 0.2:
            flags.append("MULTIPLE_AMBIGUOUS_BATSMEN")
        if min(w, h) < 360:
            flags.append("LOW_RESOLUTION")
        if len(frames) < 10:
            flags.append("VIDEO_TOO_SHORT")
        return {
            "valid_pose_ratio": round(valid_ratio, 4),
            "mean_pose_confidence": round(mean_conf, 4),
            "missing_core_joint_ratio": round(missing_core, 4),
            "interpolated_keypoints": interpolated_count,
            "camera_obliqueness": obliqueness,
            "median_laplacian_variance": round(median_blur, 2),
            "median_brightness": round(median_bright, 2),
            "multi_person_frame_ratio": round(multi_frames / n, 4),
            "flags": flags,
            "usable": not any(f in flags for f in (
                "LOW_POSE_CONFIDENCE", "MISSING_IMPORTANT_JOINTS", "VIDEO_TOO_SHORT",
            )),
        }
