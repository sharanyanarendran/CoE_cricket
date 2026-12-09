#!/usr/bin/env python3
"""
Real-Video Regression Benchmark for CricLens AI Pipeline.

Evaluates pose usability, phase segmentation coverage, biomechanical index,
kinematic sequencing, and counterfactual generation across real cricket clips
(demo_clips + stratified hold-out clips from cricshot/test when available).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from ai.assessment.counterfactual import compute_counterfactuals
from ai.assessment.evaluator import AssessmentEvaluator
from ai.biomechanics.full_calculator import FullBiomechanicsCalculator
from ai.biomechanics.kinematic_sequencing import compute_kinematic_sequencing
from ai.phase_segmentation.kinematic import KinematicPhaseSegmentationService
from ai.pose_estimation.yolo_pose import YoloPoseEstimationService
from ai.shot_recognition.inference import TorchShotRecognitionService


def main() -> None:
    pose_svc = YoloPoseEstimationService(weights="yolo11n-pose.pt")
    phase_svc = KinematicPhaseSegmentationService()
    bio_svc = FullBiomechanicsCalculator()
    eval_svc = AssessmentEvaluator()
    shot_svc = TorchShotRecognitionService()

    demo_dir = repo_root / "backend/app/static/demo_clips"
    clips = [p for p in sorted(demo_dir.glob("*.mp4")) if "WhatsApp" not in p.name]

    # Add up to 10 stratified real clips from cricshot/test if present
    test_root = repo_root / "data/raw/cricshot/cricketshot/test"
    if test_root.exists():
        for cls_dir in sorted(test_root.iterdir()):
            if cls_dir.is_dir():
                vids = sorted(cls_dir.glob("*.avi")) + sorted(cls_dir.glob("*.mp4"))
                if vids:
                    clips.append(vids[0])

    rows = []
    for p in clips:
        t0 = time.perf_counter()
        shot = shot_svc.recognize(p, {"inference_mode": "PRODUCTION_LOCAL"})
        pose = pose_svc.estimate(p, {"inference_mode": "PRODUCTION_LOCAL"})
        phases = phase_svc.segment(pose, {})
        bio = bio_svc.calculate(pose, phases, {"batsman_handedness": "RIGHT"})
        assess = eval_svc.assess(shot, bio, {"batsman_handedness": "RIGHT"})
        seq = compute_kinematic_sequencing(pose, phases, {"batsman_handedness": "RIGHT"})
        cf = compute_counterfactuals(assess)
        dt_ms = round((time.perf_counter() - t0) * 1000, 1)

        q = pose["quality"]
        valid_ph = sum(1 for ph in phases["phases"] if ph["phase_valid"])
        bi = assess.get("biomechanical_index") or {}
        row = {
            "clip": f"{p.parent.name}/{p.name}",
            "shot": shot.get("shot_id") or shot.get("status"),
            "shot_conf": round(float(shot.get("confidence") or 0.0), 3),
            "usable_pose": bool(q.get("usable")),
            "valid_pose_ratio": q.get("valid_pose_ratio"),
            "interpolated_kps": q.get("interpolated_keypoints", 0),
            "seg_valid": bool(phases.get("segmentation_valid")),
            "valid_phases": valid_ph,
            "bio_index": bi.get("score"),
            "grade": bi.get("grade"),
            "seq_pattern": seq.get("pattern"),
            "seq_score": seq.get("sequencing_score"),
            "cf_fixes": len(cf.get("adjustments", [])),
            "latency_ms": dt_ms,
        }
        rows.append(row)
        print(
            f"{row['clip']:30s} | shot={str(row['shot']):14s} ({row['shot_conf']:.2f}) | "
            f"pose={row['usable_pose']!s:5s} ({row['valid_pose_ratio']:.2f}) | "
            f"seg={row['seg_valid']!s:5s} ({row['valid_phases']}/5) | "
            f"idx={str(row['bio_index']):>5s} ({row['grade']}) | "
            f"seq={str(row['seq_pattern']):24s} | {row['latency_ms']:6.0f}ms"
        )

    n = max(len(rows), 1)
    summary = {
        "total_clips": len(rows),
        "usable_pose_rate": round(sum(1 for r in rows if r["usable_pose"]) / n, 3),
        "valid_segmentation_rate": round(sum(1 for r in rows if r["seg_valid"]) / n, 3),
        "avg_valid_phases": round(sum(r["valid_phases"] for r in rows) / n, 2),
        "assessed_clips": sum(1 for r in rows if r["bio_index"] is not None),
        "avg_latency_ms": round(sum(r["latency_ms"] for r in rows) / n, 1),
        "results": rows,
    }
    out_path = repo_root / "docs/real_video_benchmark.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print("\n=== BENCHMARK SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2))


if __name__ == "__main__":
    main()
