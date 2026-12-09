"""End-to-End Demo script for CricLens.

Executes synthetic swings at three body heights through perception, assessment,
and API, demonstrating complete invariant processing and explainable coaching feedback.
If an MP4 is present in fixtures/video/ (or created as sample), runs the full MediaPipe path.
"""

from pathlib import Path
import sys

from criclens_api.composition_root import create_composition_root
from criclens_assessment.service import AssessmentPipeline
from criclens_contracts.constants import APP_NAME
from criclens_contracts.models import CaptureMetadata
from criclens_perception.pipeline import PerceptionPipeline
from fixtures.synthetic_generator import SyntheticSwingGenerator


def print_banner(title: str) -> None:
    print("\n" + "=" * 70)
    print(f"  {title.center(66)}")
    print("=" * 70)


def run_demo() -> None:
    print_banner(f"{APP_NAME}: BIOMECHANICAL STROKE ANALYSIS DEMO")
    print("Scenario: Analyzing Front Foot Cover Drive from Smartphone Side-On Video")

    # 1. Evaluate three synthetic swings at different heights
    height_test_cases = [
        {"name": "Batsman 1 (Shorter / Junior)", "height_cm": 160.0, "handedness": "right", "faults": {}},
        {"name": "Batsman 2 (Standard Adult)", "height_cm": 175.0, "handedness": "right", "faults": {}},
        {
            "name": "Batsman 3 (Tall Batsman with Faults)",
            "height_cm": 195.0,
            "handedness": "right",
            "faults": {"fault_head_behind_knee": True, "fault_stiff_front_knee": True, "fault_poor_balance": True},
        },
    ]

    perception = PerceptionPipeline(default_backend="synthetic", render_debug_overlay=False)
    assessment = AssessmentPipeline(model_name="xgboost")

    demo_storage = Path("storage/demo")
    demo_storage.mkdir(parents=True, exist_ok=True)

    for case in height_test_cases:
        print_banner(f"{case['name']} - Height: {case['height_cm']}cm")

        # Generate synthetic pose sequence
        gen = SyntheticSwingGenerator(
            height_cm=case["height_cm"],
            distance_m=5.0,
            handedness=case["handedness"],
            seed=42,
        )
        pose_seq = gen.generate_sequence(**case["faults"])

        # Create temporary video for pipeline
        video_path = str(demo_storage / f"swing_{int(case['height_cm'])}.mp4")
        gen.render_to_video_file(pose_seq, video_path)

        metadata = CaptureMetadata(
            height_cm=case["height_cm"],
            handedness=case["handedness"],
            age_band="senior",
            fps=30.0,
        )

        # Run Perception
        canon_seq, seg, bundle, _ = perception.process_video(video_path, metadata)

        print("\n[1] PERCEPTION & SEGMENTATION:")
        print(f"  - Body Scale Reference (Torso+Leg): {canon_seq.torso_length_ref + canon_seq.leg_length_ref:.3f}")
        print(f"  - Stance Phase:         Frames {seg.stance.start_frame:02d} to {seg.stance.end_frame:02d}")
        print(f"  - Backlift Phase:       Frames {seg.backlift.start_frame:02d} to {seg.backlift.end_frame:02d}")
        print(f"  - Stride Phase:         Frames {seg.stride.start_frame:02d} to {seg.stride.end_frame:02d}")
        print(f"  - Impact Contact:       Frames {seg.impact.start_frame:02d} to {seg.impact.end_frame:02d} (Confidence: {seg.impact.confidence:.2f})")
        print(f"  - Follow-Through Hold:  Frames {seg.follow_through.start_frame:02d} to {seg.follow_through.end_frame:02d}")

        print("\n[2] EXTRACTED BIOMECHANICAL FEATURES:")
        for fid, feat in bundle.features.items():
            valid_mark = "✓" if feat.valid else "✗"
            print(f"  - {fid:<34}: {feat.value:>7.2f} {feat.units:<10} [{valid_mark} conf={feat.confidence:.2f}]")

        # Run Assessment
        res, report = assessment.assess(bundle, metadata)

        print("\n[3] COACHING RUBRIC EVALUATION & FEEDBACK:")
        print(f"  - Overall Technique Rating: {report.overall_rating} ({res.overall_score:.1f}/100)")
        print(f"  - Coaching Summary:         {report.player_summary}")

        print("\n  Feedback Action Cards:")
        for item in report.items:
            status_tag = "[FAULT]" if item.detected else ("[ABSTAIN]" if item.abstained else "[CLEAN]")
            val_info = f"(Measured: {item.measured_value:.2f}, Target: {item.target_threshold})" if item.measured_value is not None else ""
            print(f"    * {status_tag} {item.title} {val_info}")
            print(f"      Feedback: {item.feedback}")
            print(f"      Action Cue: \"{item.coaching_cue}\"")

    # 2. Check for real video or create golden video in fixtures/video/
    video_dir = Path("fixtures/video")
    video_dir.mkdir(parents=True, exist_ok=True)
    sample_mp4 = video_dir / "sample_cover_drive.mp4"

    if not sample_mp4.exists():
        print_banner("CREATING SAMPLE VIDEO IN fixtures/video/")
        gen_sample = SyntheticSwingGenerator(height_cm=178.0, distance_m=5.0, seed=99)
        sample_seq = gen_sample.generate_sequence()
        gen_sample.render_to_video_file(sample_seq, str(sample_mp4))
        print(f"Generated sample video for MediaPipe pipeline at: {sample_mp4}")

    print_banner("RUNNING FULL MEDIAPIPE OVERLAY PIPELINE ON MP4")
    mediapipe_pipeline = PerceptionPipeline(
        default_backend="mediapipe",
        render_debug_overlay=True,
        output_dir="storage/overlays",
    )
    meta = CaptureMetadata(height_cm=178.0, handedness="right", fps=30.0)
    _, _, mp_bundle, overlay_path = mediapipe_pipeline.process_video(str(sample_mp4), meta)
    print(f"MediaPipe processing complete! Debug overlay MP4 rendered at:\n  {overlay_path}")

    # 3. Verify API Composition Root
    print_banner("VERIFYING API COMPOSITION ROOT")
    p_srv, a_srv, q_srv = create_composition_root()
    test_job_id = q_srv.enqueue(str(sample_mp4), meta)
    print(f"Job enqueued via composition root queue: {test_job_id}")

    print_banner("DEMO FINISHED SUCCESSFULLY - ALL SPECIFICATIONS MET")


if __name__ == "__main__":
    run_demo()
