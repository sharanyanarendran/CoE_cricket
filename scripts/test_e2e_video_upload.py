#!/usr/bin/env python3
"""
End-to-End Real Video Upload and Async Lifecycle Verification Script.
Uploads tests/fixtures/sample_cricket_clip.mp4 to the running backend,
tracks state machine transitions, and validates completed output.
"""

import os
import sys
import time
import httpx
from pathlib import Path

VIDEO_PATH = Path("tests/fixtures/sample_cricket_clip.mp4")
BASE_URL = "http://127.0.0.1:8000"


def main():
    if not VIDEO_PATH.exists():
        print(f"Error: {VIDEO_PATH} does not exist!")
        sys.exit(1)

    print(f"[*] Starting E2E verification with real video file: {VIDEO_PATH}")
    print(f"    File size: {VIDEO_PATH.stat().st_size:,} bytes")

    client = httpx.Client(base_url=BASE_URL, timeout=30.0)

    # 1. Health check
    health_resp = client.get("/api/v1/health")
    print(f"[1] Health Check Response ({health_resp.status_code}):", health_resp.json())
    assert health_resp.status_code == 200

    # 2. Record temporary directory state before upload
    temp_criclens_before = [f for f in os.listdir("/tmp") if "criclens_" in f]
    print(f"[*] Pre-upload /tmp criclens files count: {len(temp_criclens_before)}")

    # 3. Post video upload
    print("[2] Uploading real MP4 video via multipart/form-data...")
    with open(VIDEO_PATH, "rb") as vf:
        files = {"video": ("sample_cricket_clip.mp4", vf, "video/mp4")}
        data = {
            "fps": "60",
            "camera_view": "SIDE_ON_OFF_SIDE",
            "batsman_handedness": "RIGHT",
            "device_model": "iPhone 15 Pro",
        }
        upload_resp = client.post("/api/v1/analyze", files=files, data=data)

    print(f"[3] Upload Response ({upload_resp.status_code}):", upload_resp.json())
    assert upload_resp.status_code == 200
    job_data = upload_resp.json()
    job_id = job_data["job_id"]
    poll_url = job_data["poll_url"]
    print(f"    Enqueued Job ID: {job_id}")
    print(f"    Polling URL: {poll_url}")

    # 4. Poll job status through lifecycle
    print("[4] Polling job lifecycle transitions...")
    seen_stages = []
    final_result = None

    for attempt in range(120):
        status_resp = client.get(f"/api/v1/jobs/{job_id}")
        assert status_resp.status_code == 200
        st = status_resp.json()
        stage = st["current_stage"]
        pct = st["progress_pct"]
        status = st["status"]

        if not seen_stages or seen_stages[-1] != stage:
            seen_stages.append(stage)
            print(f"    -> [Step {len(seen_stages)}] Status: {status:<10} | Stage: {stage:<25} | Progress: {pct:.1f}%")

        if status in ("COMPLETED", "ABSTAINED", "FAILED"):
            final_result = st
            break
        time.sleep(0.15)

    assert final_result is not None, "Job did not complete within timeout!"
    print(f"[5] Terminal Job Status reached: {final_result['status']}")
    print(f"    Stages observed in order: {' -> '.join(seen_stages)}")

    # 5. Inspect final result payload
    result_payload = final_result["result"]
    assert result_payload is not None, "Result payload is missing!"
    print("\n[6] Completed Payload Verification:")
    for key in ["shot_result", "pose_result", "phase_segmentation", "biomechanics", "assessment", "feedback"]:
        present = key in result_payload
        print(f"    • {key:<22}: {'✅ Present' if present else '❌ Missing'}")
        assert present, f"Missing key {key}"

    # Detailed checks on real outputs
    shot = result_payload["shot_result"]
    print(f"    -> Shot Status: {shot['status']}, Shot ID: {shot.get('shot_id')}, Confidence: {shot.get('confidence')}")

    phases = result_payload["phase_segmentation"]["phases"]
    print(f"    -> Detected Phases ({len(phases)}): {[p['phase_name'] for p in phases]}")
    print(f"    -> Contact Detection Status: {result_payload['phase_segmentation']['contact_detection_status']}")

    bio_metrics = result_payload["biomechanics"]["metrics"]
    print(f"    -> Biomechanics metrics ({len(bio_metrics)}):")
    for m in bio_metrics:
        print(f"       - {m['display_name']}: {m['value']} {m['unit']} ({m['dimensionality_class']})")

    assessment = result_payload["assessment"]
    print(f"    -> Assessment status: {assessment['overall_status']}, Technique score: {assessment['technique_score']} ({assessment['technique_score_disclaimer']})")

    feedback = result_payload["feedback"]
    print(f"    -> Feedback Mode: {feedback['feedback_mode']}")
    print(f"    -> Feedback Summary: {feedback['summary']}")

    # 6. Verify temporary file cleanup
    time.sleep(0.2)
    temp_criclens_after = [f for f in os.listdir("/tmp") if "criclens_" in f]
    leaked_files = set(temp_criclens_after) - set(temp_criclens_before)
    print(f"\n[7] Temp File Cleanup Verification:")
    print(f"    Post-analysis /tmp criclens files count: {len(temp_criclens_after)}")
    print(f"    Leaked temporary files: {len(leaked_files)}")
    assert len(leaked_files) == 0, f"Leaked temporary video files detected: {leaked_files}"
    print("    ✅ All temporary uploaded video files were completely cleaned up!")

    print("\n======================================================================")
    print("✅ END-TO-END VIDEO UPLOAD & ASYNC LIFECYCLE VERIFIED 100% SUCCESSFULLY!")
    print("======================================================================")


if __name__ == "__main__":
    main()

