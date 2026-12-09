"""
Analysis Pipeline Orchestrator.

MOCK mode      -> deterministic mock services (no weights needed).
PRODUCTION_*   -> real services: shot classifier, YOLO-Pose, kinematic phases, 2D biomechanics,
                  rule-based assessment, overlay rendering, then Gemini (with deterministic fallback).

Blocking CPU/GPU work runs in worker threads (asyncio.to_thread) so the event loop stays responsive.
Results are persisted to <results_dir>/<job_id>/result.json so they survive a server restart.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from pathlib import Path
from typing import Any

from backend.app.core.config import Settings
from backend.app.services.gemini_feedback_service import GeminiFeedbackService
from backend.app.services.job_manager import InMemoryJobManager
from backend.app.services.mock_ai_responses import (
    get_mock_assessment,
    get_mock_biomechanics,
    get_mock_phase_segmentation,
    get_mock_pose_result,
    get_mock_shot_result,
)

logger = logging.getLogger(__name__)


def result_path(settings: Settings, job_id: str) -> Path:
    return Path(settings.results_dir) / job_id / "result.json"


def overlay_path(settings: Settings, job_id: str) -> Path:
    return Path(settings.results_dir) / job_id / "overlay.mp4"


def source_path(settings: Settings, job_id: str) -> Path:
    """Path where the original uploaded video is retained for the interactive pose player."""
    return Path(settings.results_dir) / job_id / "source.mp4"


class AnalysisPipelineOrchestrator:
    def __init__(self, job_manager: InMemoryJobManager, gemini_service: GeminiFeedbackService, settings: Settings,
                 history_service: Any = None):
        self._jobs = job_manager
        self._gemini = gemini_service
        self._settings = settings
        self._history_service = history_service

    async def run(self, job_id: str, video_path: Path | None, context: dict[str, Any]) -> None:
        try:
            await asyncio.wait_for(self._execute_pipeline(job_id, video_path, context),
                                   timeout=self._settings.pipeline_timeout_seconds)
        except asyncio.TimeoutError:
            logger.error("Pipeline timeout for job %s", job_id)
            await self._jobs.update_job(job_id, "FAILED", 0.0, "FAILED",
                                        error_message="Processing timed out. Try a shorter clip.")
        except Exception as exc:  # noqa: BLE001
            logger.error("Pipeline failed for job %s: %r", job_id, exc, exc_info=True)
            await self._jobs.update_job(job_id, "FAILED", 0.0, "FAILED", error_message=str(exc))

    # ------------------------------------------------------------------
    async def _execute_pipeline(self, job_id: str, video_path: Path | None, context: dict[str, Any]) -> None:
        if self._settings.inference_mode == "MOCK":
            await self._run_mock(job_id, video_path, context)
        else:
            await self._run_production(job_id, video_path, context)

    async def _finish(self, job_id: str, final: dict[str, Any], abstained: bool,
                      video_path: Path | None = None) -> None:
        # Optionally retain original video for the interactive pose player.
        if video_path is not None and self._settings.retain_uploaded_video:
            dest = source_path(self._settings, job_id)
            try:
                import shutil
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(video_path, dest)
                logger.info("Retained source video for job %s -> %s", job_id, dest)
                final = {**final, "video_url": f"/api/v1/analysis/{job_id}/video"}
            except OSError as exc:
                logger.warning("Could not retain source video for %s: %s", job_id, exc)
        self._persist(job_id, final)

        # Decoupled historical persistence
        if self._history_service is not None and getattr(self._settings, "history_enabled", True):
            try:
                await asyncio.to_thread(self._history_service.save_session, job_id, final, self._settings.results_dir)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Decoupled history persistence error for %s: %r", job_id, exc)

        status = "ABSTAINED" if abstained else "COMPLETED"
        await self._jobs.update_job(job_id, status, 100.0, status, result=final)

    def _persist(self, job_id: str, final: dict[str, Any]) -> None:
        try:
            p = result_path(self._settings, job_id)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(final, default=str))
        except OSError as exc:
            logger.warning("Could not persist result for %s: %s", job_id, exc)

    # ---------------------------- MOCK --------------------------------
    async def _run_mock(self, job_id: str, video_path: Path | None, context: dict[str, Any]) -> None:
        handedness = context.get("batsman_handedness", "RIGHT")
        camera_view = context.get("camera_view", "SIDE_ON_OFF_SIDE")
        fps = float(context.get("fps", 60.0))
        u = self._jobs.update_job

        await u(job_id, "VALIDATING_VIDEO", 5.0, "VALIDATING_VIDEO")
        await asyncio.sleep(0.05)
        await u(job_id, "EXTRACTING_FRAMES", 15.0, "EXTRACTING_FRAMES")
        await asyncio.sleep(0.05)
        await u(job_id, "RECOGNIZING_SHOT", 30.0, "RECOGNIZING_SHOT")
        shot_result = get_mock_shot_result(force_recognized=context.get("force_recognized", True),
                                           shot_id=context.get("expected_shot_id", "cover_drive"))
        await asyncio.sleep(0.05)
        await u(job_id, "ESTIMATING_POSE", 50.0, "ESTIMATING_POSE")
        pose_result = get_mock_pose_result(num_frames=90, fps=fps)
        await asyncio.sleep(0.05)
        await u(job_id, "SEGMENTING_PHASES", 65.0, "SEGMENTING_PHASES")
        phase_result = get_mock_phase_segmentation(pose_result, fps=fps)
        await asyncio.sleep(0.05)
        await u(job_id, "CALCULATING_BIOMECHANICS", 75.0, "CALCULATING_BIOMECHANICS")
        bio_result = get_mock_biomechanics(pose_result, phase_result, handedness=handedness, camera_view=camera_view)
        await asyncio.sleep(0.05)
        await u(job_id, "ASSESSING_TECHNIQUE", 88.0, "ASSESSING_TECHNIQUE")
        assessment = get_mock_assessment(shot_result, bio_result, handedness=handedness)
        await asyncio.sleep(0.05)
        await u(job_id, "GENERATING_FEEDBACK", 95.0, "GENERATING_FEEDBACK")
        feedback = await self._gemini.generate_feedback(assessment, {**context, "shot_result": shot_result})
        vuln = _run_vulnerability(assessment, shot_result)
        sequencing = _run_sequencing(pose_result, phase_result, context)
        counterfactuals = _run_counterfactuals(assessment)
        try:
            vuln = await self._gemini.enrich_vulnerability_with_scouting(
                assessment, vuln, {**context, "shot_result": shot_result}
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Scouting enrichment failed (non-fatal): %r", exc)
        final = {
            "shot_result": shot_result, "pose_result": pose_result, "phase_segmentation": phase_result,
            "biomechanics": bio_result, "assessment": assessment, "feedback": feedback,
            "vulnerability_report": vuln, "kinematic_sequencing": sequencing, "counterfactuals": counterfactuals,
            "inference_mode": "MOCK", "player": self._player(context), "timings_ms": {},
        }
        await self._finish(job_id, final, shot_result.get("status") == "ABSTAIN", video_path)

    # ------------------------- PRODUCTION -----------------------------
    @staticmethod
    def _player(context: dict[str, Any]) -> dict[str, Any]:
        return {k: context.get(k) for k in ("player_id", "player_height_cm", "player_weight_kg", "batsman_handedness", "camera_view")}

    async def _run_production(self, job_id: str, video_path: Path | None, context: dict[str, Any]) -> None:
        from backend.app.services.ai_registry import get_ai_services

        if video_path is None:
            raise ValueError("No video available for production inference.")
        u = self._jobs.update_job
        timings: dict[str, float] = {}
        ctx = {**context, "inference_mode": self._settings.inference_mode}

        async def timed(name: str, fn, *args):
            t0 = time.perf_counter()
            out = await asyncio.to_thread(fn, *args)
            timings[name] = round((time.perf_counter() - t0) * 1000, 1)
            return out

        await u(job_id, "VALIDATING_VIDEO", 5.0, "VALIDATING_VIDEO")
        ai = await asyncio.to_thread(get_ai_services, self._settings)

        await u(job_id, "RECOGNIZING_SHOT", 20.0, "RECOGNIZING_SHOT")
        shot = await timed("shot_recognition", ai.shot.recognize, video_path, ctx)

        await u(job_id, "ESTIMATING_POSE", 40.0, "ESTIMATING_POSE")
        pose = await timed("pose_estimation", ai.pose.estimate, video_path, ctx)
        quality = pose.get("quality", {})

        await u(job_id, "SEGMENTING_PHASES", 60.0, "SEGMENTING_PHASES")
        phases = await timed("phase_segmentation", ai.phases.segment, pose, ctx)

        await u(job_id, "CALCULATING_BIOMECHANICS", 70.0, "CALCULATING_BIOMECHANICS")
        bio = await timed("biomechanics", ai.biomech.calculate, pose, phases, ctx)

        await u(job_id, "ASSESSING_TECHNIQUE", 80.0, "ASSESSING_TECHNIQUE")
        # Poor video quality or failed segmentation => do not assert technique findings.
        if not quality.get("usable", True) or not phases.get("segmentation_valid", False):
            why = (phases.get("invalidity_reason") if quality.get("usable", True)
                   else "Video quality check failed: " + ", ".join(quality.get("flags", [])))
            bio = {**bio, "metrics": [{**m, "valid": False, "value": None,
                                       "invalidity_reason": why or "Video quality / segmentation check failed."}
                                      for m in bio.get("metrics", [])]}
        assessment = await timed("assessment", ai.assessment.assess, shot, bio, ctx)

        await u(job_id, "EXTRACTING_FRAMES", 88.0, "RENDERING_OVERLAY")
        overlay_url = None
        try:
            from ai.pose_estimation.visualisation import render_overlay

            out = overlay_path(self._settings, job_id)
            await timed("overlay_render", render_overlay, video_path, pose, phases, bio, out)
            overlay_url = f"/api/v1/analysis/{job_id}/overlay"
        except Exception as exc:  # noqa: BLE001
            logger.warning("Overlay render failed: %r", exc)

        await u(job_id, "GENERATING_FEEDBACK", 95.0, "GENERATING_FEEDBACK")
        t0 = time.perf_counter()
        feedback = await self._gemini.generate_feedback(assessment, {**ctx, "shot_result": shot})
        timings["feedback"] = round((time.perf_counter() - t0) * 1000, 1)
        timings["total"] = round(sum(timings.values()), 1)

        warnings = list(quality.get("flags", []))
        warnings += [w["code"] for w in phases.get("warnings", []) if isinstance(w, dict) and "code" in w]
        if shot.get("status") == "ABSTAIN":
            warnings.append(f"SHOT_ABSTAINED:{shot.get('abstain_reason')}")
        vuln = _run_vulnerability(assessment, shot)
        sequencing = _run_sequencing(pose, phases, ctx)
        counterfactuals = _run_counterfactuals(assessment)
        try:
            vuln = await self._gemini.enrich_vulnerability_with_scouting(
                assessment, vuln, {**ctx, "shot_result": shot}
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Scouting enrichment failed (non-fatal): %r", exc)
        final = {
            "shot_result": shot, "pose_result": _slim_pose(pose), "phase_segmentation": phases,
            "biomechanics": bio, "assessment": assessment, "feedback": feedback,
            "vulnerability_report": vuln, "kinematic_sequencing": sequencing, "counterfactuals": counterfactuals,
            "inference_mode": self._settings.inference_mode, "overlay_url": overlay_url,
            "quality": quality, "warnings": warnings, "timings_ms": timings, "player": self._player(context),
            "model_versions": {"shot": ai.shot_model_version, "pose": ai.pose_weights,
                               "rules": assessment.get("rules_version")},
        }
        await self._finish(job_id, final, shot.get("status") == "ABSTAIN", video_path)


def _slim_pose(pose: dict[str, Any], ndigits: int = 4) -> dict[str, Any]:
    """Round floats to keep payloads small."""
    frames = []
    for f in pose.get("frames", []):
        frames.append({**f, "keypoints": [
            {**k, "x_norm": round(k["x_norm"], ndigits), "y_norm": round(k["y_norm"], ndigits),
             "confidence": round(k["confidence"], 3)} for k in f["keypoints"]]})
    return {**pose, "frames": frames}


def _run_sequencing(pose_result: dict[str, Any], phase_result: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    try:
        from ai.biomechanics.kinematic_sequencing import compute_kinematic_sequencing
        return compute_kinematic_sequencing(pose_result, phase_result, context)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Kinematic sequencing failed (non-fatal): %r", exc)
        return {"valid": False, "pattern": "ERROR", "sequencing_score": None, "events": [], "lags_ms": {}}


def _run_counterfactuals(assessment: dict[str, Any]) -> dict[str, Any]:
    try:
        from ai.assessment.counterfactual import compute_counterfactuals
        return compute_counterfactuals(assessment)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Counterfactual computation failed (non-fatal): %r", exc)
        return {"current_index": None, "projected_index": None, "total_projected_gain": 0.0, "adjustments": []}


def _run_vulnerability(assessment: dict[str, Any], shot_result: dict[str, Any]) -> dict[str, Any]:
    """Safe wrapper — vulnerability analysis must never break the main pipeline."""
    try:
        from ai.assessment.vulnerability_analyst import analyse_vulnerabilities
        return analyse_vulnerabilities(assessment, shot_result)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Vulnerability analysis failed (non-fatal): %r", exc)
        return {
            "overall_exposure": "UNKNOWN",
            "coaching_headline": "Vulnerability analysis unavailable.",
            "threat_zones": [],
            "dismissed_by_profile": "—",
            "zones_fired": 0,
            "analysis_note": f"Error during analysis: {exc}",
        }
