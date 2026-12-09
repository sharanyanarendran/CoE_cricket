"""
BatchManager: SaaS Coach Net-Session Bulk Processing Manager.

Tracks multi-clip batch sessions submitted by academy coaches, persists batch
manifests to disk (`data/batches/<batch_id>.json`), and aggregates live per-clip
job states into squad-level biomechanical KPIs and rankings.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.app.core.config import Settings
from backend.app.services.job_manager import InMemoryJobManager
from backend.app.services.pipeline_orchestrator import result_path


class BatchManager:
    def __init__(self, batches_dir: str | Path = "data/batches"):
        self._dir = Path(batches_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._batches: dict[str, dict[str, Any]] = {}
        self._load_existing()

    def _load_existing(self) -> None:
        for p in sorted(self._dir.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                if "batch_id" in data:
                    self._batches[data["batch_id"]] = data
            except Exception:
                continue

    def _persist(self, batch: dict[str, Any]) -> None:
        self._dir.mkdir(parents=True, exist_ok=True)
        out = self._dir / f"{batch['batch_id']}.json"
        out.write_text(json.dumps(batch, indent=2), encoding="utf-8")

    def create_batch(
        self,
        session_name: str,
        coach_name: str | None,
        clips: list[dict[str, Any]],
    ) -> dict[str, Any]:
        batch_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()
        batch = {
            "batch_id": batch_id,
            "session_name": session_name.strip() or f"Net Session {now[:10]}",
            "coach_name": (coach_name or "").strip() or None,
            "created_at": now,
            "clips": clips,
        }
        self._batches[batch_id] = batch
        self._persist(batch)
        return batch

    async def get_batch_view(
        self,
        batch_id: str,
        job_manager: InMemoryJobManager,
        settings: Settings,
    ) -> dict[str, Any] | None:
        batch = self._batches.get(batch_id)
        if batch is None:
            p = self._dir / f"{batch_id}.json"
            if p.exists():
                batch = json.loads(p.read_text(encoding="utf-8"))
                self._batches[batch_id] = batch
            else:
                return None

        clip_rows: list[dict[str, Any]] = []
        completed = failed = abstained = in_progress = 0
        progress_sum = 0.0
        scores: list[tuple[float, dict[str, Any]]] = []
        shot_dist: dict[str, int] = {}
        total_pass = total_warn = total_fail = 0

        for c in batch.get("clips", []):
            jid = c["job_id"]
            job = await job_manager.get_job(jid)
            res = None
            status = "QUEUED"
            pct = 0.0
            stage = "QUEUED"
            err = None

            if job is not None:
                status = job.status
                pct = float(job.progress_pct or 0.0)
                stage = job.current_stage
                res = job.result
                err = job.error_message
            else:
                rp = result_path(settings, jid)
                if rp.exists():
                    res = json.loads(rp.read_text(encoding="utf-8"))
                    status = "ABSTAINED" if res.get("shot_result", {}).get("status") == "ABSTAIN" else "COMPLETED"
                    pct = 100.0
                    stage = status
                else:
                    status = "FAILED"
                    pct = 100.0
                    stage = "EXPIRED"
                    err = "Job expired before completion."

            if status == "COMPLETED":
                completed += 1
            elif status == "ABSTAINED":
                abstained += 1
            elif status == "FAILED":
                failed += 1
            else:
                in_progress += 1
            progress_sum += pct

            shot = (res or {}).get("shot_result") or {}
            assess = (res or {}).get("assessment") or {}
            counts = assess.get("summary_counts") or {}
            bi = assess.get("biomechanical_index") or {}
            seq = (res or {}).get("kinematic_sequencing") or {}
            timings = (res or {}).get("timings_ms") or {}
            pri = assess.get("primary_issue") or {}

            shot_display = shot.get("display_name") or (shot.get("shot_id") or "").replace("_", " ").title() or (
                "Abstained" if status == "ABSTAINED" else "—"
            )
            if shot.get("shot_id"):
                shot_dist[shot_display] = shot_dist.get(shot_display, 0) + 1

            p_cnt = int(counts.get("PASS", 0))
            w_cnt = int(counts.get("WARN", 0))
            f_cnt = int(counts.get("FAIL", 0))
            total_pass += p_cnt
            total_warn += w_cnt
            total_fail += f_cnt

            row = {
                "job_id": jid,
                "filename": c.get("filename", "clip.mp4"),
                "player_id": c.get("player_id") or "Unassigned",
                "batsman_handedness": c.get("batsman_handedness", "UNKNOWN"),
                "camera_view": c.get("camera_view", "UNSPECIFIED"),
                "player_height_cm": c.get("player_height_cm"),
                "notes": c.get("notes"),
                "status": status,
                "progress_pct": round(pct, 1),
                "current_stage": stage,
                "error_message": err,
                "shot_id": shot.get("shot_id"),
                "shot_display": shot_display,
                "shot_confidence": shot.get("confidence"),
                "biomechanical_index": bi.get("score"),
                "grade": bi.get("grade"),
                "pass_count": p_cnt,
                "warn_count": w_cnt,
                "fail_count": f_cnt,
                "primary_issue": pri.get("display_name") if pri else None,
                "primary_issue_status": pri.get("status") if pri else None,
                "sequencing_pattern": seq.get("pattern"),
                "sequencing_score": seq.get("sequencing_score"),
                "latency_ms": timings.get("total"),
            }
            clip_rows.append(row)
            if bi.get("score") is not None:
                scores.append((float(bi["score"]), row))

        total = len(clip_rows)
        overall_pct = round(progress_sum / max(total, 1), 1)
        if in_progress > 0:
            batch_status = "PROCESSING" if overall_pct > 0 else "QUEUED"
        elif failed > 0 and (completed + abstained) > 0:
            batch_status = "PARTIAL_FAILURE"
        elif failed == total and total > 0:
            batch_status = "FAILED"
        else:
            batch_status = "COMPLETED"

        avg_index = round(sum(s for s, _ in scores) / len(scores), 1) if scores else None
        scores_sorted = sorted(scores, key=lambda x: x[0], reverse=True)
        top_performer = (
            {
                "player_id": scores_sorted[0][1]["player_id"],
                "shot_display": scores_sorted[0][1]["shot_display"],
                "biomechanical_index": scores_sorted[0][0],
                "job_id": scores_sorted[0][1]["job_id"],
            }
            if scores_sorted
            else None
        )
        needs_attention = (
            {
                "player_id": scores_sorted[-1][1]["player_id"],
                "shot_display": scores_sorted[-1][1]["shot_display"],
                "biomechanical_index": scores_sorted[-1][0],
                "primary_issue": scores_sorted[-1][1]["primary_issue"],
                "job_id": scores_sorted[-1][1]["job_id"],
            }
            if scores_sorted and scores_sorted[-1][0] < 85.0
            else None
        )

        return {
            "batch_id": batch["batch_id"],
            "session_name": batch["session_name"],
            "coach_name": batch.get("coach_name"),
            "created_at": batch["created_at"],
            "status": batch_status,
            "progress_pct": overall_pct,
            "total_clips": total,
            "completed_clips": completed,
            "abstained_clips": abstained,
            "failed_clips": failed,
            "in_progress_clips": in_progress,
            "squad_summary": {
                "avg_biomechanical_index": avg_index,
                "total_pass": total_pass,
                "total_warn": total_warn,
                "total_fail": total_fail,
                "shot_distribution": shot_dist,
                "top_performer": top_performer,
                "needs_attention": needs_attention,
            },
            "clips": clip_rows,
        }

    async def list_batches(
        self,
        job_manager: InMemoryJobManager,
        settings: Settings,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        ordered = sorted(self._batches.values(), key=lambda b: b.get("created_at", ""), reverse=True)[:limit]
        out = []
        for b in ordered:
            view = await self.get_batch_view(b["batch_id"], job_manager, settings)
            if view:
                out.append({
                    "batch_id": view["batch_id"],
                    "session_name": view["session_name"],
                    "coach_name": view["coach_name"],
                    "created_at": view["created_at"],
                    "status": view["status"],
                    "progress_pct": view["progress_pct"],
                    "total_clips": view["total_clips"],
                    "completed_clips": view["completed_clips"],
                    "avg_biomechanical_index": view["squad_summary"]["avg_biomechanical_index"],
                })
        return out
