"""Historical Performance Tracking Service.

Provides SQLite persistence, metric trend aggregation, idempotent ingestion,
rigorous session comparison, and historical reconciliation for CricLens.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

MANDATORY_COACHING_DISCLAIMER = (
    "Measurements are 2D image-plane estimates from one camera. Reference ranges "
    "are unvalidated placeholders and carry no formal coaching endorsement. "
    "Delta values represent geometric differences, not validated technique improvement."
)


class HistoryService:
    def __init__(self, db_path: str | Path = "data/criclens_history.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    def _get_conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def init_db(self) -> None:
        """Create database tables and indices with WAL mode enabled."""
        with self._get_conn() as conn:
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id         TEXT PRIMARY KEY,
                    player_id          TEXT,
                    analysed_at        TEXT NOT NULL,
                    shot_id            TEXT,
                    shot_display       TEXT,
                    shot_confidence    REAL,
                    shot_status        TEXT,
                    overall_status     TEXT,
                    inference_mode     TEXT,
                    result_path        TEXT NOT NULL,
                    video_path         TEXT,
                    overlay_path       TEXT,
                    retained           INTEGER DEFAULT 1,
                    pass_count         INTEGER DEFAULT 0,
                    warn_count         INTEGER DEFAULT 0,
                    fail_count         INTEGER DEFAULT 0,
                    na_count           INTEGER DEFAULT 0,
                    total_checks       INTEGER DEFAULT 0,
                    player_height_cm   REAL,
                    player_weight_kg   REAL,
                    batsman_handedness TEXT,
                    camera_view        TEXT,
                    timings_total_ms   REAL
                );
            """)

            conn.execute("""
                CREATE TABLE IF NOT EXISTS measurements (
                    id             INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id     TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
                    rule_id        TEXT NOT NULL,
                    display_name   TEXT,
                    phase          TEXT,
                    status         TEXT,
                    measured_value REAL,
                    unit           TEXT,
                    confidence     REAL,
                    expected_min   REAL,
                    expected_max   REAL,
                    deviation      REAL
                );
            """)

            conn.execute("""
                CREATE TABLE IF NOT EXISTS history_sync_failures (
                    job_id         TEXT PRIMARY KEY,
                    failed_at      TEXT NOT NULL,
                    error_message  TEXT NOT NULL,
                    retry_count    INTEGER DEFAULT 0
                );
            """)

            conn.execute("""
                CREATE TABLE IF NOT EXISTS players (
                    player_id      TEXT PRIMARY KEY,
                    handedness     TEXT DEFAULT 'RIGHT',
                    height_cm      REAL,
                    weight_kg      REAL,
                    role           TEXT DEFAULT 'Batter',
                    notes          TEXT,
                    created_at     TEXT NOT NULL,
                    updated_at     TEXT NOT NULL
                );
            """)

            # Safe migration: add biomechanical_index & coach_notes columns to sessions if missing
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(sessions);").fetchall()}
            if "biomechanical_index" not in cols:
                conn.execute("ALTER TABLE sessions ADD COLUMN biomechanical_index REAL;")
            if "coach_notes" not in cols:
                conn.execute("ALTER TABLE sessions ADD COLUMN coach_notes TEXT DEFAULT '';")

            conn.execute("CREATE INDEX IF NOT EXISTS idx_sessions_player ON sessions(player_id, analysed_at DESC);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_sessions_time ON sessions(analysed_at DESC);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_measurements_session ON measurements(session_id);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_measurements_rule ON measurements(rule_id, session_id);")
            conn.commit()

    # -------------------------------------------------------------------------
    # Idempotent Ingestion & Safe Persistence
    # -------------------------------------------------------------------------

    def save_session(self, job_id: str, result: dict[str, Any], results_dir: str | Path = "data/results") -> bool:
        """Idempotently persist an analysis result into SQLite history.

        Never throws to caller: database write failures are recorded in the audit log
        and false is returned so the analysis response is not blocked.
        """
        try:
            player = result.get("player") or {}
            raw_player_id = player.get("player_id")
            # When player_id is missing, classify the session as unassigned
            player_id = raw_player_id.strip() if (raw_player_id and isinstance(raw_player_id, str)) else None

            shot_result = result.get("shot_result") or {}
            shot_id = shot_result.get("shot_id")
            shot_display = shot_result.get("display_name") or shot_id or "Abstained"
            shot_conf = shot_result.get("confidence")
            shot_status = shot_result.get("status") or ("ABSTAIN" if shot_id is None else "RECOGNIZED")
            overall_status = "ABSTAINED" if shot_status == "ABSTAIN" else "COMPLETED"
            inference_mode = result.get("inference_mode") or "MOCK"

            res_dir = Path(results_dir) / job_id
            result_path_str = str(res_dir / "result.json")
            video_file = res_dir / "source.mp4"
            overlay_file = res_dir / "overlay.mp4"
            video_path_str = str(video_file) if video_file.exists() else None
            overlay_path_str = str(overlay_file) if overlay_file.exists() else None
            retained = 1 if (video_path_str and Path(video_path_str).exists()) else 0

            # Biomechanics & context
            biomech = result.get("biomechanics") or {}
            batsman_handedness = biomech.get("batsman_handedness") or "UNKNOWN"
            camera_view = biomech.get("camera_view") or "UNSPECIFIED"

            # Check counts
            assessment = result.get("assessment") or {}
            evals = assessment.get("rule_evaluations") or []
            counts = assessment.get("summary_counts")
            if not counts or not isinstance(counts, dict):
                p = sum(1 for e in evals if e.get("status") == "PASS")
                w = sum(1 for e in evals if e.get("status") == "WARN")
                f = sum(1 for e in evals if e.get("status") == "FAIL")
                na = sum(1 for e in evals if e.get("status") in ("INSUFFICIENT_DATA", "NOT_ASSESSED"))
                counts = {"PASS": p, "WARN": w, "FAIL": f, "INSUFFICIENT_DATA": na, "total": len(evals)}

            # Timestamp
            analysed_at = result.get("created_at")
            if not analysed_at:
                analysed_at = datetime.now(timezone.utc).isoformat()

            timings_total = (result.get("timings_ms") or {}).get("total")
            bio_index = (assessment.get("biomechanical_index") or {}).get("score")
            p_height = player.get("player_height_cm") if player.get("player_height_cm") is not None else player.get("height_cm")
            p_weight = player.get("player_weight_kg") if player.get("player_weight_kg") is not None else player.get("weight_kg")

            with self._get_conn() as conn:
                # 0. Auto-upsert player into players roster table when player_id is set
                if player_id:
                    now_iso = datetime.now(timezone.utc).isoformat()
                    conn.execute(
                        """
                        INSERT INTO players (player_id, handedness, height_cm, weight_kg, created_at, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?)
                        ON CONFLICT(player_id) DO UPDATE SET
                            handedness = COALESCE(NULLIF(excluded.handedness, 'UNKNOWN'), players.handedness),
                            height_cm = COALESCE(excluded.height_cm, players.height_cm),
                            weight_kg = COALESCE(excluded.weight_kg, players.weight_kg),
                            updated_at = excluded.updated_at;
                        """,
                        (player_id, batsman_handedness, p_height, p_weight, now_iso, now_iso),
                    )

                # 1. Insert session (idempotent: OR IGNORE)
                conn.execute(
                    """
                    INSERT OR IGNORE INTO sessions (
                        session_id, player_id, analysed_at, shot_id, shot_display,
                        shot_confidence, shot_status, overall_status, inference_mode,
                        result_path, video_path, overlay_path, retained,
                        pass_count, warn_count, fail_count, na_count, total_checks,
                        player_height_cm, player_weight_kg, batsman_handedness,
                        camera_view, timings_total_ms, biomechanical_index
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        job_id,
                        player_id,
                        analysed_at,
                        shot_id,
                        shot_display,
                        shot_conf,
                        shot_status,
                        overall_status,
                        inference_mode,
                        result_path_str,
                        video_path_str,
                        overlay_path_str,
                        retained,
                        counts.get("PASS", 0),
                        counts.get("WARN", 0),
                        counts.get("FAIL", 0),
                        counts.get("INSUFFICIENT_DATA", 0),
                        counts.get("total", len(evals)),
                        p_height,
                        p_weight,
                        batsman_handedness,
                        camera_view,
                        timings_total,
                        bio_index,
                    ),
                )

                # 2. Insert measurements for this session
                # If session already existed, we don't duplicate measurements
                meas_count = conn.execute(
                    "SELECT COUNT(*) as c FROM measurements WHERE session_id = ?;", (job_id,)
                ).fetchone()["c"]

                if meas_count == 0:
                    for r in evals:
                        st = r.get("status")
                        raw_val = r.get("measured_value")
                        # Insufficient data or missing values are never fabricated
                        val = None
                        if st in ("PASS", "WARN", "FAIL") and raw_val is not None:
                            try:
                                val = float(raw_val)
                            except (ValueError, TypeError):
                                val = None
                        rng = r.get("expected_range")
                        exp_min = None
                        exp_max = None
                        if isinstance(rng, dict):
                            try:
                                exp_min = float(rng["min"]) if rng.get("min") is not None else None
                            except (ValueError, TypeError):
                                exp_min = None
                            try:
                                exp_max = float(rng["max"]) if rng.get("max") is not None else None
                            except (ValueError, TypeError):
                                exp_max = None
                        elif isinstance(rng, (list, tuple)):
                            try:
                                exp_min = float(rng[0]) if len(rng) > 0 and rng[0] is not None else None
                            except (ValueError, TypeError):
                                exp_min = None
                            try:
                                exp_max = float(rng[1]) if len(rng) > 1 and rng[1] is not None else None
                            except (ValueError, TypeError):
                                exp_max = None

                        conn.execute(
                            """
                            INSERT INTO measurements (
                                session_id, rule_id, display_name, phase, status,
                                measured_value, unit, confidence, expected_min,
                                expected_max, deviation
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                            """,
                            (
                                job_id,
                                r.get("rule_id", "unknown_rule"),
                                r.get("display_name"),
                                r.get("phase"),
                                st,
                                val,
                                r.get("unit"),
                                r.get("confidence"),
                                exp_min,
                                exp_max,
                                r.get("deviation"),
                            ),
                        )

                # Clear any previous sync failures for this job
                conn.execute("DELETE FROM history_sync_failures WHERE job_id = ?;", (job_id,))
                conn.commit()
                logger.info("Successfully persisted history for session %s (player=%s)", job_id, player_id)
                return True

        except Exception as exc:  # noqa: BLE001
            logger.error("Failed to persist session history for %s: %r", job_id, exc)
            self._record_failure(job_id, str(exc))
            return False

    def _record_failure(self, job_id: str, error_message: str) -> None:
        try:
            with self._get_conn() as conn:
                conn.execute(
                    """
                    INSERT INTO history_sync_failures (job_id, failed_at, error_message, retry_count)
                    VALUES (?, ?, ?, 1)
                    ON CONFLICT(job_id) DO UPDATE SET
                        failed_at = excluded.failed_at,
                        error_message = excluded.error_message,
                        retry_count = retry_count + 1;
                    """,
                    (job_id, datetime.now(timezone.utc).isoformat(), error_message),
                )
                conn.commit()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not record history sync failure for %s: %r", job_id, exc)

    # -------------------------------------------------------------------------
    # Queries & Aggregations
    # -------------------------------------------------------------------------

    def get_sessions(
        self,
        player_id: str | None = None,
        shot_id: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Fetch paginated list of sessions matching optional player and shot filters."""
        limit = max(1, min(limit, 200))
        offset = max(0, offset)

        conditions = []
        params = []

        if player_id is not None:
            if player_id.lower() == "unassigned":
                conditions.append("(player_id IS NULL OR player_id = '' OR player_id = 'unassigned')")
            else:
                conditions.append("player_id = ?")
                params.append(player_id)

        if shot_id:
            conditions.append("shot_id = ?")
            params.append(shot_id)

        where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""

        with self._get_conn() as conn:
            count_row = conn.execute(
                f"SELECT COUNT(*) as c FROM sessions {where_clause};", tuple(params)
            ).fetchone()
            total = count_row["c"] if count_row else 0

            rows = conn.execute(
                f"""
                SELECT session_id, player_id, analysed_at, shot_id, shot_display,
                       shot_confidence, shot_status, overall_status, inference_mode,
                       retained, pass_count, warn_count, fail_count, na_count,
                       total_checks, batsman_handedness, camera_view, timings_total_ms
                FROM sessions
                {where_clause}
                ORDER BY analysed_at DESC
                LIMIT ? OFFSET ?;
                """,
                (*params, limit, offset),
            ).fetchall()

            items = [dict(r) for r in rows]
            return {
                "items": items,
                "total": total,
                "limit": limit,
                "offset": offset,
            }

    def get_session_detail(self, session_id: str) -> dict[str, Any] | None:
        """Fetch comprehensive session details including all recorded measurements."""
        with self._get_conn() as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?;", (session_id,)
            ).fetchone()
            if not row:
                return None
            session_data = dict(row)

            m_rows = conn.execute(
                """
                SELECT rule_id, display_name, phase, status, measured_value,
                       unit, confidence, expected_min, expected_max, deviation
                FROM measurements
                WHERE session_id = ?
                ORDER BY phase, display_name;
                """,
                (session_id,),
            ).fetchall()
            session_data["measurements"] = [dict(m) for m in m_rows]

            # Attach full result.json if accessible on disk for deep drilldown
            result_file = Path(session_data["result_path"])
            if result_file.exists():
                try:
                    with open(result_file, encoding="utf-8") as fh:
                        session_data["full_result"] = json.load(fh)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Could not read result.json for %s: %s", session_id, exc)

            return session_data

    def update_session_player(self, session_id: str, player_id: str | None) -> dict[str, Any]:
        """Assign, correct, or unassign a player for an existing historical session.

        - Normalizes empty, whitespace-only, or 'unassigned' (case-insensitive) to None.
        - Persists update into the sessions table.
        - Synchronizes player_id into result.json on disk if present.
        """
        norm_player_id = player_id.strip() if (player_id and isinstance(player_id, str)) else None
        if norm_player_id and norm_player_id.lower() == "unassigned":
            norm_player_id = None

        with self._get_conn() as conn:
            row = conn.execute("SELECT session_id, result_path FROM sessions WHERE session_id = ?;", (session_id,)).fetchone()
            if not row:
                raise ValueError(f"Session {session_id} not found.")

            conn.execute(
                "UPDATE sessions SET player_id = ? WHERE session_id = ?;",
                (norm_player_id, session_id),
            )
            conn.commit()

        # Synchronize result.json on disk if it exists
        try:
            res_path = Path(row["result_path"])
            if res_path.exists():
                with open(res_path, encoding="utf-8") as fh:
                    data = json.load(fh)
                if "player" not in data or not isinstance(data["player"], dict):
                    data["player"] = {}
                data["player"]["player_id"] = norm_player_id
                with open(res_path, "w", encoding="utf-8") as fh:
                    json.dump(data, fh, indent=2)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not sync updated player_id to %s: %s", row["result_path"], exc)

        logger.info("Updated session %s player assignment to '%s'", session_id, norm_player_id or "unassigned")
        return {
            "session_id": session_id,
            "player_id": norm_player_id,
            "display_player": norm_player_id or "unassigned",
        }

    def get_players(self) -> list[str]:
        """Fetch sorted list of distinct active player IDs (excluding unassigned / nulls)."""
        with self._get_conn() as conn:
            rows = conn.execute(
                """
                SELECT DISTINCT player_id
                FROM sessions
                WHERE player_id IS NOT NULL AND TRIM(player_id) != '' AND LOWER(player_id) != 'unassigned'
                ORDER BY player_id COLLATE NOCASE ASC;
                """
            ).fetchall()
            return [r["player_id"] for r in rows if r["player_id"]]

    def get_stats(self, player_id: str | None = None) -> dict[str, Any]:
        """Aggregate stats across sessions: shot distributions, total checks, and pass rates."""
        conditions = []
        params = []
        if player_id is not None:
            if player_id.lower() == "unassigned":
                conditions.append("(player_id IS NULL OR player_id = '' OR player_id = 'unassigned')")
            else:
                conditions.append("player_id = ?")
                params.append(player_id)
        where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""

        with self._get_conn() as conn:
            tot_row = conn.execute(
                f"""
                SELECT COUNT(*) as total_sessions,
                       SUM(CASE WHEN shot_status = 'RECOGNIZED' THEN 1 ELSE 0 END) as recognized,
                       SUM(CASE WHEN shot_status = 'ABSTAIN' THEN 1 ELSE 0 END) as abstained,
                       SUM(pass_count) as total_pass,
                       SUM(warn_count) as total_warn,
                       SUM(fail_count) as total_fail,
                       SUM(na_count) as total_na,
                       SUM(total_checks) as total_checks,
                       COUNT(DISTINCT CASE WHEN player_id IS NOT NULL AND TRIM(player_id) != '' AND LOWER(player_id) != 'unassigned' THEN player_id ELSE NULL END) as unique_players
                FROM sessions
                {where_clause};
                """,
                tuple(params),
            ).fetchone()

            # Shot distribution
            shot_rows = conn.execute(
                f"""
                SELECT shot_display, COUNT(*) as count
                FROM sessions
                {where_clause}
                GROUP BY shot_display
                ORDER BY count DESC;
                """,
                tuple(params),
            ).fetchall()

            tot_checks = tot_row["total_checks"] or 0
            tot_pass = tot_row["total_pass"] or 0
            pass_rate = round((tot_pass / tot_checks * 100), 1) if tot_checks > 0 else 0.0

            return {
                "total_sessions": tot_row["total_sessions"] or 0,
                "recognized_shots": tot_row["recognized"] or 0,
                "abstained_shots": tot_row["abstained"] or 0,
                "pass_rate_pct": pass_rate,
                "check_counts": {
                    "pass": tot_pass,
                    "warn": tot_row["total_warn"] or 0,
                    "fail": tot_row["total_fail"] or 0,
                    "insufficient_data": tot_row["total_na"] or 0,
                    "total": tot_checks,
                },
                "shot_distribution": {r["shot_display"]: r["count"] for r in shot_rows},
                "unique_players": tot_row["unique_players"] or 0,
                "disclaimer": MANDATORY_COACHING_DISCLAIMER,
            }

    def get_trends(
        self,
        rule_id: str,
        player_id: str | None = None,
        limit: int = 30,
    ) -> dict[str, Any]:
        """Chronological measurement trend for a specific technique rule.

        Ensures player isolation: sessions from different players are never combined
        when calculating individual performance trends.
        """
        limit = max(1, min(limit, 100))
        conditions = ["m.rule_id = ?"]
        params: list[Any] = [rule_id]

        if player_id is not None:
            if player_id.lower() == "unassigned":
                conditions.append("(s.player_id IS NULL OR s.player_id = '' OR s.player_id = 'unassigned')")
            else:
                conditions.append("s.player_id = ?")
                params.append(player_id)

        where_clause = f"WHERE {' AND '.join(conditions)}"

        with self._get_conn() as conn:
            rows = conn.execute(
                f"""
                SELECT s.session_id, s.analysed_at, s.player_id, s.shot_id, s.shot_display,
                       m.rule_id, m.display_name, m.phase, m.status, m.measured_value,
                       m.unit, m.confidence, m.expected_min, m.expected_max
                FROM measurements m
                JOIN sessions s ON m.session_id = s.session_id
                {where_clause}
                ORDER BY s.analysed_at ASC
                LIMIT ?;
                """,
                (*params, limit),
            ).fetchall()

            data_points = []
            display_name = rule_id
            unit = None
            expected_min = None
            expected_max = None

            for r in rows:
                display_name = r["display_name"] or display_name
                unit = r["unit"] or unit
                if r["expected_min"] is not None:
                    expected_min = r["expected_min"]
                if r["expected_max"] is not None:
                    expected_max = r["expected_max"]

                data_points.append({
                    "session_id": r["session_id"],
                    "analysed_at": r["analysed_at"],
                    "player_id": r["player_id"] or "unassigned",
                    "shot_id": r["shot_id"],
                    "shot_display": r["shot_display"],
                    "phase": r["phase"],
                    "status": r["status"],
                    "measured_value": r["measured_value"],
                    "confidence": r["confidence"],
                })

            return {
                "rule_id": rule_id,
                "display_name": display_name,
                "unit": unit,
                "player_id": player_id or "all",
                "expected_range": [expected_min, expected_max] if (expected_min is not None and expected_max is not None) else None,
                "data_points": data_points,
                "count": len(data_points),
                "disclaimer": MANDATORY_COACHING_DISCLAIMER,
            }

    # -------------------------------------------------------------------------
    # Strict & Fair Session Comparison Engine
    # -------------------------------------------------------------------------

    def compare_sessions(self, id_a: str, id_b: str) -> dict[str, Any]:
        """Rigorous biomechanical comparison between two sessions.

        Enforces comparability checks: camera views, batsman handedness, matching units.
        Never frames numerical shifts as validated 'improvement'.
        """
        with self._get_conn() as conn:
            row_a = conn.execute("SELECT * FROM sessions WHERE session_id = ?;", (id_a,)).fetchone()
            row_b = conn.execute("SELECT * FROM sessions WHERE session_id = ?;", (id_b,)).fetchone()

            if not row_a or not row_b:
                missing = []
                if not row_a:
                    missing.append(id_a)
                if not row_b:
                    missing.append(id_b)
                raise ValueError(f"Session(s) not found: {', '.join(missing)}")

            session_a = dict(row_a)
            session_b = dict(row_b)

            meas_a = {
                r["rule_id"]: dict(r)
                for r in conn.execute(
                    "SELECT * FROM measurements WHERE session_id = ?;", (id_a,)
                ).fetchall()
            }
            meas_b = {
                r["rule_id"]: dict(r)
                for r in conn.execute(
                    "SELECT * FROM measurements WHERE session_id = ?;", (id_b,)
                ).fetchall()
            }

        view_a = session_a.get("camera_view") or "UNSPECIFIED"
        view_b = session_b.get("camera_view") or "UNSPECIFIED"
        view_compat = (view_a == view_b) or ("UNSPECIFIED" in (view_a, view_b))

        hand_a = session_a.get("batsman_handedness") or "UNKNOWN"
        hand_b = session_b.get("batsman_handedness") or "UNKNOWN"
        hand_compat = (hand_a == hand_b) or ("UNKNOWN" in (hand_a, hand_b))

        all_rules = sorted(set(meas_a.keys()) | set(meas_b.keys()))
        comparisons = []

        comparable_count = 0
        incomparable_count = 0
        unavailable_count = 0

        for rule_id in all_rules:
            mA = meas_a.get(rule_id)
            mB = meas_b.get(rule_id)
            display_name = (mB or mA).get("display_name") or rule_id
            phase = (mB or mA).get("phase") or "Execution"
            unit = (mB or mA).get("unit") or "deg"

            val_a = mA.get("measured_value") if mA else None
            val_b = mB.get("measured_value") if mB else None
            conf_a = mA.get("confidence") if mA else None
            conf_b = mB.get("confidence") if mB else None

            # Comparability logic
            if mA is None or mB is None or val_a is None or val_b is None:
                status = "UNAVAILABLE"
                delta = None
                reason = "Measurement missing or insufficient data in one or both sessions."
                unavailable_count += 1
            elif mA.get("unit") != mB.get("unit"):
                status = "INCOMPARABLE"
                delta = None
                reason = f"Unit mismatch ({mA.get('unit')} vs {mB.get('unit')})."
                incomparable_count += 1
            elif not view_compat:
                status = "INCOMPARABLE"
                delta = None
                reason = f"Different camera views ({view_a} vs {view_b}). Single-camera 2D angles cannot be compared across different angles."
                incomparable_count += 1
            elif not hand_compat:
                status = "INCOMPARABLE"
                delta = None
                reason = f"Different batsman handedness ({hand_a} vs {hand_b})."
                incomparable_count += 1
            else:
                status = "COMPARABLE"
                delta = round(val_b - val_a, 2)
                reason = None
                comparable_count += 1

            low_conf = False
            if (conf_a is not None and conf_a < 0.3) or (conf_b is not None and conf_b < 0.3):
                low_conf = True

            comparisons.append({
                "rule_id": rule_id,
                "display_name": display_name,
                "phase": phase,
                "unit": unit,
                "session_a": {
                    "value": val_a,
                    "status": mA.get("status") if mA else "NOT_ASSESSED",
                    "confidence": conf_a,
                },
                "session_b": {
                    "value": val_b,
                    "status": mB.get("status") if mB else "NOT_ASSESSED",
                    "confidence": conf_b,
                },
                "comparison_status": status,
                "delta": delta,
                "reason": reason,
                "low_confidence": low_conf,
            })

        player_a = session_a.get("player_id")
        player_b = session_b.get("player_id")
        same_player = bool(player_a and player_b and (player_a.strip().lower() == player_b.strip().lower()))
        player_note = None
        if not same_player:
            player_note = (
                "Comparing sessions from different or unassigned players. "
                "Do not assume these sessions belong to the same person."
            )

        return {
            "session_a": {
                "session_id": session_a["session_id"],
                "analysed_at": session_a["analysed_at"],
                "player_id": session_a["player_id"] or "unassigned",
                "shot_display": session_a["shot_display"],
                "camera_view": view_a,
                "batsman_handedness": hand_a,
            },
            "session_b": {
                "session_id": session_b["session_id"],
                "analysed_at": session_b["analysed_at"],
                "player_id": session_b["player_id"] or "unassigned",
                "shot_display": session_b["shot_display"],
                "camera_view": view_b,
                "batsman_handedness": hand_b,
            },
            "metrics": comparisons,
            "summary": {
                "total_metrics": len(comparisons),
                "comparable": comparable_count,
                "incomparable": incomparable_count,
                "unavailable": unavailable_count,
                "same_player": same_player,
                "player_note": player_note,
            },
            "disclaimer": MANDATORY_COACHING_DISCLAIMER,
        }

    # -------------------------------------------------------------------------
    # Deletion Safeguards & Reconciliation
    # -------------------------------------------------------------------------

    def delete_session(
        self,
        session_id: str,
        delete_files: bool = False,
        delete_video: bool = False,
    ) -> dict[str, Any]:
        """Explicitly deletes session history.

        Distinguishes removing the database record from deleting filesystem assets:
        - Default: Deletes SQLite record only (measurements cascade).
        - delete_video=True: Deletes source.mp4.
        - delete_files=True: Deletes entire result directory.
        """
        import shutil

        with self._get_conn() as conn:
            row = conn.execute("SELECT * FROM sessions WHERE session_id = ?;", (session_id,)).fetchone()
            if not row:
                raise ValueError(f"Session {session_id} not found.")

            res_path = Path(row["result_path"])
            vid_path = Path(row["video_path"]) if row["video_path"] else None

            # Remove from SQLite (measurements CASCADE)
            conn.execute("DELETE FROM sessions WHERE session_id = ?;", (session_id,))
            conn.commit()

        video_deleted = False
        files_deleted = False

        if delete_video and vid_path and vid_path.exists():
            try:
                vid_path.unlink(missing_ok=True)
                video_deleted = True
            except OSError as exc:
                logger.warning("Could not delete video file for %s: %s", session_id, exc)

        if delete_files and res_path.parent.exists():
            try:
                shutil.rmtree(res_path.parent, ignore_errors=True)
                files_deleted = True
            except OSError as exc:
                logger.warning("Could not delete result directory for %s: %s", session_id, exc)

        logger.info(
            "Deleted session %s (db_record=True, video_deleted=%s, files_deleted=%s)",
            session_id, video_deleted, files_deleted
        )
        return {
            "session_id": session_id,
            "deleted_record": True,
            "deleted_video": video_deleted,
            "deleted_files": files_deleted,
        }

    def reconcile_from_results(self, results_dir: str | Path = "data/results") -> dict[str, Any]:
        """Scans disk results directory and rebuilds missing historical entries idempotently.

        Handles older result.json formats with missing optional fields without fabricating data.
        """
        root = Path(results_dir)
        scanned = 0
        added = 0
        skipped = 0
        errors = 0

        if not root.exists():
            return {"scanned": 0, "added": 0, "skipped": 0, "errors": 0}

        with self._get_conn() as conn:
            existing_ids = {
                r["session_id"] for r in conn.execute("SELECT session_id FROM sessions;").fetchall()
            }

        for d in root.iterdir():
            if not d.is_dir():
                continue
            res_file = d / "result.json"
            if not res_file.exists():
                continue

            job_id = d.name
            scanned += 1

            if job_id in existing_ids:
                skipped += 1
                continue

            try:
                with open(res_file, encoding="utf-8") as fh:
                    data = json.load(fh)
                ok = self.save_session(job_id, data, results_dir=results_dir)
                if ok:
                    added += 1
                    existing_ids.add(job_id)
                else:
                    errors += 1
            except Exception as exc:  # noqa: BLE001
                logger.error("Error reading %s for reconciliation: %r", res_file, exc)
                errors += 1

        return {
            "scanned": scanned,
            "added": added,
            "skipped": skipped,
            "errors": errors,
        }

    # -------------------------------------------------------------------------
    # Player Roster & Individual Progress Analytics
    # -------------------------------------------------------------------------

    def update_coach_notes(self, session_id: str, notes: str) -> dict[str, Any]:
        """Persist coach annotations/drills notes onto an existing analysis session."""
        with self._get_conn() as conn:
            cur = conn.execute(
                "UPDATE sessions SET coach_notes = ? WHERE session_id = ?;",
                (notes or "", session_id),
            )
            if cur.rowcount == 0:
                raise ValueError(f"Session {session_id} not found.")
            conn.commit()
        return {"session_id": session_id, "coach_notes": notes or ""}

    def get_coach_notes(self, session_id: str) -> str:
        with self._get_conn() as conn:
            row = conn.execute("SELECT coach_notes FROM sessions WHERE session_id = ?;", (session_id,)).fetchone()
        return str(row["coach_notes"] or "") if row else ""

    def upsert_player(
        self,
        player_id: str,
        handedness: str | None = None,
        height_cm: float | None = None,
        weight_kg: float | None = None,
        role: str | None = None,
        notes: str | None = None,
    ) -> dict[str, Any]:
        pid = player_id.strip()
        if not pid:
            raise ValueError("player_id cannot be empty.")
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._get_conn() as conn:
            conn.execute(
                """
                INSERT INTO players (player_id, handedness, height_cm, weight_kg, role, notes, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(player_id) DO UPDATE SET
                    handedness = COALESCE(excluded.handedness, players.handedness),
                    height_cm = COALESCE(excluded.height_cm, players.height_cm),
                    weight_kg = COALESCE(excluded.weight_kg, players.weight_kg),
                    role = COALESCE(excluded.role, players.role),
                    notes = COALESCE(excluded.notes, players.notes),
                    updated_at = excluded.updated_at;
                """,
                (pid, handedness or "RIGHT", height_cm, weight_kg, role or "Batter", notes, now_iso, now_iso),
            )
            row = conn.execute("SELECT * FROM players WHERE player_id = ?;", (pid,)).fetchone()
        return dict(row)

    def list_player_profiles(self) -> list[dict[str, Any]]:
        """Return every player in the roster or session history with live progress KPIs."""
        with self._get_conn() as conn:
            roster_rows = {r["player_id"]: dict(r) for r in conn.execute("SELECT * FROM players;").fetchall()}
            sess_rows = conn.execute(
                """
                SELECT session_id, player_id, analysed_at, shot_display, pass_count, warn_count, fail_count,
                       biomechanical_index, batsman_handedness, player_height_cm
                FROM sessions
                WHERE player_id IS NOT NULL AND TRIM(player_id) != ''
                ORDER BY analysed_at ASC;
                """
            ).fetchall()

        by_player: dict[str, list[dict[str, Any]]] = {}
        for r in sess_rows:
            by_player.setdefault(r["player_id"], []).append(dict(r))

        all_ids = sorted(set(roster_rows.keys()) | set(by_player.keys()), key=lambda x: x.lower())
        profiles: list[dict[str, Any]] = []
        for pid in all_ids:
            meta = roster_rows.get(pid, {})
            sessions = by_player.get(pid, [])
            total_pass = sum(int(s.get("pass_count") or 0) for s in sessions)
            total_warn = sum(int(s.get("warn_count") or 0) for s in sessions)
            total_fail = sum(int(s.get("fail_count") or 0) for s in sessions)
            assessed = total_pass + total_warn + total_fail
            pass_rate = round(total_pass / assessed, 3) if assessed > 0 else None

            idx_vals = [float(s["biomechanical_index"]) for s in sessions if s.get("biomechanical_index") is not None]
            avg_idx = round(sum(idx_vals) / len(idx_vals), 1) if idx_vals else None
            delta_idx = round(idx_vals[-1] - idx_vals[0], 1) if len(idx_vals) >= 2 else None

            latest = sessions[-1] if sessions else None
            profiles.append({
                "player_id": pid,
                "handedness": meta.get("handedness") or (latest.get("batsman_handedness") if latest else "RIGHT"),
                "height_cm": meta.get("height_cm") or (latest.get("player_height_cm") if latest else None),
                "weight_kg": meta.get("weight_kg"),
                "role": meta.get("role") or "Batter",
                "notes": meta.get("notes"),
                "session_count": len(sessions),
                "pass_rate": pass_rate,
                "avg_biomechanical_index": avg_idx,
                "improvement_delta": delta_idx,
                "latest_shot": latest.get("shot_display") if latest else None,
                "latest_analysed_at": latest.get("analysed_at") if latest else None,
            })

        # Sort by most active / most recently analysed first
        profiles.sort(key=lambda p: (p["session_count"] == 0, -(p["session_count"]), p["player_id"].lower()))
        return profiles

    def get_player_progress(self, player_id: str) -> dict[str, Any]:
        """Return full longitudinal progress dossier for a single player."""
        pid = player_id.strip()
        with self._get_conn() as conn:
            meta_row = conn.execute("SELECT * FROM players WHERE player_id = ?;", (pid,)).fetchone()
            sessions = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT session_id, analysed_at, shot_id, shot_display, shot_confidence, overall_status,
                           pass_count, warn_count, fail_count, na_count, total_checks,
                           biomechanical_index, batsman_handedness, camera_view, timings_total_ms
                    FROM sessions
                    WHERE player_id = ?
                    ORDER BY analysed_at ASC;
                    """,
                    (pid,),
                ).fetchall()
            ]
            meas_rows = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT m.rule_id, m.display_name, m.phase, m.status, m.measured_value, m.unit
                    FROM measurements m
                    JOIN sessions s ON s.session_id = m.session_id
                    WHERE s.player_id = ? AND m.status IN ('PASS', 'WARN', 'FAIL');
                    """,
                    (pid,),
                ).fetchall()
            ]

        total_pass = sum(int(s.get("pass_count") or 0) for s in sessions)
        total_warn = sum(int(s.get("warn_count") or 0) for s in sessions)
        total_fail = sum(int(s.get("fail_count") or 0) for s in sessions)
        assessed = total_pass + total_warn + total_fail
        pass_rate = round(total_pass / assessed, 3) if assessed > 0 else None

        # Per-session trend points
        trend_points = []
        shot_dist: dict[str, int] = {}
        idx_vals = []
        for s in sessions:
            sh = s.get("shot_display") or "Abstained"
            shot_dist[sh] = shot_dist.get(sh, 0) + 1
            s_ass = int(s.get("pass_count") or 0) + int(s.get("warn_count") or 0) + int(s.get("fail_count") or 0)
            s_pr = round(int(s.get("pass_count") or 0) / s_ass * 100.0, 1) if s_ass > 0 else None
            bi = float(s["biomechanical_index"]) if s.get("biomechanical_index") is not None else None
            if bi is not None:
                idx_vals.append(bi)
            trend_points.append({
                "session_id": s["session_id"],
                "analysed_at": s["analysed_at"],
                "shot_display": sh,
                "biomechanical_index": bi,
                "pass_rate_pct": s_pr,
                "pass_count": int(s.get("pass_count") or 0),
                "warn_count": int(s.get("warn_count") or 0),
                "fail_count": int(s.get("fail_count") or 0),
            })

        # Rule-level recurring strengths & flaws
        rule_agg: dict[str, dict[str, Any]] = {}
        for m in meas_rows:
            rid = m["rule_id"]
            entry = rule_agg.setdefault(
                rid,
                {"rule_id": rid, "display_name": m["display_name"] or rid, "phase": m["phase"], "pass": 0, "warn": 0, "fail": 0},
            )
            entry[m["status"].lower()] += 1
        rule_summary = []
        for entry in rule_agg.values():
            tot = entry["pass"] + entry["warn"] + entry["fail"]
            entry["total"] = tot
            entry["pass_rate"] = round(entry["pass"] / tot, 3) if tot else 0.0
            rule_summary.append(entry)
        rule_summary.sort(key=lambda r: (r["pass_rate"], -r["fail"]))

        meta = dict(meta_row) if meta_row else {"player_id": pid, "handedness": "RIGHT", "role": "Batter"}
        return {
            "player": meta,
            "summary": {
                "session_count": len(sessions),
                "pass_rate": pass_rate,
                "total_pass": total_pass,
                "total_warn": total_warn,
                "total_fail": total_fail,
                "avg_biomechanical_index": round(sum(idx_vals) / len(idx_vals), 1) if idx_vals else None,
                "latest_biomechanical_index": idx_vals[-1] if idx_vals else None,
                "improvement_delta": round(idx_vals[-1] - idx_vals[0], 1) if len(idx_vals) >= 2 else None,
                "shot_distribution": shot_dist,
            },
            "trend": trend_points,
            "rule_breakdown": rule_summary,
            "sessions": list(reversed(sessions)),
        }
