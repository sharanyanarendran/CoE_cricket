"""
PDF Biomechanical & Tactical Coaching Report Generator.

Uses matplotlib's Agg + PdfPages backend to generate a clean, multi-page
downloadable PDF report for any completed CricLens analysis job.
"""

from __future__ import annotations

import io
import textwrap
from datetime import datetime, timezone
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


def _wrap(text: str, width: int = 92) -> list[str]:
    if not text:
        return []
    lines: list[str] = []
    for para in str(text).splitlines():
        if not para.strip():
            lines.append("")
        else:
            lines.extend(textwrap.wrap(para.strip(), width=width))
    return lines


def generate_analysis_pdf(job_id: str, result: dict[str, Any]) -> bytes:
    """Render a 2-page executive biomechanical & coaching PDF report and return raw bytes."""
    buf = io.BytesIO()
    shot = result.get("shot_result") or {}
    assess = result.get("assessment") or {}
    bi = assess.get("biomechanical_index") or {}
    counts = assess.get("summary_counts") or {}
    evals = assess.get("rule_evaluations") or []
    phases = (result.get("phase_segmentation") or {}).get("phases") or []
    seq = result.get("kinematic_sequencing") or {}
    cf = result.get("counterfactuals") or {}
    fb = result.get("feedback") or {}
    vuln = result.get("vulnerability_report") or {}
    player = result.get("player") or {}

    shot_name = shot.get("display_name") or (shot.get("shot_id") or "Abstained").replace("_", " ").title()
    conf_str = f"{float(shot.get('confidence', 0.0)) * 100:.1f}%" if shot.get("confidence") is not None else "N/A"
    player_name = player.get("player_id") or "Unassigned Batter"
    handed = player.get("batsman_handedness") or "RIGHT"
    idx_str = f"{bi['score']:.1f} / 100 (Grade {bi.get('grade', '—')})" if bi.get("score") is not None else "N/A"
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    with PdfPages(buf) as pdf:
        # ── PAGE 1: Executive Summary, Phases, Rules & Kinematic Sequencing ──
        fig = plt.figure(figsize=(8.27, 11.69), dpi=150)  # A4 portrait
        ax = fig.add_axes([0, 0, 1, 1])
        ax.axis("off")

        # Top banner
        ax.add_patch(plt.Rectangle((0, 0.90), 1.0, 0.10, color="#0f172a"))
        ax.text(0.05, 0.955, "CRICLENS ACADEMY — BIOMECHANICAL & TACTICAL DOSSIER", color="#10b981", fontsize=11, fontweight="bold")
        ax.text(0.05, 0.922, f"Player: {player_name}  |  Shot: {shot_name} ({conf_str})  |  {handed} Handed", color="#f8fafc", fontsize=9.5)
        ax.text(0.95, 0.922, f"Generated {now_str}", color="#94a3b8", fontsize=8, ha="right")

        y = 0.865
        # KPI Strip
        kpis = [
            ("Biomechanical Index", idx_str),
            ("Rule Summary", f"{counts.get('PASS', 0)} Pass / {counts.get('WARN', 0)} Warn / {counts.get('FAIL', 0)} Fail"),
            ("Kinematic Sequence", str(seq.get("pattern") or "N/A").replace("_", " ")),
            ("Session ID", job_id[:12] + "..."),
        ]
        for i, (k, v) in enumerate(kpis):
            x0 = 0.05 + i * 0.232
            ax.add_patch(plt.Rectangle((x0, y - 0.045), 0.218, 0.06, facecolor="#f1f5f9", edgecolor="#cbd5e1", linewidth=0.8))
            ax.text(x0 + 0.01, y - 0.004, k.upper(), color="#64748b", fontsize=6.5, fontweight="bold")
            ax.text(x0 + 0.01, y - 0.032, str(v)[:26], color="#0f172a", fontsize=8.5, fontweight="bold")

        y -= 0.08
        # 5-Phase Segmentation
        ax.text(0.05, y, "1. 5-PHASE TEMPORAL SEGMENTATION", color="#059669", fontsize=9.5, fontweight="bold")
        y -= 0.022
        for ph in phases:
            valid = ph.get("phase_valid", False)
            name = str(ph.get("phase_name", "")).replace("_", " ")
            span = f"{ph.get('start_timestamp_ms', 0):.0f} – {ph.get('end_timestamp_ms', 0):.0f} ms (frames {ph.get('start_frame', 0)}..{ph.get('end_frame', 0)})" if valid else "Not resolved in clip"
            status_col = "#059669" if valid else "#94a3b8"
            ax.text(0.06, y, f"• {name:<18}", color="#0f172a", fontsize=8, fontweight="bold", family="monospace")
            ax.text(0.30, y, span, color=status_col, fontsize=8)
            y -= 0.018

        y -= 0.018
        # Rule Evaluations
        ax.text(0.05, y, "2. BIOMECHANICAL RULE EVALUATIONS & RELIABILITY ATTRIBUTION", color="#059669", fontsize=9.5, fontweight="bold")
        y -= 0.022
        for r in evals[:10]:
            st = r.get("status", "INSUFFICIENT_DATA")
            st_col = {"PASS": "#059669", "WARN": "#d97706", "FAIL": "#dc2626"}.get(st, "#64748b")
            val = r.get("measured_value")
            unit = "°" if r.get("unit") == "degrees" else ""
            val_str = f"{float(val):.1f}{unit}" if val is not None else "N/A"
            rng = r.get("expected_range") or {}
            rng_str = f"[{rng.get('min')} .. {rng.get('max')}{unit}]" if rng.get("min") is not None else ""
            ax.text(0.06, y, f"[{st:<5}]", color=st_col, fontsize=7.8, fontweight="bold", family="monospace")
            ax.text(0.16, y, f"{r.get('display_name', '')[:38]}", color="#0f172a", fontsize=8, fontweight="bold")
            ax.text(0.62, y, f"Measured: {val_str}  Target: {rng_str}", color="#334155", fontsize=7.8)
            y -= 0.015
            if r.get("attribution"):
                ax.text(0.16, y, str(r["attribution"])[:100], color="#64748b", fontsize=7)
                y -= 0.016
            else:
                y -= 0.005

        y -= 0.015
        # Kinematic Sequencing
        if seq.get("valid") and seq.get("events"):
            ax.text(0.05, y, "3. PROXIMAL-TO-DISTAL KINEMATIC SEQUENCING", color="#059669", fontsize=9.5, fontweight="bold")
            y -= 0.02
            for line in _wrap(seq.get("summary", ""), 98)[:3]:
                ax.text(0.06, y, line, color="#334155", fontsize=8)
                y -= 0.016
            y -= 0.006
            for ev in seq["events"]:
                ax.text(0.08, y, f"• {ev['label']:<22}  Peak @ {ev['timestamp_ms']:>6.1f} ms (Frame #{ev['frame_index']}, {ev['peak_velocity']} {ev['unit']})",
                        color="#0f172a", fontsize=7.8, family="monospace")
                y -= 0.016

        y -= 0.015
        # Counterfactuals
        adjs = cf.get("adjustments") or []
        if adjs:
            ax.text(0.05, y, f"4. COUNTERFACTUAL 'IDEALIZED YOU' ADJUSTMENTS (+{cf.get('total_projected_gain', 0)} pts projected)", color="#059669", fontsize=9.5, fontweight="bold")
            y -= 0.02
            for a in adjs[:4]:
                ax.text(0.06, y, f"• {a['display_name']} ({a['delta_label']}, +{a['projected_score_gain']} pts): {a['action_cue'][:85]}", color="#0f172a", fontsize=7.8)
                y -= 0.017

        ax.text(0.05, 0.03, "CricLens Academy — Page 1 of 2 | 2D single-camera kinematic estimates; rules are engineering placeholders.", color="#94a3b8", fontsize=7)
        pdf.savefig(fig)
        plt.close(fig)

        # ── PAGE 2: Extensive AI Coaching Feedback & Opponent Tactical Dossier ──
        fig2 = plt.figure(figsize=(8.27, 11.69), dpi=150)
        ax2 = fig2.add_axes([0, 0, 1, 1])
        ax2.axis("off")

        ax2.add_patch(plt.Rectangle((0, 0.92), 1.0, 0.08, color="#0f172a"))
        ax2.text(0.05, 0.955, f"COACHING INTELLIGENCE & OPPONENT SCOUTING — {player_name.upper()}", color="#10b981", fontsize=10.5, fontweight="bold")
        ax2.text(0.05, 0.932, f"Mode: {fb.get('feedback_mode', 'DETERMINISTIC')}  |  Shot: {shot_name}", color="#cbd5e1", fontsize=8.5)

        y = 0.89
        def write_section(title: str, lines: list[str], color: str = "#059669"):
            nonlocal y
            if y < 0.09 or not lines:
                return
            ax2.text(0.05, y, title, color=color, fontsize=9.2, fontweight="bold")
            y -= 0.02
            for ln in lines:
                if y < 0.07:
                    break
                ax2.text(0.06, y, ln, color="#1e293b", fontsize=8)
                y -= 0.0155
            y -= 0.014

        write_section("EXECUTIVE COACHING SUMMARY", _wrap(fb.get("summary", ""), 96))
        if fb.get("biomechanical_deep_dive"):
            write_section("BIOMECHANICAL DEEP DIVE", _wrap(fb["biomechanical_deep_dive"], 96))

        str_lines = []
        for s in (fb.get("strengths") or [])[:5]:
            str_lines.extend(_wrap(f"✓ {s}", 94))
        write_section("KEY STRENGTHS", str_lines)

        imp_lines = []
        for a in (fb.get("areas_for_improvement") or [])[:5]:
            imp_lines.extend(_wrap(f"• {a}", 94))
        write_section("PRIORITY AREAS FOR IMPROVEMENT", imp_lines, color="#d97706")

        if fb.get("match_application"):
            write_section("MATCH-DAY APPLICATION", _wrap(fb["match_application"], 96), color="#0284c7")

        drill_lines = []
        for d in (fb.get("drills") or [])[:4]:
            name = d.get("drill_name") or d.get("name") or "Drill"
            desc = d.get("description") or ""
            cue = f" [Cue: {d['focus_cue']}]" if d.get("focus_cue") else ""
            drill_lines.extend(_wrap(f"• {name}: {desc}{cue}", 94))
        write_section("PRESCRIBED CORRECTIVE DRILLS", drill_lines)

        # Opponent Tactical Dossier
        dossier = vuln.get("gemini_dossier") or {}
        if vuln.get("coaching_headline") or dossier.get("tactical_summary"):
            opp_lines = []
            if vuln.get("overall_exposure"):
                opp_lines.append(f"Exposure Level: {vuln['overall_exposure']}  |  Dismissal Profile: {vuln.get('dismissed_by_profile', '—')}")
            if dossier.get("tactical_summary"):
                opp_lines.extend(_wrap(dossier["tactical_summary"], 94))
            elif vuln.get("coaching_headline"):
                opp_lines.extend(_wrap(vuln["coaching_headline"], 94))
            counter = dossier.get("batter_neutralization_plan") or {}
            if counter.get("mental_cue"):
                opp_lines.extend(_wrap(f"Counter-Punch Cue: {counter['mental_cue']}", 94))
            write_section("OPPONENT TACTICAL SCOUTING DOSSIER", opp_lines, color="#dc2626")

        ax2.text(0.05, 0.03, "CricLens Academy — Page 2 of 2 | Numeric-guarded AI feedback grounded strictly in CV telemetry.", color="#94a3b8", fontsize=7)
        pdf.savefig(fig2)
        plt.close(fig2)

    buf.seek(0)
    return buf.read()
