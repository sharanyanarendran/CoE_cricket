"""
Counterfactual "Idealized You" Biomechanical Adjustment Engine.

For every WARN or FAIL rule evaluation, computes the minimal perturbation (delta)
required to move the batter from their observed posture into the fault-free target band,
estimates the projected Biomechanical Index improvement, and emits structured joint targets
that the UI and Ghost Overlay can visualize.
"""

from __future__ import annotations

from typing import Any

from ai.assessment.evaluator import compute_biomechanical_index


def compute_counterfactuals(assessment: dict[str, Any]) -> dict[str, Any]:
    """Generate minimal posture perturbations to resolve all WARN/FAIL checkpoints."""
    evals = assessment.get("rule_evaluations", [])
    base_idx = assessment.get("biomechanical_index") or compute_biomechanical_index(evals)
    base_score = base_idx.get("score")

    adjustments: list[dict[str, Any]] = []
    simulated_evals = []

    for r in evals:
        status = r.get("status")
        val = r.get("measured_value")
        rng = r.get("expected_range") or {}
        lo, hi = rng.get("min"), rng.get("max")

        if status not in ("WARN", "FAIL") or val is None or (lo is None and hi is None):
            simulated_evals.append(r)
            continue

        # Compute minimal move into the safe interior (5% inside the violated boundary)
        width = max(1e-6, (hi - lo) if (lo is not None and hi is not None) else abs(hi if hi is not None else lo))
        margin = 0.05 * width
        if lo is not None and val < lo:
            target = round(lo + margin, 2)
            delta = round(target - val, 2)
            direction = "INCREASE"
        else:
            target = round(hi - margin, 2)
            delta = round(target - val, 2)
            direction = "DECREASE"

        unit = "°" if r.get("unit") == "degrees" else (" ratio" if r.get("unit") == "ratio" else "")
        sign = "+" if delta > 0 else ""

        # Compute counterfactual score gain if THIS single rule is fixed
        fixed_rule = {**r, "status": "PASS", "measured_value": target, "deviation": 0.0, "rule_score": 92.0}
        single_sim = [fixed_rule if x is r else x for x in evals]
        sim_score = compute_biomechanical_index(single_sim).get("score")
        gain = round(sim_score - base_score, 1) if (sim_score is not None and base_score is not None) else 0.0

        adjustments.append({
            "rule_id": r["rule_id"],
            "display_name": r["display_name"],
            "phase": r.get("phase"),
            "feature": r.get("feature"),
            "current_status": status,
            "current_value": round(float(val), 2),
            "target_value": target,
            "minimal_delta": delta,
            "delta_label": f"{sign}{delta:.1f}{unit}",
            "direction": direction,
            "unit": r.get("unit"),
            "projected_score_gain": max(0.0, gain),
            "action_cue": (
                f"{'Increase' if direction == 'INCREASE' else 'Reduce'} {r['display_name'].lower()} "
                f"by {abs(delta):.1f}{unit} (from {val:.1f}{unit} to {target:.1f}{unit}) during "
                f"{str(r.get('phase') or 'execution').replace('_', ' ').title()}."
            ),
            "coaching_hint": r.get("coaching_hint"),
        })
        simulated_evals.append(fixed_rule)

    # Sort by highest projected score gain first
    adjustments.sort(key=lambda a: (-a["projected_score_gain"], a["current_status"] != "FAIL"))
    projected_total = compute_biomechanical_index(simulated_evals).get("score")

    if not adjustments:
        headline = "All assessed checkpoints are already within the fault-free biomechanical manifold."
    else:
        top = adjustments[0]
        headline = (
            f"Top counterfactual fix: {top['display_name']} ({top['delta_label']}) "
            f"projected to raise your Biomechanical Index by +{top['projected_score_gain']:.1f} pts."
        )

    return {
        "current_index": base_score,
        "projected_index": projected_total,
        "total_projected_gain": round(projected_total - base_score, 1) if (projected_total is not None and base_score is not None) else 0.0,
        "headline": headline,
        "adjustments": adjustments,
    }
