#!/usr/bin/env python3
"""
Generate configs/technique_rules.v1.json (shot-specific, phase-specific rules).

IMPORTANT: every numeric range here is an UNVALIDATED_PLACEHOLDER chosen to be *permissive*
(it flags only clearly atypical 2D image-plane values). None are coach-approved ideal angles.
Replace/validate via a coach review and bump the rules_version. Do not present as authoritative.
"""
from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "configs" / "technique_rules.v1.json"
SRC = "No validated source. Permissive placeholder for system development; requires coach review."
FRONT = ["cover_drive", "straight_drive", "defensive", "flick", "lofted_drive"]
BACK = ["pull", "hook", "square_cut", "late_cut"]
ALL = FRONT + BACK + ["sweep"]
HAND = ["RIGHT", "LEFT"]

# (rule_id, feature, phase, shots, min, max, display, hint)
SPECS = [
    ("front_knee_flexion__STRIDE", "front_knee_flexion", "STRIDE", FRONT, 110, 178,
     "Front Knee Angle during Stride",
     "Let the front knee bend and absorb weight as you step into the shot."),
    ("front_elbow_angle__SHOT_EXECUTION", "front_elbow_angle", "SHOT_EXECUTION", FRONT, 90, 178,
     "Front Elbow Angle at Execution",
     "Lead with the front elbow and extend the arms through the line of the ball."),
    ("head_offset_front_ankle__SHOT_EXECUTION", "head_offset_front_ankle", "SHOT_EXECUTION", FRONT, -0.4, 0.4,
     "Head Position over Front Foot",
     "Keep your head still and over the front foot at the point of contact."),
    ("trunk_inclination__SHOT_EXECUTION", "trunk_inclination", "SHOT_EXECUTION", FRONT + BACK, 0, 40,
     "Trunk Lean at Execution",
     "Stay balanced; avoid falling away or over-leaning at execution."),
    ("balance_offset__SHOT_EXECUTION", "balance_offset", "SHOT_EXECUTION", ALL, -0.6, 0.6,
     "Balance (Hip Centre vs Base)",
     "Keep your weight centred over your base through the shot."),
    ("head_offset_hip__SHOT_EXECUTION", "head_offset_hip", "SHOT_EXECUTION", BACK, -0.45, 0.45,
     "Head Position over Hips",
     "Keep the head steady and stacked over the body on back-foot shots."),
    ("front_elbow_angle__SHOT_EXECUTION#back", "front_elbow_angle", "SHOT_EXECUTION", BACK, 60, 178,
     "Front Elbow Angle at Execution (back-foot)",
     "Keep the elbow high and controlled through the hitting zone."),
    ("trunk_inclination__SHOT_EXECUTION#sweep", "trunk_inclination", "SHOT_EXECUTION", ["sweep"], 0, 70,
     "Trunk Lean at Execution (sweep)",
     "Lean into the sweep with control; keep the head over the front knee."),
    ("base_width_ratio__STANCE", "base_width_ratio", "STANCE", ALL, 0.1, 1.0,
     "Stance Base Width / Leg Length",
     "Set a stable, balanced stance, roughly shoulder-width."),
]


def build() -> dict:
    rules = []
    for rid, feat, phase, shots, lo, hi, disp, hint in SPECS:
        is_ratio = feat.endswith(("ratio", "offset_front_ankle", "offset_hip", "balance_offset"))
        er = ({"min_ratio": lo, "max_ratio": hi} if is_ratio else {"min_degrees": lo, "max_degrees": hi})
        er["validation_status"] = "UNVALIDATED_PLACEHOLDER"
        rules.append({
            "rule_id": rid,
            "metric_id": rid.split("#")[0],
            "display_name": disp,
            "description": f"{feat} measured in phase {phase} (2D image plane).",
            "dimensionality_class": "MEASURABLE_2D",
            "applicable_shots": shots,
            "applicable_handedness": HAND,
            "phase_measured": phase,
            "expected_range": er,
            "confidence_requirement": 0.5,
            "validation_status": "UNVALIDATED_PLACEHOLDER",
            "source_reference": SRC,
            "evidence_notes": "Permissive placeholder range; not a coach-approved ideal.",
            "coaching_hint": hint,
            "last_reviewed_by": None,
            "last_reviewed_at": None,
        })
    return {
        "rules_version": "v1.1.0",
        "validation_warning": (
            "ALL RULES IN THIS FILE ARE UNVALIDATED PLACEHOLDERS. Threshold values have NOT been reviewed by a "
            "qualified cricket coach and are NOT supported by peer-reviewed biomechanical evidence. They must not "
            "be used for authoritative coaching assessment until formally reviewed."
        ),
        "rules": rules,
    }


if __name__ == "__main__":
    OUT.write_text(json.dumps(build(), indent=2))
    print(f"wrote {OUT} with {len(build()['rules'])} rules")
