#!/usr/bin/env python3
"""
Build configs/shot_manifest.json from the *prepared dataset manifest* (classes are discovered, not hardcoded).

Dataset labels are mapped to product shot ids / display names via configs/label_mapping.json
(a human-editable file). Unmapped labels fall back to the raw label so nothing is silently dropped.
Coverage status is derived from sample counts.

  python scripts/build_shot_manifest.py --dataset cricshot
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WELL, LOW = 100, 20


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cricshot")
    ap.add_argument("--threshold", type=float, default=0.55)
    args = ap.parse_args()

    dm = json.loads((ROOT / "data/manifests" / f"{args.dataset}_manifest.json").read_text())
    mapping = json.loads((ROOT / "configs/label_mapping.json").read_text())["labels"]
    shots = []
    for label in dm["classes"]:
        m = mapping.get(label, {})
        n = dm["per_class"][label]
        status = "WELL_REPRESENTED" if n >= WELL else "LOW_DATA_EXPERIMENTAL" if n >= LOW else "UNSUPPORTED_ZERO_SHOT"
        shots.append({
            "shot_id": m.get("shot_id", label),
            "dataset_label": label,
            "display_name": m.get("display_name", label.replace("_", " ").title()),
            "execution_type": m.get("execution_type", "UNKNOWN"),
            "description": m.get("description", ""),
            "coverage": {
                "sample_count": n,
                "coverage_status": status,
                "minimum_confidence_threshold": args.threshold,
            },
            "provenance": dm.get("license", "unknown"),
        })
    out = {
        "manifest_version": "2.0.0",
        "description": "Generated from the prepared dataset manifest. Do not hand-edit; re-run scripts/build_shot_manifest.py.",
        "dataset": dm["name"],
        "shots": shots,
    }
    (ROOT / "configs/shot_manifest.json").write_text(json.dumps(out, indent=2))
    print(f"wrote configs/shot_manifest.json with {len(shots)} shots")


if __name__ == "__main__":
    main()
