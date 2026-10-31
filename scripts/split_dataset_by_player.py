#!/usr/bin/env python3
"""
CricLens Player-Grouped Dataset Splitter (Pair A)
================================================
Splits cricket batting datasets into Train / Validation / Test sets grouped by
Player Identifier (`player_id`) to strictly prevent data leakage across folds.

Usage:
    python scripts/split_dataset_by_player.py \
        --input data/annotations/dataset_manifest.json \
        --output-dir data/manifests/ \
        --train-ratio 0.70 --val-ratio 0.15 --test-ratio 0.15
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def create_player_grouped_split(
    samples: list[dict],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, list[dict]]:
    """
    Groups samples by player_id and assigns entire players to either train,
    validation, or test sets. This guarantees no frames or shots of player X
    appear in the test set if player X is in train.
    """
    assert abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-6, "Ratios must sum to 1.0"
    random.seed(seed)

    player_to_samples = defaultdict(list)
    for sample in samples:
        pid = sample.get("player_id", "unknown_player")
        player_to_samples[pid].append(sample)

    players = list(player_to_samples.keys())
    random.shuffle(players)

    n_players = len(players)
    n_train = max(1, int(n_players * train_ratio))
    n_val = max(1, int(n_players * val_ratio))

    train_players = set(players[:n_train])
    val_players = set(players[n_train : n_train + n_val])
    test_players = set(players[n_train + n_val :])

    # If small player count, ensure test gets at least one if possible
    if not test_players and len(val_players) > 1:
        moved = val_players.pop()
        test_players.add(moved)

    splits = {"train": [], "validation": [], "test": []}

    for pid, p_samples in player_to_samples.items():
        if pid in train_players:
            splits["train"].extend(p_samples)
        elif pid in val_players:
            splits["validation"].extend(p_samples)
        else:
            splits["test"].extend(p_samples)

    return splits


def main():
    parser = argparse.ArgumentParser(description="Split dataset grouped by player identifier.")
    parser.add_argument("--input", type=Path, help="Input dataset JSON manifest.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/manifests"))
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    if not args.input or not args.input.exists():
        print(f"[!] Input file '{args.input}' not provided or does not exist.")
        print("[*] Generating a synthetic demonstration manifest for verification...")
        samples = [
            {"sample_id": f"s_{i}", "player_id": f"batter_{i % 6}", "shot_id": "cover_drive", "video_path": f"videos/{i}.mp4"}
            for i in range(30)
        ]
    else:
        with open(args.input) as f:
            samples = json.load(f)

    splits = create_player_grouped_split(
        samples,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )

    for split_name, split_samples in splits.items():
        out_path = args.output_dir / f"{split_name}.json"
        with open(out_path, "w") as f:
            json.dump(split_samples, f, indent=2)
        print(f"[+] {split_name.capitalize()} split saved: {len(split_samples)} samples -> {out_path}")


if __name__ == "__main__":
    main()

