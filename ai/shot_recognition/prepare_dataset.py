"""
Dataset preparation & inspection for the shot-recognition pipeline.

  python -m ai.shot_recognition.prepare_dataset --root data/raw/cricshot --out data/processed/cricshot

Steps
 1. Discover samples (class-folder layout, optionally under train/val/test): videos only.
 2. Validate decodability (corrupt files are listed, not silently dropped).
 3. Cache T uniformly-sampled frames per video as uint8 .npy (fast training).
 4. Perceptual-hash near-duplicate clustering -> `group_id` (stand-in for "original video";
    the dataset ships no player/video ids, so this is best-effort leakage control).
 5. Stratified GROUP split into train/val/test so no duplicate cluster crosses splits.
 6. Write data/manifests/<name>_manifest.json (classes are read from the data, never hardcoded),
    a samples CSV, and docs/dataset_inspection_report.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from ai.shot_recognition.common import PROJECT_ROOT, sample_frames, write_json

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def discover(root: Path) -> list[dict]:
    items = []
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() not in VIDEO_EXT or p.name.startswith("."):
            continue
        rel = p.relative_to(root).parts
        official = next((x for x in rel if x in ("train", "val", "valid", "validation", "test")), None)
        label = p.parent.name
        items.append({"path": str(p), "label": label, "official_split": official or "none"})
    return items


def dhash(img_rgb: np.ndarray, size: int = 8) -> int:
    g = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    g = cv2.resize(g, (size + 1, size), interpolation=cv2.INTER_AREA)
    diff = g[:, 1:] > g[:, :-1]
    return int("".join("1" if b else "0" for b in diff.flatten()), 2)


def process_one(item: dict, cache_dir: Path, num_frames: int, size: int) -> dict:
    out = dict(item)
    try:
        cap = cv2.VideoCapture(item["path"])
        out["fps"] = float(cap.get(cv2.CAP_PROP_FPS) or 0)
        out["n_frames"] = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        out["width"] = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        out["height"] = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        frames = sample_frames(item["path"], num_frames, size)
        key = hashlib.md5(item["path"].encode()).hexdigest()[:16]
        npy = cache_dir / f"{key}.npy"
        np.save(npy, frames)
        out["cache"] = str(npy)
        out["hash"] = dhash(frames[len(frames) // 2])
        out["hash_first"] = dhash(frames[0])
        out["corrupt"] = False
    except Exception as exc:  # noqa: BLE001
        out.update(corrupt=True, error=str(exc))
    return out


def cluster_duplicates(df: pd.DataFrame, max_hamming: int = 4) -> pd.Series:
    """Union-find over (mid-frame dhash AND first-frame dhash) near matches."""
    n = len(df)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    hashes = df["hash"].tolist()
    firsts = df["hash_first"].tolist()
    for i in range(n):
        for j in range(i + 1, n):
            if bin(hashes[i] ^ hashes[j]).count("1") <= max_hamming and \
               bin(firsts[i] ^ firsts[j]).count("1") <= max_hamming + 2:
                parent[find(j)] = find(i)
    return pd.Series([find(i) for i in range(n)], index=df.index)


def grouped_stratified_split(df: pd.DataFrame, ratios=(0.7, 0.15, 0.15), seed: int = 42) -> pd.Series:
    rng = np.random.default_rng(seed)
    split = pd.Series("train", index=df.index)
    for label, sub in df.groupby("label"):
        groups = sub["group_id"].unique().tolist()
        rng.shuffle(groups)
        sizes = sub.groupby("group_id").size().to_dict()
        total = len(sub)
        targets = {"test": ratios[2] * total, "val": ratios[1] * total}
        counts = Counter()
        for g in groups:
            for name in ("test", "val"):
                if counts[name] < targets[name]:
                    split[sub.index[sub["group_id"] == g]] = name
                    counts[name] += sizes[g]
                    break
    return split


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(PROJECT_ROOT / "data/raw/cricshot"))
    ap.add_argument("--out", default=str(PROJECT_ROOT / "data/processed/cricshot"))
    ap.add_argument("--name", default="cricshot")
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--size", type=int, default=160)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help="debug: limit samples")
    ap.add_argument("--license", default="apache-2.0 (Hugging Face rokmr/cricket-shot; derived from CricShot10)")
    args = ap.parse_args()

    root, out = Path(args.root), Path(args.out)
    cache = out / "frames"
    cache.mkdir(parents=True, exist_ok=True)
    items = discover(root)
    if args.limit:
        items = items[: args.limit]
    if not items:
        raise SystemExit(f"No videos found under {root}")
    print(f"found {len(items)} videos")

    with ThreadPoolExecutor(args.workers) as ex:
        rows = list(ex.map(lambda it: process_one(it, cache, args.frames, args.size), items))
    df = pd.DataFrame(rows)
    corrupt = df[df["corrupt"]]
    df = df[~df["corrupt"]].reset_index(drop=True)
    df["group_id"] = cluster_duplicates(df)
    df["split"] = grouped_stratified_split(df, seed=args.seed)

    classes = sorted(df["label"].unique().tolist())
    dup_groups = df.groupby("group_id").size()
    cross_split = df.groupby("group_id")["official_split"].nunique()
    n_leak_official = int((cross_split > 1).sum())

    manifest = {
        "name": args.name,
        "classes": classes,
        "num_frames": args.frames,
        "frame_size": args.size,
        "samples_csv": str(out / "samples.csv"),
        "license": args.license,
        "seed": args.seed,
        "counts": {s: int((df["split"] == s).sum()) for s in ("train", "val", "test")},
        "per_class": {c: int((df["label"] == c).sum()) for c in classes},
        "provenance_note": "No player/video ids shipped; group_id = near-duplicate cluster (best effort).",
    }
    write_json(PROJECT_ROOT / "data/manifests" / f"{args.name}_manifest.json", manifest)
    df.drop(columns=["hash", "hash_first"]).to_csv(out / "samples.csv", index=False)

    # ---- report ----
    per_class = df["label"].value_counts()
    imb = per_class.max() / per_class.min()
    fmt = df.groupby(df["path"].map(lambda p: Path(p).suffix.lower())).size().to_dict()
    res = df.groupby(["width", "height"]).size().sort_values(ascending=False).head(5)
    lines = [
        "# Dataset Inspection Report", "",
        f"- Source: `{args.root}`  ·  License/provenance: {args.license}",
        f"- Videos found: {len(items)}  ·  decodable: {len(df)}  ·  corrupt: {len(corrupt)}",
        f"- Formats: {fmt}",
        f"- Classes ({len(classes)}): {classes}",
        f"- Class imbalance (max/min): {imb:.2f}",
        f"- Near-duplicate clusters with >1 member: {int((dup_groups > 1).sum())} "
        f"(covering {int(dup_groups[dup_groups > 1].sum())} videos)",
        f"- Near-duplicate clusters spanning >1 OFFICIAL split (leakage risk in shipped split): {n_leak_official}",
        "- Missing labels: 0 (label = parent folder)",
        "- Player / camera diversity: NOT recorded in dataset; cannot be verified.", "",
        "## Samples per class", "", "| class | total | train | val | test |", "|---|---|---|---|---|",
    ]
    for c in classes:
        s = df[df.label == c]["split"].value_counts()
        lines.append(f"| {c} | {int(per_class[c])} | {s.get('train', 0)} | {s.get('val', 0)} | {s.get('test', 0)} |")
    lines += ["", "## Top resolutions", "", res.to_string()]
    if len(corrupt):
        lines += ["", "## Corrupt files", ""] + [f"- {p}" for p in corrupt["path"].tolist()]
    lines += ["", "## Caveat", "",
              "Splits here are grouped by near-duplicate cluster, not by true player/match identity "
              "(unavailable). Test scores are therefore an upper bound on real-world generalisation; "
              "validate on your own club footage."]
    rep = PROJECT_ROOT / "docs" / "dataset_inspection_report.md"
    rep.write_text("\n".join(lines))
    print("\n".join(lines[:16]))
    print(f"report -> {rep}")


if __name__ == "__main__":
    main()
