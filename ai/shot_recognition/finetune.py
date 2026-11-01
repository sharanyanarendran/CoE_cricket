"""
Fine-tuning on newly recorded local/club footage.

Expected layout of new data:   <new_dir>/<label>/<video>.mp4   (label = dataset label, e.g. cover, pull)
Optional player ids:           file name prefix `<player>__<clip>.mp4`  (used to group; held-out by player)

  python -m ai.shot_recognition.finetune --new-dir data/raw/club --epochs 5

What it does
 1. Extracts frames for the new clips, appends them to data/processed/<dataset>/samples.csv with
    source='club' and group_id derived from player id (or file hash).
 2. Holds out whole players/groups for a club-only test split ('club_test').
 3. Fine-tunes the PRODUCTION checkpoint with a low learning rate.
 4. Compares old vs new on (a) original validation set and (b) club_test. The candidate is promoted only if it
    improves club_test macro-F1 without dropping original-val macro-F1 by more than --max-regression.
 5. Never overwrites the existing production checkpoint with a worse one.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from ai.shot_recognition.common import PROJECT_ROOT, pick_device, read_json, write_json
from ai.shot_recognition.compare import MODELS_DIR, PROD, promote_if_better
from ai.shot_recognition.models import build_model
from ai.shot_recognition.prepare_dataset import VIDEO_EXT, process_one
from ai.shot_recognition.train import ClipDataset, evaluate, metrics_dict
from torch.utils.data import DataLoader


def ingest(new_dir: Path, manifest: dict, holdout_frac: float, seed: int) -> pd.DataFrame:
    cache = Path(manifest["samples_csv"]).parent / "frames"
    rows = []
    for p in sorted(new_dir.rglob("*")):
        if p.suffix.lower() not in VIDEO_EXT:
            continue
        r = process_one({"path": str(p), "label": p.parent.name, "official_split": "club"}, cache,
                        manifest["num_frames"], manifest["frame_size"])
        if r.get("corrupt"):
            print("skip corrupt", p)
            continue
        player = p.stem.split("__")[0] if "__" in p.stem else hashlib.md5(str(p).encode()).hexdigest()[:8]
        r["group_id"] = f"club_{player}"
        r["source"] = "club"
        rows.append(r)
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("No new videos ingested.")
    rng = np.random.default_rng(seed)
    groups = df["group_id"].unique()
    rng.shuffle(groups)
    held = set(groups[: max(1, int(len(groups) * holdout_frac))])
    df["split"] = df["group_id"].map(lambda g: "club_test" if g in held else "train")
    return df.drop(columns=["hash", "hash_first"], errors="ignore")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--new-dir", required=True)
    ap.add_argument("--dataset", default="cricshot")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--holdout-frac", type=float, default=0.3)
    ap.add_argument("--max-regression", type=float, default=0.02)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    mpath = PROJECT_ROOT / "data/manifests" / f"{a.dataset}_manifest.json"
    manifest = read_json(mpath)
    classes = manifest["classes"]
    base = pd.read_csv(manifest["samples_csv"])
    new = ingest(Path(a.new_dir), manifest, a.holdout_frac, a.seed)
    unknown = set(new["label"]) - set(classes)
    if unknown:
        raise SystemExit(f"New labels not in manifest classes: {unknown}")
    if "source" not in base:
        base["source"] = "original"
    df = pd.concat([base, new], ignore_index=True).drop_duplicates(subset="path", keep="last")
    df.to_csv(manifest["samples_csv"], index=False)
    manifest["counts"] = {s: int((df["split"] == s).sum()) for s in df["split"].unique()}
    manifest["per_class"] = {c: int((df["label"] == c).sum()) for c in classes}
    write_json(mpath, manifest)

    prod = read_json(PROD)
    ck = torch.load(MODELS_DIR / prod["checkpoint"], map_location="cpu")
    device = pick_device(a.device)
    frames = ck["frames"]

    def loader(split, train=False, d=None):
        sub = df[df.split == split] if d is None else d
        return DataLoader(ClipDataset(sub, classes, train, frames), batch_size=8, shuffle=train, num_workers=0)

    def load(state):
        m = build_model(ck["kind"], len(classes), backbone=ck["backbone"], pretrained=False, dropout=ck["dropout"])
        m.load_state_dict(state)
        return m.to(device)

    def score(m):
        out = {}
        for split in ("val", "club_test"):
            sub = df[df.split == split]
            if len(sub):
                y, p, pr, _ = evaluate(m, loader(split), device, len(classes))
                out[split] = metrics_dict(y, p, pr, classes)["macro_f1"]
        return out

    old = load(ck["state_dict"])
    old_scores = score(old)

    # fine-tune: club samples + a replay slice of original training data to limit forgetting
    club_train = df[(df.split == "train") & (df.get("source") == "club")]
    replay = df[(df.split == "train") & (df.get("source") != "club")].sample(
        n=min(len(club_train) * 3, int((df.split == "train").sum())), random_state=a.seed)
    ft_df = pd.concat([club_train, replay])
    model = load(ck["state_dict"])
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)
    for ep in range(a.epochs):
        model.train()
        for x, y in loader(None, True, ft_df):
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            crit(model(x), y).backward()
            opt.step()
        print(f"finetune epoch {ep + 1}/{a.epochs} done", flush=True)
    new_scores = score(model)

    print("old:", old_scores, "new:", new_scores)
    ok_val = new_scores.get("val", 0) >= old_scores.get("val", 0) - a.max_regression
    ok_club = new_scores.get("club_test", 0) > old_scores.get("club_test", 0)
    run = f"{ck['kind']}_{ck['backbone']}_ft_{len(club_train)}club"
    out = MODELS_DIR / run
    out.mkdir(parents=True, exist_ok=True)
    torch.save({**ck, "state_dict": model.state_dict()}, out / "best.pt")
    report = {"old": old_scores, "new": new_scores, "promoted": bool(ok_val and ok_club), "run": run}
    write_json(out / "finetune_comparison.json", report)
    if ok_val and ok_club:
        run_metrics = {"run": run, "val": {"macro_f1": new_scores["val"]},
                       "test": {"macro_f1": new_scores.get("club_test", 0), "accuracy": 0.0, "top3_accuracy": 0.0}}
        write_json(PROD, {"checkpoint": f"{run}/best.pt", "version": run,
                          "metrics": {"val_macro_f1": new_scores["val"], "test_macro_f1": new_scores["club_test"],
                                      "test_accuracy": None, "test_top3": None}})
        print(f"PROMOTED fine-tuned model {run}")
    else:
        print("Fine-tuned model NOT promoted (no club improvement or original-val regression). Production unchanged.")


if __name__ == "__main__":
    main()
