"""
Train + evaluate shot-recognition models.

  python -m ai.shot_recognition.train --kind frame_cnn --epochs 15
  python -m ai.shot_recognition.train --kind cnn_lstm  --epochs 15
  python -m ai.shot_recognition.compare   # picks the best on the validation set

Checkpoints: ai/shot_recognition/models/<run>/best.pt  (git-ignored)
Metrics:     ai/shot_recognition/models/<run>/metrics.json, confusion_matrix.png, curves.png
TensorBoard: runs/shot/<run>
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, confusion_matrix, precision_recall_fscore_support, top_k_accuracy_score)
from torch.utils.data import DataLoader, Dataset

from ai.shot_recognition.common import IMAGENET_MEAN, IMAGENET_STD, PROJECT_ROOT, pick_device, read_json, write_json
from ai.shot_recognition.models import build_model

MODELS_DIR = PROJECT_ROOT / "ai/shot_recognition/models"


class ClipDataset(Dataset):
    def __init__(self, df: pd.DataFrame, classes: list[str], train: bool, t: int = 8):
        self.df = df.reset_index(drop=True)
        self.c2i = {c: i for i, c in enumerate(classes)}
        self.train, self.t = train, t

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        frames = np.load(row["cache"])  # (T0,H,W,3) uint8
        t0 = len(frames)
        if self.train:
            idx = np.sort(np.random.choice(t0, self.t, replace=t0 < self.t))
        else:
            idx = np.linspace(0, t0 - 1, self.t).round().astype(int)
        x = frames[idx].astype(np.float32) / 255.0
        if self.train:
            if np.random.rand() < 0.5:  # mirror = left-handed variant
                x = x[:, :, ::-1]
            x = np.clip(x * np.random.uniform(0.75, 1.25) + np.random.uniform(-0.08, 0.08), 0, 1)
            h, w = x.shape[1:3]
            s = np.random.uniform(0.8, 1.0)
            ch, cw = int(h * s), int(w * s)
            y0, x0 = np.random.randint(0, h - ch + 1), np.random.randint(0, w - cw + 1)
            crop = x[:, y0:y0 + ch, x0:x0 + cw]
            import cv2
            x = np.stack([cv2.resize(f, (w, h)) for f in crop])
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(np.ascontiguousarray(x)).permute(0, 3, 1, 2), self.c2i[row["label"]]


def evaluate(model, loader, device, num_classes):
    model.eval()
    ys, ps, probs_all, loss_sum = [], [], [], 0.0
    crit = nn.CrossEntropyLoss()
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss_sum += crit(logits, y).item() * len(y)
            pr = torch.softmax(logits, 1)
            probs_all.append(pr.cpu().numpy())
            ps += pr.argmax(1).cpu().tolist()
            ys += y.cpu().tolist()
    probs = np.concatenate(probs_all)
    return np.array(ys), np.array(ps), probs, loss_sum / max(len(ys), 1)


def metrics_dict(y, p, probs, classes):
    n = len(classes)
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, labels=range(n), average="macro", zero_division=0)
    _, _, f1c, sup = precision_recall_fscore_support(y, p, labels=range(n), zero_division=0)
    return {
        "accuracy": float(accuracy_score(y, p)),
        "macro_precision": float(pr), "macro_recall": float(rc), "macro_f1": float(f1),
        "top3_accuracy": float(top_k_accuracy_score(y, probs, k=min(3, n), labels=range(n))),
        "per_class_f1": {c: float(f) for c, f in zip(classes, f1c)},
        "per_class_support": {c: int(s) for c, s in zip(classes, sup)},
        "confusion_matrix": confusion_matrix(y, p, labels=range(n)).tolist(),
        "n_samples": int(len(y)),
    }


def plot_confusion(cm, classes, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_curves(hist, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(hist["train_loss"], label="train")
    ax[0].plot(hist["val_loss"], label="val")
    ax[0].set_title("Loss")
    ax[0].legend()
    ax[1].plot(hist["val_f1"], label="val macro-F1")
    ax[1].set_title("Validation macro-F1")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def make_loaders(df, classes, batch, frames, workers, balanced=True):
    tr, va, te = (df[df.split == s] for s in ("train", "val", "test"))
    sampler = None
    if balanced:  # imbalance handling: weighted sampling
        cnt = tr["label"].value_counts()
        w = tr["label"].map(lambda c: 1.0 / cnt[c]).values
        sampler = torch.utils.data.WeightedRandomSampler(w, len(tr), replacement=True)
    mk = lambda d, t, **k: DataLoader(ClipDataset(d, classes, t, frames), batch_size=batch, num_workers=workers,
                                      persistent_workers=workers > 0, **k)
    return mk(tr, True, sampler=sampler), mk(va, False), mk(te, False)


def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    manifest = read_json(PROJECT_ROOT / "data/manifests" / f"{args.dataset}_manifest.json")
    classes = manifest["classes"]
    df = pd.read_csv(manifest["samples_csv"])
    device = pick_device(args.device)
    run = args.run or f"{args.kind}_{args.backbone}"
    out = MODELS_DIR / run
    out.mkdir(parents=True, exist_ok=True)

    tr_l, va_l, te_l = make_loaders(df, classes, args.batch, args.frames, args.workers)
    model = build_model(args.kind, len(classes), backbone=args.backbone, pretrained=True, dropout=args.dropout).to(device)
    # transfer learning: lower LR for the pretrained backbone
    bb = list(model.backbone.parameters())
    rest = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
    opt = torch.optim.AdamW([{"params": bb, "lr": args.lr * 0.1}, {"params": rest, "lr": args.lr}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)

    try:
        from torch.utils.tensorboard import SummaryWriter
        tb = SummaryWriter(PROJECT_ROOT / "runs/shot" / run)
    except Exception:  # noqa: BLE001
        tb = None

    hist = {"train_loss": [], "val_loss": [], "val_f1": []}
    best_f1, bad = -1.0, 0
    for ep in range(args.epochs):
        model.train()
        t0, tl, n = time.time(), 0.0, 0
        for x, y in tr_l:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tl += loss.item() * len(y)
            n += len(y)
        y, p, probs, vl = evaluate(model, va_l, device, len(classes))
        m = metrics_dict(y, p, probs, classes)
        sched.step(m["macro_f1"])
        hist["train_loss"].append(tl / n)
        hist["val_loss"].append(vl)
        hist["val_f1"].append(m["macro_f1"])
        if tb:
            tb.add_scalar("loss/train", tl / n, ep)
            tb.add_scalar("loss/val", vl, ep)
            tb.add_scalar("f1/val", m["macro_f1"], ep)
        print(f"[{run}] ep{ep + 1}/{args.epochs} train_loss={tl / n:.3f} val_loss={vl:.3f} "
              f"val_acc={m['accuracy']:.3f} val_f1={m['macro_f1']:.3f} ({time.time() - t0:.0f}s)", flush=True)
        if m["macro_f1"] > best_f1:
            best_f1, bad = m["macro_f1"], 0
            torch.save({"state_dict": model.state_dict(), "classes": classes, "kind": args.kind,
                        "backbone": args.backbone, "frames": args.frames, "frame_size": manifest["frame_size"],
                        "dropout": args.dropout, "val_macro_f1": best_f1, "epoch": ep + 1}, out / "best.pt")
        else:
            bad += 1
            if bad >= args.patience:
                print("early stopping")
                break

    ck = torch.load(out / "best.pt", map_location=device)
    model.load_state_dict(ck["state_dict"])
    res = {"run": run, "args": vars(args), "classes": classes, "history": hist}
    for split, loader in (("val", va_l), ("test", te_l)):
        y, p, probs, _ = evaluate(model, loader, device, len(classes))
        res[split] = metrics_dict(y, p, probs, classes)
    res["best_epoch"] = ck["epoch"]
    res["device"] = device
    write_json(out / "metrics.json", res)
    plot_confusion(res["test"]["confusion_matrix"], classes, out / "confusion_matrix.png")
    plot_curves(hist, out / "curves.png")
    print(f"[{run}] TEST acc={res['test']['accuracy']:.3f} macro_f1={res['test']['macro_f1']:.3f} "
          f"top3={res['test']['top3_accuracy']:.3f}")
    return res


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["frame_cnn", "cnn_lstm"], default="frame_cnn")
    ap.add_argument("--backbone", default="resnet18")
    ap.add_argument("--dataset", default="cricshot")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--run", default=None)
    return ap.parse_args(argv)


if __name__ == "__main__":
    train(parse())
