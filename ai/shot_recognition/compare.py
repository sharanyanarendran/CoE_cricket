"""
Model registry helpers: compare runs and promote the best checkpoint WITHOUT overwriting a better one.

  python -m ai.shot_recognition.compare                 # compare all runs, promote if better than production
  python -m ai.shot_recognition.compare --runs frame_cnn_resnet18 cnn_lstm_resnet18
"""

from __future__ import annotations

import argparse
import datetime as dt

from ai.shot_recognition.common import PROJECT_ROOT, read_json, write_json

MODELS_DIR = PROJECT_ROOT / "ai/shot_recognition/models"
PROD = MODELS_DIR / "production.json"


def load_runs(names: list[str] | None) -> list[dict]:
    runs = []
    for d in sorted(MODELS_DIR.iterdir()):
        m = d / "metrics.json"
        if d.is_dir() and m.exists() and (not names or d.name in names):
            runs.append(read_json(m))
    return runs


def promote_if_better(run: dict, force: bool = False) -> bool:
    """Promote `run` only if its validation macro-F1 beats the current production model."""
    cand = run["val"]["macro_f1"]
    if PROD.exists() and not force:
        cur = read_json(PROD)["metrics"]["val_macro_f1"]
        if cand <= cur:
            print(f"NOT promoting {run['run']}: val F1 {cand:.4f} <= production {cur:.4f}")
            return False
    write_json(PROD, {
        "checkpoint": f"{run['run']}/best.pt",
        "version": f"{run['run']}-{dt.date.today().isoformat()}",
        "promoted_at": dt.datetime.now().isoformat(timespec="seconds"),
        "metrics": {"val_macro_f1": cand, "test_macro_f1": run["test"]["macro_f1"],
                    "test_accuracy": run["test"]["accuracy"], "test_top3": run["test"]["top3_accuracy"]},
    })
    print(f"PROMOTED {run['run']} (val F1 {cand:.4f})")
    return True


def write_report(runs: list[dict]) -> None:
    lines = ["# Shot Recognition — Model Performance Report", "",
             "All numbers below were measured by `ai/shot_recognition/train.py` on this machine; none are estimated.",
             "Test split = grouped (near-duplicate-cluster) hold-out; player identity is not available in the dataset.", "",
             "| run | model | val macro-F1 | test acc | test macro-F1 | test top-3 | best epoch |", "|---|---|---|---|---|---|---|"]
    for r in runs:
        lines.append(f"| {r['run']} | {r['args']['kind']} | {r['val']['macro_f1']:.3f} | {r['test']['accuracy']:.3f} | "
                     f"{r['test']['macro_f1']:.3f} | {r['test']['top3_accuracy']:.3f} | {r['best_epoch']} |")
    best = max(runs, key=lambda r: r["val"]["macro_f1"])
    lines += ["", f"Selected by validation macro-F1: **{best['run']}**.", "", "## Per-class test F1 (selected model)", "",
              "| class | F1 | support |", "|---|---|---|"]
    for c, f in best["test"]["per_class_f1"].items():
        lines.append(f"| {c} | {f:.3f} | {best['test']['per_class_support'][c]} |")
    lines += ["", f"Confusion matrix: `ai/shot_recognition/models/{best['run']}/confusion_matrix.png`", "",
              "## Caveats", "",
              "- CNN-LSTM is an experiment; it is selected only if it wins on validation.",
              "- Dataset provides no player ids; real-world accuracy on unseen players/venues is unmeasured until club footage is added."]
    (PROJECT_ROOT / "docs/model_performance_report.md").write_text("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    runs = load_runs(a.runs)
    if not runs:
        raise SystemExit("No trained runs found.")
    write_report(runs)
    promote_if_better(max(runs, key=lambda r: r["val"]["macro_f1"]), a.force)


if __name__ == "__main__":
    main()
