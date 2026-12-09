"""Evaluation metrics: P/R/F1, confusion matrix, height/age stratified analysis, and bootstrap CIs."""

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


@dataclass
class ErrorEvaluationMetrics:
    precision: float
    recall: float
    f1: float
    confusion_matrix: Dict[str, int]
    bootstrap_ci_f1_95: Tuple[float, float]
    sample_count: int


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    """Computes precision, recall, f1, and confusion matrix dictionary."""
    y_t = np.array(y_true, dtype=int)
    y_p = np.array(y_pred, dtype=int)

    p = float(precision_score(y_t, y_p, zero_division=0))
    r = float(recall_score(y_t, y_p, zero_division=0))
    f = float(f1_score(y_t, y_p, zero_division=0))

    cm = confusion_matrix(y_t, y_p, labels=[0, 1])
    # cm layout: [[TN, FP], [FN, TP]]
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

    return {
        "precision": round(p, 3),
        "recall": round(r, 3),
        "f1": round(f, 3),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def compute_bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_bootstraps: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float]:
    """Computes percentile bootstrap confidence interval for F1 score."""
    n = len(y_true)
    if n < 5:
        base_f1 = float(f1_score(y_true, y_pred, zero_division=0))
        return (base_f1, base_f1)

    rng = np.random.RandomState(seed)
    scores: List[float] = []

    for _ in range(n_bootstraps):
        sample_indices = rng.randint(0, n, size=n)
        bs_true = y_true[sample_indices]
        bs_pred = y_pred[sample_indices]
        scores.append(float(f1_score(bs_true, bs_pred, zero_division=0)))

    alpha = (1.0 - confidence_level) / 2.0
    lower = float(np.percentile(scores, alpha * 100))
    upper = float(np.percentile(scores, (1.0 - alpha) * 100))
    return (round(lower, 3), round(upper, 3))


def evaluate_stratified_by_subgroups(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    heights_cm: np.ndarray,
    age_bands: np.ndarray,
) -> Dict[str, Any]:
    """Performs subgroup fairness/invariance evaluation across height bins and age bands."""
    results: Dict[str, Any] = {"height_bins": {}, "age_bands": {}}

    # 1. Height bins
    bins = [
        ("short (<165cm)", heights_cm < 165.0),
        ("medium (165-180cm)", (heights_cm >= 165.0) & (heights_cm <= 180.0)),
        ("tall (>180cm)", heights_cm > 180.0),
    ]

    for label, mask in bins:
        count = int(np.sum(mask))
        if count > 0:
            sub_metrics = compute_metrics(y_true[mask], y_pred[mask])
            results["height_bins"][label] = {
                "count": count,
                "f1": sub_metrics["f1"],
                "precision": sub_metrics["precision"],
                "recall": sub_metrics["recall"],
            }
        else:
            results["height_bins"][label] = {"count": 0, "f1": 0.0}

    # 2. Age bands
    for band in np.unique(age_bands):
        mask = age_bands == band
        count = int(np.sum(mask))
        if count > 0:
            sub_metrics = compute_metrics(y_true[mask], y_pred[mask])
            results["age_bands"][str(band)] = {
                "count": count,
                "f1": sub_metrics["f1"],
                "precision": sub_metrics["precision"],
                "recall": sub_metrics["recall"],
            }

    return results
