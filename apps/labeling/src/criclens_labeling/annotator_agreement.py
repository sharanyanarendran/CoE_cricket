"""Computes inter-annotator agreement (Cohen's Kappa) across cricket coaching labels."""

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
from sklearn.metrics import cohen_kappa_score


@dataclass
class KappaMetric:
    error_id: str
    kappa: float
    observed_agreement: float
    status: str


@dataclass
class AgreementReport:
    annotator_1: str
    annotator_2: str
    num_clips: int
    mean_kappa: float
    per_error: List[KappaMetric]
    overall_quality: str


def compute_annotator_agreement(
    annotations: List[Dict[str, any]],
    annotator_1: str,
    annotator_2: str,
) -> AgreementReport:
    """Computes Cohen's Kappa score between two coaches across error categories."""
    a1_map = {r["clip_id"]: r["labels"] for r in annotations if r["annotator_id"] == annotator_1}
    a2_map = {r["clip_id"]: r["labels"] for r in annotations if r["annotator_id"] == annotator_2}

    common_clips = sorted(set(a1_map.keys()) & set(a2_map.keys()))
    if not common_clips:
        return AgreementReport(
            annotator_1=annotator_1,
            annotator_2=annotator_2,
            num_clips=0,
            mean_kappa=0.0,
            per_error=[],
            overall_quality="INSUFFICIENT_COMMON_CLIPS",
        )

    error_keys = sorted(
        list(set().union(*[a1_map[c].keys() for c in common_clips]))
    )
    metrics: List[KappaMetric] = []
    kappas: List[float] = []

    for err in error_keys:
        y1 = [a1_map[c].get(err, 0) for c in common_clips]
        y2 = [a2_map[c].get(err, 0) for c in common_clips]

        # Calculate Cohen's Kappa
        if len(set(y1 + y2)) <= 1:
            # Perfect agreement on single class
            kappa = 1.0
            obs_agree = 1.0
        else:
            kappa = float(cohen_kappa_score(y1, y2))
            obs_agree = float(np.mean(np.array(y1) == np.array(y2)))

        if kappa >= 0.75:
            status = "HIGH_AGREEMENT"
        elif kappa >= 0.60:
            status = "MODERATE_AGREEMENT"
        else:
            status = "LOW_AGREEMENT"

        metrics.append(
            KappaMetric(
                error_id=err,
                kappa=round(kappa, 3),
                observed_agreement=round(obs_agree, 3),
                status=status,
            )
        )
        kappas.append(kappa)

    mean_k = float(np.mean(kappas)) if kappas else 0.0
    overall = "APPROVED" if mean_k >= 0.70 else "NEEDS_RECONCILIATION"

    return AgreementReport(
        annotator_1=annotator_1,
        annotator_2=annotator_2,
        num_clips=len(common_clips),
        mean_kappa=round(mean_k, 3),
        per_error=metrics,
        overall_quality=overall,
    )
