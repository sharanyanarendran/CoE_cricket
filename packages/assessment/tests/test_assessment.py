"""Unit and integration tests for criclens_assessment."""

import numpy as np
import pytest

from criclens_assessment.calibration import ConfidenceCalibrator
from criclens_assessment.evaluation import (
    compute_bootstrap_ci,
    compute_metrics,
    evaluate_stratified_by_subgroups,
)
from criclens_assessment.feedback import FORBIDDEN_TERMS, FeedbackGenerator
from criclens_assessment.models.registry import get_model, list_models
from criclens_assessment.rules_engine import RulesEngine
from criclens_assessment.service import AssessmentPipeline
from criclens_assessment.training import train_error_classifier_grouped_cv
from criclens_contracts.models import (
    AssessmentError,
    CaptureMetadata,
    FeatureBundle,
    FeatureValue,
    PhaseInterval,
    PhaseSegmentation,
)


def _mock_bundle(
    front_knee: float = 120.0,
    head_offset: float = 0.02,
    foot_angle: float = 55.0,
    trunk_lean: float = 5.0,
    conf: float = 0.90,
) -> FeatureBundle:
    p = PhaseInterval(phase="impact", start_frame=35, end_frame=40, confidence=conf)
    seg = PhaseSegmentation(
        stance=p, backlift=p, stride=p, impact=p, follow_through=p, overall_confidence=conf
    )
    features = {
        "front_knee_flexion": FeatureValue(
            feature_id="front_knee_flexion",
            value=front_knee,
            valid=True,
            confidence=conf,
            phase="impact",
        ),
        "head_over_front_knee_offset_norm": FeatureValue(
            feature_id="head_over_front_knee_offset_norm",
            value=head_offset,
            valid=True,
            confidence=conf,
            phase="impact",
        ),
        "front_foot_alignment_angle": FeatureValue(
            feature_id="front_foot_alignment_angle",
            value=foot_angle,
            valid=True,
            confidence=conf,
            phase="impact",
        ),
        "lead_elbow_angle": FeatureValue(
            feature_id="lead_elbow_angle",
            value=85.0,
            valid=True,
            confidence=conf,
            phase="impact",
        ),
        "trunk_lean": FeatureValue(
            feature_id="trunk_lean",
            value=trunk_lean,
            valid=True,
            confidence=conf,
            phase="follow_through",
        ),
        "stride_length_over_leg_length": FeatureValue(
            feature_id="stride_length_over_leg_length",
            value=0.85,
            valid=True,
            confidence=conf,
            phase="stride",
        ),
        "wrist_speed_peak": FeatureValue(
            feature_id="wrist_speed_peak",
            value=4.5,
            valid=True,
            confidence=conf,
            phase="backlift",
        ),
    }
    return FeatureBundle(features=features, metadata=CaptureMetadata(), phase_segmentation=seg)


def test_rules_engine_loads_specs() -> None:
    engine = RulesEngine()
    assert len(engine.rules) == 4
    assert "head_not_over_front_knee" in engine.rules
    assert "insufficient_front_knee_flexion" in engine.rules
    assert "front_foot_misaligned" in engine.rules
    assert "poor_balance_follow_through" in engine.rules


def test_model_registry() -> None:
    models = list_models()
    assert "rules_baseline" in models
    assert "xgboost" in models

    xgb_model = get_model("xgboost")
    bundle = _mock_bundle()
    probs = xgb_model.predict_proba(bundle)
    assert len(probs) >= 4
    for p in probs.values():
        assert 0.0 <= p <= 1.0


def test_calibration_and_abstention() -> None:
    calibrator = ConfidenceCalibrator(min_feature_confidence=0.60)
    bundle_low_conf = _mock_bundle(conf=0.30)
    engine = RulesEngine()
    rule = engine.rules["head_not_over_front_knee"]
    raw_err = engine.evaluate_rule(rule, bundle_low_conf)

    calibrated = calibrator.calibrate_and_decide(raw_err, bundle_low_conf, model_prob=0.85)
    assert calibrated.abstained is True
    assert "confidence" in calibrated.abstain_reason.lower()


def test_ethics_forbidden_terms() -> None:
    fg = FeedbackGenerator()
    violating_text = "There is an injury risk and serious pathology to your knee."
    sanitized = fg._sanitize_text(violating_text)
    for term in FORBIDDEN_TERMS:
        assert term not in sanitized.lower()


def test_grouped_cv_training() -> None:
    X = np.random.randn(30, 7)
    y = np.random.randint(0, 2, 30)
    # 5 distinct player IDs
    player_groups = np.array([f"player_{i % 5}" for i in range(30)])

    model, metrics, oof = train_error_classifier_grouped_cv(
        X, y, player_groups, n_splits=3, random_state=42
    )
    assert "mean_cv_accuracy" in metrics
    assert len(oof) == 30


def test_evaluation_metrics_and_bootstrapping() -> None:
    y_true = np.array([1, 0, 1, 1, 0, 0, 1, 0, 1, 0])
    y_pred = np.array([1, 0, 1, 0, 0, 0, 1, 0, 1, 1])

    m = compute_metrics(y_true, y_pred)
    assert "precision" in m
    assert "f1" in m
    assert m["confusion_matrix"]["tp"] >= 1

    ci = compute_bootstrap_ci(y_true, y_pred, n_bootstraps=100)
    assert ci[0] <= ci[1]

    heights = np.array([160, 170, 185, 175, 162, 190, 178, 168, 182, 172])
    ages = np.array(["u15", "senior", "senior", "u19", "u15", "senior", "u19", "u15", "senior", "u19"])
    strat = evaluate_stratified_by_subgroups(y_true, y_pred, heights, ages)
    assert "short (<165cm)" in strat["height_bins"]
    assert "u15" in strat["age_bands"]


def test_assessment_pipeline_e2e() -> None:
    pipeline = AssessmentPipeline(model_name="xgboost")
    bundle = _mock_bundle(front_knee=158.0, head_offset=0.25)
    meta = CaptureMetadata(height_cm=180.0, age_band="senior")

    res, report = pipeline.assess(bundle, meta)
    assert len(res.errors) == 4
    assert res.overall_score >= 0.0
    assert report.app_name == "CricLens"
    assert len(report.items) == 4
