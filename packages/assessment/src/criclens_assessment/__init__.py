"""criclens_assessment - Rules engine, models, calibration, and feedback generation."""

from criclens_assessment.calibration import ConfidenceCalibrator
from criclens_assessment.evaluation import compute_bootstrap_ci, compute_metrics
from criclens_assessment.feedback import FeedbackGenerator
from criclens_assessment.rules_engine import RulesEngine
from criclens_assessment.service import AssessmentPipeline
from criclens_assessment.training import train_error_classifier_grouped_cv

__all__ = [
    "AssessmentPipeline",
    "RulesEngine",
    "ConfidenceCalibrator",
    "FeedbackGenerator",
    "train_error_classifier_grouped_cv",
    "compute_metrics",
    "compute_bootstrap_ci",
]
