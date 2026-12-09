"""Explainable plain-language coaching feedback generator for CricLens."""

from datetime import datetime, timezone
import logging
from typing import Dict, List, Optional

from criclens_assessment.rules_engine import RuleDefinition
from criclens_contracts.constants import APP_NAME, DEFAULT_SHOT_NAME
from criclens_contracts.models import (
    AssessmentError,
    AssessmentResult,
    CaptureMetadata,
    FeatureBundle,
    FeedbackItem,
    FeedbackReport,
    Severity,
)

logger = logging.getLogger(__name__)

# Mandatory non-medical ethics audit list
FORBIDDEN_TERMS = [
    "injury",
    "tear",
    "damage",
    "pathology",
    "strain",
    "risk of harm",
    "medical",
    "clinical",
    "doctor",
    "diagnosis",
]


class FeedbackGenerator:
    """Produces explainable, non-medical coaching feedback with measured values and coaching cues."""

    def __init__(self, rules_dict: Optional[Dict[str, RuleDefinition]] = None) -> None:
        self.rules_dict = rules_dict or {}

    def _sanitize_text(self, text: str) -> str:
        """Enforces ethics policy: verify no injury risk or medical claims appear in generated feedback."""
        lower = text.lower()
        for term in FORBIDDEN_TERMS:
            if term in lower:
                logger.error("ETHICS VIOLATION: Forbidden term '%s' detected in feedback text!", term)
                text = text.replace(term, "[technical biomechanics cue]")
        return text

    def generate_item(
        self, error: AssessmentError, rule: Optional[RuleDefinition]
    ) -> FeedbackItem:
        """Constructs an individual FeedbackItem card for a fault evaluation."""
        measured_val = None
        if error.supporting_feature_ids:
            primary_fid = error.supporting_feature_ids[0]
            measured_val = error.measured_values.get(primary_fid)

        severity: Severity = "medium"
        coaching_cue = "Maintain balance and follow the coaching rubric."
        template = "Your technique was evaluated for {name}."

        if rule:
            severity = (
                rule.severity if rule.severity in ["low", "medium", "high"] else "medium"
            )  # type: ignore[assignment]
            coaching_cue = rule.coaching_cue or coaching_cue
            template = rule.feedback_template or template

        if error.abstained:
            feedback_str = (
                f"Evaluation for '{error.name}' was abstained. "
                f"Reason: {error.abstain_reason or 'Low tracking confidence'}. "
                "Ensure steady camera placement at 90° perpendicular side-on."
            )
        elif error.detected:
            try:
                val = measured_val if measured_val is not None else 0.0
                feedback_str = template.format(measured_value=val, name=error.name)
            except Exception:
                feedback_str = f"Fault detected: {error.name} during {error.phase} phase."
        else:
            val_str = f" ({measured_val:.1f})" if measured_val is not None else ""
            feedback_str = f"Clean execution: excellent {error.name.lower()}{val_str} during {error.phase} phase."

        feedback_str = self._sanitize_text(feedback_str)
        coaching_cue = self._sanitize_text(coaching_cue)

        return FeedbackItem(
            error_id=error.error_id,
            phase=error.phase,
            title=error.name,
            feedback=feedback_str,
            coaching_cue=coaching_cue,
            measured_value=measured_val,
            target_threshold=error.threshold_description,
            severity=severity,
            abstained=error.abstained,
            detected=error.detected,
        )

    def generate_report(
        self,
        assessment_result: AssessmentResult,
        bundle: FeatureBundle,
        metadata: CaptureMetadata,
    ) -> FeedbackReport:
        """Generates the full FeedbackReport across all evaluated errors."""
        items: List[FeedbackItem] = []
        detected_count = 0
        abstained_count = 0

        for err in assessment_result.errors:
            rule = self.rules_dict.get(err.error_id)
            item = self.generate_item(err, rule)
            items.append(item)
            if item.detected:
                detected_count += 1
            if item.abstained:
                abstained_count += 1

        total = len(items)
        if abstained_count == total:
            overall_rating = "Inconclusive (Abstained)"
            summary = "Video quality or tracking confidence was insufficient to grade stroke reliably."
        elif detected_count == 0:
            overall_rating = "Excellent (Mastery)"
            summary = "Outstanding front foot cover drive mechanics. Stable base, clean head position, and balanced follow-through."
        elif detected_count == 1:
            overall_rating = "Proficient"
            summary = "Solid front foot cover drive with one primary technical refinement identified."
        elif detected_count == 2:
            overall_rating = "Developing"
            summary = "Good core foundation. Addressing head alignment and knee flexion will significantly enhance stroke power."
        else:
            overall_rating = "Needs Technical Refinement"
            summary = "Multiple fundamental mechanical adjustments recommended. Focus on the core coaching drills listed below."

        summary = self._sanitize_text(summary)

        # Average confidence score across errors
        confs = [e.confidence for e in assessment_result.errors if not e.abstained]
        avg_conf = sum(confs) / len(confs) if confs else 0.50

        # Raw metrics for UI rendering
        raw_metrics = {k: v.value for k, v in bundle.features.items() if v.valid}

        return FeedbackReport(
            app_name=APP_NAME,
            shot_name=DEFAULT_SHOT_NAME,
            player_summary=summary,
            items=items,
            overall_rating=overall_rating,
            confidence_score=round(avg_conf, 3),
            generated_at=datetime.now(timezone.utc).isoformat(),
            raw_metrics=raw_metrics,
        )
