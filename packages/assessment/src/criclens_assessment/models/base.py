"""Base interface for assessment error models."""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional
import numpy as np

from criclens_contracts.models import FeatureBundle


class BaseAssessmentModel(ABC):
    """Abstract base class for cover drive error detection models."""

    model_id: str
    name: str

    @abstractmethod
    def predict_proba(self, bundle: FeatureBundle) -> Dict[str, float]:
        """Predicts probability of fault presence for each error ID.

        Returns:
            Dict mapping error_id to float probability [0.0, 1.0].
        """
        pass
