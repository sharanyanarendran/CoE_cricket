"""Base interface for biomechanical feature extractors."""

from abc import ABC, abstractmethod

from criclens_contracts.models import (
    CanonicalSequence,
    FeatureValue,
    PhaseName,
    PhaseSegmentation,
)


class BaseFeatureExtractor(ABC):
    """Abstract base class for individual biomechanical feature extractors."""

    feature_id: str
    phase: PhaseName
    units: str
    description: str

    @abstractmethod
    def extract(
        self, sequence: CanonicalSequence, segmentation: PhaseSegmentation
    ) -> FeatureValue:
        """Extracts the feature value from canonical pose sequence and phase segmentation."""
        pass
