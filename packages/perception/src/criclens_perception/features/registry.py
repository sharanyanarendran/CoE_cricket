"""Auto-discovering registry for biomechanical feature extractors."""

import importlib
import logging
from pathlib import Path
import pkgutil
from typing import Dict, List, Type

from criclens_contracts.models import (
    CanonicalSequence,
    CaptureMetadata,
    FeatureBundle,
    FeatureValue,
    PhaseSegmentation,
)
from criclens_perception.features.base import BaseFeatureExtractor

logger = logging.getLogger(__name__)

_FEATURE_REGISTRY: Dict[str, Type[BaseFeatureExtractor]] = {}
_DISCOVERED = False


def register_feature(feature_cls: Type[BaseFeatureExtractor]) -> None:
    """Registers a feature extractor class."""
    _FEATURE_REGISTRY[feature_cls.feature_id] = feature_cls
    logger.debug("Registered biomechanical feature: %s", feature_cls.feature_id)


def _discover_features() -> None:
    global _DISCOVERED
    if _DISCOVERED:
        return

    package_dir = Path(__file__).parent
    prefix = f"{__package__}."

    for _, module_name, _ in pkgutil.iter_modules([str(package_dir)], prefix):
        if not module_name.endswith((".base", ".registry")):
            try:
                importlib.import_module(module_name)
            except Exception as e:
                logger.warning("Could not auto-import feature module %s: %s", module_name, e)

    _DISCOVERED = True


def get_feature_extractor(feature_id: str) -> BaseFeatureExtractor:
    """Retrieve an instantiated feature extractor by ID."""
    _discover_features()
    if feature_id not in _FEATURE_REGISTRY:
        raise KeyError(
            f"Feature extractor '{feature_id}' not found. Available: {list(_FEATURE_REGISTRY.keys())}"
        )
    return _FEATURE_REGISTRY[feature_id]()


def list_features() -> List[str]:
    """List all auto-discovered feature IDs."""
    _discover_features()
    return sorted(_FEATURE_REGISTRY.keys())


def extract_all_features(
    sequence: CanonicalSequence,
    segmentation: PhaseSegmentation,
    metadata: CaptureMetadata,
) -> FeatureBundle:
    """Extracts all registered biomechanical features and packages them into a FeatureBundle."""
    _discover_features()
    features: Dict[str, FeatureValue] = {}

    for fid, extractor_cls in sorted(_FEATURE_REGISTRY.items()):
        extractor = extractor_cls()
        try:
            val = extractor.extract(sequence, segmentation)
            features[fid] = val
        except Exception as e:
            logger.error("Error extracting feature %s: %s", fid, e)
            features[fid] = FeatureValue(
                feature_id=fid,
                value=0.0,
                valid=False,
                confidence=0.0,
                phase=extractor.phase,
                units=extractor.units,
                description=f"Extraction failure: {e}",
            )

    return FeatureBundle(
        features=features,
        metadata=metadata,
        phase_segmentation=segmentation,
    )
