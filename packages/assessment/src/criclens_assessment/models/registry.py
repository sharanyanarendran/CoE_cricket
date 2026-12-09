"""Auto-discovering registry for assessment models."""

import importlib
import logging
from pathlib import Path
import pkgutil
from typing import Dict, List, Type

from criclens_assessment.models.base import BaseAssessmentModel

logger = logging.getLogger(__name__)

_MODEL_REGISTRY: Dict[str, Type[BaseAssessmentModel]] = {}
_DISCOVERED = False


def register_model(model_cls: Type[BaseAssessmentModel]) -> None:
    """Registers an assessment model class."""
    _MODEL_REGISTRY[model_cls.model_id] = model_cls
    logger.debug("Registered assessment model: %s", model_cls.model_id)


def _discover_models() -> None:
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
                logger.warning("Could not auto-import model module %s: %s", module_name, e)

    _DISCOVERED = True


def get_model(model_id: str) -> BaseAssessmentModel:
    """Retrieve and instantiate a model by identifier."""
    _discover_models()
    if model_id not in _MODEL_REGISTRY:
        available = list(_MODEL_REGISTRY.keys())
        raise KeyError(
            f"Assessment model '{model_id}' not found. Available models: {available}"
        )
    return _MODEL_REGISTRY[model_id]()


def list_models() -> List[str]:
    """List all auto-discovered model IDs."""
    _discover_models()
    return sorted(_MODEL_REGISTRY.keys())
