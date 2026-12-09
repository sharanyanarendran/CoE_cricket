"""Auto-discovering registry for pose estimation backends."""

import importlib
import logging
from pathlib import Path
import pkgutil
from typing import Dict, List, Type

from criclens_perception.backends.base import BasePoseBackend

logger = logging.getLogger(__name__)

_BACKEND_REGISTRY: Dict[str, Type[BasePoseBackend]] = {}
_DISCOVERED = False


def register_backend(name: str, backend_cls: Type[BasePoseBackend]) -> None:
    """Register a pose backend class."""
    _BACKEND_REGISTRY[name] = backend_cls
    logger.debug("Registered pose backend: %s", name)


def _discover_backends() -> None:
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
                logger.warning("Could not auto-import backend module %s: %s", module_name, e)

    _DISCOVERED = True


def get_backend(name: str) -> BasePoseBackend:
    """Retrieve and instantiate a registered backend by name."""
    _discover_backends()
    if name not in _BACKEND_REGISTRY:
        available = list(_BACKEND_REGISTRY.keys())
        raise KeyError(
            f"Pose backend '{name}' not found. Available backends: {available}"
        )
    return _BACKEND_REGISTRY[name]()


def list_backends() -> List[str]:
    """List all auto-discovered pose backend names."""
    _discover_backends()
    return sorted(_BACKEND_REGISTRY.keys())
