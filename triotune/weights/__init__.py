"""Public entry point for downloading and preparing trained model weights.

The package collects the public API in one namespace. Model and Hub
dependencies are imported only when an operation needs them.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

from .download import download
from .errors import (
    WeightsArtifactError,
    WeightsBuildError,
    WeightsDownloadError,
    WeightsError,
    WeightsPublishError,
)
from .release import ReleaseResult, release

# Bind download and release above because the matching submodule names would
# otherwise replace the package functions when the submodules are imported.
_LAZY_EXPORTS = {
    "build_hf_model": (".merge", "build_hf_model"),
    "build_ms_model": (".merge", "build_ms_model"),
    "build_lora_adapter": (".adapter", "build_lora_adapter"),
    "publish_to_hf_hub": (".publish", "publish_to_hf_hub"),
    "publish_to_ms_hub": (".publish", "publish_to_ms_hub"),
    "ModelCardConfig": (".model_card", "ModelCardConfig"),
    "generate_model_card": (".model_card", "generate_model_card"),
}

__all__ = [
    "ModelCardConfig",
    "ReleaseResult",
    "WeightsArtifactError",
    "WeightsBuildError",
    "WeightsDownloadError",
    "WeightsError",
    "WeightsPublishError",
    "build_hf_model",
    "build_lora_adapter",
    "build_ms_model",
    "download",
    "generate_model_card",
    "publish_to_hf_hub",
    "publish_to_ms_hub",
    "release",
]


def __getattr__(name: str) -> Any:
    """Import a public implementation only when a caller requests it."""

    try:
        module_name, symbol_name = _LAZY_EXPORTS[name]
    except KeyError as error:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from error

    module = import_module(module_name, __name__)
    value = getattr(module, symbol_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Include lazy public symbols in interactive and IDE discovery."""

    return sorted(set(globals()) | set(__all__))
