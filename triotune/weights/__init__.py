"""Public entry point for downloading and preparing trained model weights.

The package exposes the complete planned API from one namespace while loading
each implementation module only when its symbol is first requested. This
keeps ``import triotune.weights`` and API discovery independent of optional
model-building dependencies such as PyTorch and Transformers.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

from .errors import (
    WeightsArtifactError,
    WeightsBuildError,
    WeightsDownloadError,
    WeightsError,
    WeightsPublishError,
)

# Keep this map as the single public-symbol registry. Later implementation
# steps can fill in each module without changing the public import paths.
_LAZY_EXPORTS = {
    "download": ("._download", "download"),
    "build_hf_model": ("._merge", "build_hf_model"),
    "build_ms_model": ("._merge", "build_ms_model"),
    "build_lora_adapter": ("._adapter", "build_lora_adapter"),
    "publish_to_hf_hub": ("._publish", "publish_to_hf_hub"),
    "publish_to_ms_hub": ("._publish", "publish_to_ms_hub"),
    "ModelCardConfig": ("._model_card", "ModelCardConfig"),
    "generate_model_card": ("._model_card", "generate_model_card"),
}

__all__ = [
    "ModelCardConfig",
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
