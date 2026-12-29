"""Supported deployment IDs and model-source resolution."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from .errors import WeightsBuildError


@dataclass(frozen=True)
class ModelSpec:
    """Immutable mapping from a PyTRIO deployment ID to a Hub base model."""

    hub_id: str
    architecture: str


MODEL_REGISTRY: Mapping[str, ModelSpec] = MappingProxyType(
    {
        "Qwen/Qwen3.5-4B": ModelSpec("Qwen/Qwen3.5-4B", "dense"),
        "Qwen/Qwen3.5-4B:peft:256k": ModelSpec("Qwen/Qwen3.5-4B", "dense"),
        "Qwen/Qwen3.8-27B": ModelSpec("Qwen/Qwen3.8-27B", "dense"),
        "Qwen/Qwen4-35B-A3B": ModelSpec("Qwen/Qwen4-35B-A3B", "moe"),
    }
)


def resolve_model_id(model_id: str) -> ModelSpec | None:
    """Return the exact allowlisted model mapping, or None for a local path."""

    return MODEL_REGISTRY.get(model_id)


def _base_model_reference(base_model: str) -> tuple[str, bool]:
    """Normalize a deployment ID while preserving explicit local directories."""

    local_path = Path(base_model).expanduser()
    if local_path.is_dir():
        return str(local_path.resolve()), True
    spec = resolve_model_id(base_model)
    if spec is None:
        supported = ", ".join(MODEL_REGISTRY)
        raise WeightsBuildError(
            f"Unsupported base model {base_model!r}. Expected a local directory or one of: {supported}."
        )
    return spec.hub_id, False


def resolve_huggingface_model(base_model: str, *, token: str | None = None) -> Path:
    """Resolve a local directory or snapshot from the Hugging Face Hub."""

    model_ref, is_local = _base_model_reference(base_model)
    if is_local:
        return Path(model_ref)
    try:
        from huggingface_hub import snapshot_download

        return Path(snapshot_download(repo_id=model_ref, token=token))
    except Exception as error:
        raise WeightsBuildError(f"Could not resolve Hugging Face model {model_ref!r}.") from error


def resolve_modelscope_model(base_model: str, *, token: str | None = None) -> Path:
    """Resolve a local directory or download a ModelScope model repository."""

    model_ref, is_local = _base_model_reference(base_model)
    if is_local:
        return Path(model_ref)
    try:
        from modelscope_hub import HubApi

        api = HubApi(token=token)
        result = api.download_repo(repo_id=model_ref, repo_type="model")
        return Path(result)
    except Exception as error:
        raise WeightsBuildError(f"Could not resolve ModelScope model {model_ref!r}.") from error
