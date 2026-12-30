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


def resolve_huggingface_model(
    base_model: str, *, token: str | None = None, config_only: bool = False,
) -> Path:
    """Resolve a local directory or snapshot from the Hugging Face Hub."""

    model_ref, is_local = _base_model_reference(base_model)
    if is_local:
        return Path(model_ref)
    try:
        if config_only:
            # Adapter export needs the architecture config, never the base
            # weight shards. In particular, avoid downloading a full MoE.
            from huggingface_hub import hf_hub_download

            return Path(hf_hub_download(repo_id=model_ref, filename="config.json", token=token)).parent
        from huggingface_hub import snapshot_download
        from huggingface_hub.utils import tqdm

        snapshot_bars: list[tqdm] = []

        class SnapshotProgress(tqdm):
            """Show byte counters once a snapshot transfer does actual work."""

            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                snapshot_bars.append(self)

            def display(self, msg=None, pos=None):
                # Cache hits can create byte bars without moving any data.
                # Keep the file-count bar and show byte bars as soon as they advance.
                if self.unit == "B" and self.n == 0:
                    return False
                return super().display(msg=msg, pos=pos)

            def close(self):
                if getattr(self, "disable", True):
                    return
                if getattr(self, "unit", None) == "B" and getattr(self, "n", 0) == 0:
                    # An undisplayed bar has no terminal line to leave behind.
                    self.leave = False
                elif getattr(self, "leave", False) and getattr(self, "pos", 0):
                    # tqdm prints the final state on the first row. Clear the
                    # previous row first so the next status message has a clean line.
                    self.clear()
                super().close()

        try:
            return Path(snapshot_download(repo_id=model_ref, token=token, tqdm_class=SnapshotProgress))
        finally:
            # Close the SDK's aggregate counters before the local merge bar
            # starts, even when an empty counter was never displayed.
            for bar in reversed(snapshot_bars):
                bar.close()
            snapshot_bars.clear()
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
