"""Conversion of downloaded PyTRIO adapters to the standard PEFT layout."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

from .artifacts import commit_output, temporary_output, validate_adapter_directory
from .models import resolve_huggingface_model, resolve_model_id
from .errors import WeightsBuildError


def _validate_peft_tensor_keys(weight_path: Path) -> None:
    """Require complete LoRA A/B pairs and avoid unsafe pickle-based weights."""

    try:
        from safetensors import safe_open

        with safe_open(str(weight_path), framework="pt", device="cpu") as file:
            keys = set(file.keys())
    except Exception as error:
        raise WeightsBuildError(f"Could not inspect adapter weights {weight_path}.") from error
    groups: dict[str, set[str]] = {}
    for key in keys:
        marker = ".lora_A."
        side = "A"
        if marker not in key:
            marker = ".lora_B."
            side = "B"
        if marker not in key:
            raise WeightsBuildError(f"Unrecognized adapter tensor key {key!r}.")
        module, suffix = key.split(marker, 1)
        if suffix not in {"weight", "default.weight"}:
            raise WeightsBuildError(f"Unsupported PEFT tensor key {key!r}.")
        groups.setdefault(module, set()).add(side)
    if not groups or any(sides != {"A", "B"} for sides in groups.values()):
        raise WeightsBuildError("Adapter weights must contain complete LoRA A/B pairs.")


def build_lora_adapter(
    *,
    base_model: str,
    adapter_path: str | os.PathLike[str],
    output_path: str | os.PathLike[str],
    trust_remote_code: bool = False,
) -> Path:
    """Validate and copy a PyTRIO adapter into a portable PEFT directory."""

    del trust_remote_code  # Resolving a config snapshot does not execute model code.
    try:
        base_dir = resolve_huggingface_model(base_model)
        try:
            base_config = json.loads((base_dir / "config.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise WeightsBuildError(f"Base model config is invalid: {base_dir / 'config.json'}") from error
        adapter_root, adapter_config, adapter_weights = validate_adapter_directory(adapter_path)
        spec = resolve_model_id(base_model)
        canonical_base_model = spec.hub_id if spec is not None else base_model
        configured_base = adapter_config.get("base_model_name_or_path")
        if configured_base and configured_base not in {base_model, canonical_base_model}:
            raise WeightsBuildError(
                f"Adapter base model {configured_base!r} does not match {base_model!r}."
            )
        if not isinstance(base_config, dict) or not base_config.get("model_type"):
            raise WeightsBuildError("Base model config must define model_type for adapter validation.")
        _validate_peft_tensor_keys(adapter_weights)

        staging, destination = temporary_output(output_path)
        try:
            for item in adapter_root.iterdir():
                if item.is_file() and item.name in {
                    "adapter_config.json", "adapter_model.safetensors", "README.md"
                }:
                    shutil.copy2(item, staging / item.name)
            normalized_config = dict(adapter_config)
            normalized_config["base_model_name_or_path"] = canonical_base_model
            (staging / "adapter_config.json").write_text(
                json.dumps(normalized_config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            return commit_output(staging, destination)
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            raise
    except WeightsBuildError:
        raise
    except Exception as error:
        raise WeightsBuildError(f"Could not build PEFT adapter at {output_path}.") from error
