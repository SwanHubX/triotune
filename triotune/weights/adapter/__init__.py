"""Export PyTRIO adapters and dispatch model-specific PEFT conversions."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

from ..artifacts import commit_output, temporary_output, validate_adapter_directory
from ..errors import WeightsBuildError, _UnsupportedAdapterLayout
from ..models import resolve_huggingface_model, resolve_model_id
from . import qwen4_moe

_ADAPTER_CONVERTERS = {"qwen4_moe": qwen4_moe}


def _validate_peft_tensor_keys(weight_path: Path) -> tuple[set[str], bool]:
    """Validate paired LoRA keys and report three-dimensional factors."""

    try:
        from safetensors import safe_open

        with safe_open(str(weight_path), framework="pt", device="cpu") as file:
            keys = set(file.keys())
            has_expert_factors = any(len(file.get_slice(key).get_shape()) == 3 for key in keys)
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
    return set(groups), has_expert_factors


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
        base_dir = resolve_huggingface_model(base_model, config_only=True)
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
        converter = _ADAPTER_CONVERTERS.get(base_config["model_type"])
        modules, has_expert_factors = _validate_peft_tensor_keys(adapter_weights)
        # Raw expert names can also reveal malformed two-dimensional factors.
        needs_expert_conversion = has_expert_factors or any(
            candidate.is_expert_module(module)
            for candidate in _ADAPTER_CONVERTERS.values()
            for module in modules
        )
        if needs_expert_conversion and converter is None:
            raise _UnsupportedAdapterLayout(
                f"No PEFT expert adapter converter for model_type {base_config['model_type']!r}."
            )

        staging, destination = temporary_output(output_path)
        try:
            readme = adapter_root / "README.md"
            if readme.is_file():
                shutil.copy2(readme, staging / readme.name)
            staged_weights = staging / adapter_weights.name
            if needs_expert_conversion:
                from safetensors.torch import save_file

                from ..merge import _adapter_pairs, _load_adapter_tensors

                try:
                    pairs = _adapter_pairs(_load_adapter_tensors(adapter_weights))
                    tensors, normalized_config = converter.convert_expert_adapter(pairs, adapter_config, base_config)
                except WeightsBuildError as error:
                    raise _UnsupportedAdapterLayout(
                        f"Cannot export this PyTRIO {base_config['model_type']} adapter to PEFT. {error}"
                    ) from None
                save_file(tensors, str(staged_weights))
            else:
                shutil.copy2(adapter_weights, staged_weights)
                normalized_config = dict(adapter_config)
                if converter is not None:
                    converter.normalize_copy_config(normalized_config)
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
