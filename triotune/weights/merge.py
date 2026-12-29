"""LoRA merge operations for the supported PEFT safetensors format."""

from __future__ import annotations

import json
import os
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Literal

from tqdm import tqdm

from .artifacts import (
    commit_output,
    copy_model_sidecars,
    temporary_output,
    validate_adapter_directory,
    validate_model_directory,
)
from .models import resolve_huggingface_model, resolve_modelscope_model
from .errors import WeightsBuildError

MergeStrategy = Literal["auto", "shard", "full"]
_DTYPES = {"bfloat16": "torch.bfloat16", "float16": "torch.float16", "float32": "torch.float32"}


# ------------------------------------------------------------------
# PEFT tensor validation and base-parameter name resolution
# ------------------------------------------------------------------

def _load_adapter_tensors(weight_path: Path):
    """Read adapter tensors through safetensors, which does not execute pickle."""

    try:
        from safetensors.torch import load_file

        return load_file(str(weight_path), device="cpu")
    except Exception as error:
        raise WeightsBuildError(f"Could not read adapter weights {weight_path}.") from error


def _adapter_pairs(adapter_tensors):
    """Group PEFT A/B tensors and reject keys outside the supported contract."""

    grouped = defaultdict(dict)
    for key, tensor in adapter_tensors.items():
        marker = ".lora_A."
        side = "A"
        if marker not in key:
            marker = ".lora_B."
            side = "B"
        if marker not in key:
            raise WeightsBuildError(f"Unrecognized adapter tensor key {key!r}.")
        module, suffix = key.split(marker, 1)
        if suffix not in {"weight", "default.weight"}:
            raise WeightsBuildError(f"Unsupported LoRA tensor key {key!r}.")
        grouped[module][side] = tensor
    if not grouped or any(set(pair) != {"A", "B"} for pair in grouped.values()):
        raise WeightsBuildError("Adapter weights must contain matching LoRA A/B tensor pairs.")
    return grouped


def _base_weight_key(module: str, weight_names: set[str]) -> str:
    """Match a standard PEFT module path to its base-model weight name."""

    normalized = _base_module_name(module)
    candidates = (f"{normalized}.weight", f"{module}.weight")
    for candidate in candidates:
        if candidate in weight_names:
            return candidate
    raise WeightsBuildError(f"No base-model tensor matches adapter module {module!r}.")


def _base_module_name(module: str) -> str:
    """Remove the PEFT wrapper prefix while preserving the model's own path."""

    for prefix in ("base_model.model.", "base_model."):
        if module.startswith(prefix):
            return module[len(prefix):]
    return module


# ------------------------------------------------------------------
# Memory-bounded shard merge and full Transformers merge
# ------------------------------------------------------------------

def _merge_shards(
    base_dir: Path, adapter_path: Path, output_dir: Path, dtype: str, *, show_progress: bool
) -> None:
    """Merge each base shard with paired LoRA tensors and save safe shards."""

    try:
        import torch
        from safetensors import safe_open
        from safetensors.torch import load_file, save_file
    except ImportError as error:
        raise WeightsBuildError(
            "Model merging requires the weights extra with PyTorch and safetensors."
        ) from error

    adapter_root, adapter_config, adapter_weights_path = validate_adapter_directory(adapter_path)
    del adapter_root
    adapter_tensors = _load_adapter_tensors(adapter_weights_path)
    pairs = _adapter_pairs(adapter_tensors)
    rank = adapter_config.get("r")
    alpha = adapter_config.get("lora_alpha", rank)
    if not isinstance(rank, int) or rank <= 0 or not isinstance(alpha, (int, float)):
        raise WeightsBuildError("Adapter config must define a positive integer r and numeric lora_alpha.")
    scaling = float(alpha) / rank

    index_path = base_dir / "model.safetensors.index.json"
    index = None
    if index_path.is_file():
        try:
            index = json.loads(index_path.read_text(encoding="utf-8"))
            shard_names = sorted(set(index["weight_map"].values()))
        except (OSError, KeyError, TypeError, json.JSONDecodeError) as error:
            raise WeightsBuildError(f"Base model weight index is invalid: {index_path}") from error
        if any(Path(name).name != name or name in {".", ".."} for name in shard_names):
            raise WeightsBuildError("Base model weight index contains an unsafe shard path.")
    else:
        shard_names = [path.name for path in sorted(base_dir.glob("model*.safetensors"))]
    if not shard_names:
        raise WeightsBuildError(f"No safetensors shards were found in {base_dir}.")

    module_to_weight = {}
    with safe_open(str(base_dir / shard_names[0]), framework="pt", device="cpu") as first_shard:
        all_weight_names = set(first_shard.keys())
    for shard_name in shard_names[1:]:
        with safe_open(str(base_dir / shard_name), framework="pt", device="cpu") as shard:
            all_weight_names.update(shard.keys())

    # Qwen3.5's tied checkpoint stores the shared tensor under embed_tokens.
    # A LoRA update to lm_head changes only the output projection. Materialize
    # a separate output tensor and disable tying so Transformers preserves it.
    head_key = "lm_head.weight"
    head_source = head_key
    output_config = output_dir / "config.json"
    config = json.loads(output_config.read_text(encoding="utf-8"))
    if (
        any(_base_module_name(module) == "lm_head" for module in pairs)
        and head_key not in all_weight_names
        and config.get("model_type") == "qwen3_5"
        and config.get("tie_word_embeddings") is True
        and "model.language_model.embed_tokens.weight" in all_weight_names
    ):
        head_source = "model.language_model.embed_tokens.weight"
        all_weight_names.add(head_key)
        config["tie_word_embeddings"] = False
        if isinstance(config.get("text_config"), dict):
            config["text_config"]["tie_word_embeddings"] = False
        output_config.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    for module in pairs:
        module_to_weight[module] = _base_weight_key(module, all_weight_names)

    output_dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[dtype]
    merged_modules: set[str] = set()
    bytes_written = 0
    # Count a shard only after its local safetensors file has been written.
    with tqdm(
        total=len(shard_names), desc="Merging LoRA shards", unit="shard", disable=not show_progress
    ) as progress:
        for shard_name in shard_names:
            shard_path = base_dir / shard_name
            tensors = load_file(str(shard_path), device="cpu")
            for module, pair in pairs.items():
                weight_name = module_to_weight[module]
                source_name = head_source if weight_name == head_key else weight_name
                if source_name not in tensors:
                    continue
                base_weight = tensors[source_name]
                lora_a, lora_b = pair["A"], pair["B"]
                if lora_a.ndim != 2 or lora_b.ndim != 2 or lora_b.shape[1] != lora_a.shape[0]:
                    raise WeightsBuildError(f"LoRA tensor shapes are invalid for {module!r}.")
                if (lora_b.shape[0], lora_a.shape[1]) != tuple(base_weight.shape):
                    raise WeightsBuildError(
                        f"LoRA delta shape for {module!r} does not match base tensor {weight_name!r}."
                    )
                delta = torch.matmul(lora_b.float(), lora_a.float()) * scaling
                tensors[weight_name] = (base_weight.float() + delta).to(output_dtype)
                if index is not None and source_name != weight_name:
                    index["weight_map"][weight_name] = shard_name
                merged_modules.add(module)
            # Apply the requested dtype to floating-point tensors while retaining
            # integer buffers such as token IDs and quantization metadata as-is.
            for key, tensor in tensors.items():
                if tensor.is_floating_point():
                    tensors[key] = tensor.to(output_dtype)
            saved_shard = output_dir / shard_name
            save_file(tensors, str(saved_shard))
            if show_progress:
                bytes_written += saved_shard.stat().st_size
                progress.set_postfix_str(f"{bytes_written:,} B written", refresh=False)
            progress.update()

    if merged_modules != set(pairs):
        missing = sorted(set(pairs) - merged_modules)
        raise WeightsBuildError(f"Adapter tensors did not match base weights: {missing}.")
    if index is not None:
        # A dtype conversion or a materialized tied weight changes total_size.
        index.get("metadata", {}).pop("total_size", None)
        (output_dir / index_path.name).write_text(
            json.dumps(index, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )


def _merge_full_model(
    base_dir: Path,
    adapter_path: Path,
    output_dir: Path,
    dtype: str,
    trust_remote_code: bool,
    *,
    show_progress: bool,
) -> None:
    """Load through Transformers, apply every LoRA delta, then save safely."""

    try:
        import torch
        from transformers import AutoModel
    except WeightsBuildError:
        raise
    except ImportError as error:
        raise WeightsBuildError(
            "Full model merge requires the weights extra with Transformers and PyTorch."
        ) from error

    adapter_root, adapter_config, adapter_weights_path = validate_adapter_directory(adapter_path)
    del adapter_root
    adapter_tensors = _load_adapter_tensors(adapter_weights_path)
    pairs = _adapter_pairs(adapter_tensors)
    rank = adapter_config.get("r")
    alpha = adapter_config.get("lora_alpha", rank)
    if not isinstance(rank, int) or rank <= 0 or not isinstance(alpha, (int, float)):
        raise WeightsBuildError("Adapter config must define a positive integer r and numeric lora_alpha.")
    scaling = float(alpha) / rank
    torch_dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[dtype]

    try:
        model = AutoModel.from_pretrained(
            str(base_dir), torch_dtype=torch_dtype, trust_remote_code=trust_remote_code
        )
        parameters = dict(model.named_parameters())
        module_to_weight = {
            module: _base_weight_key(module, set(parameters)) for module in pairs
        }
        with (
            torch.no_grad(),
            tqdm(
                pairs.items(), desc="Merging LoRA tensors", unit="pair", disable=not show_progress
            ) as updates,
        ):
            for module, pair in updates:
                parameter = parameters[module_to_weight[module]]
                lora_a, lora_b = pair["A"], pair["B"]
                if lora_a.ndim != 2 or lora_b.ndim != 2 or lora_b.shape[1] != lora_a.shape[0]:
                    raise WeightsBuildError(f"LoRA tensor shapes are invalid for {module!r}.")
                if (lora_b.shape[0], lora_a.shape[1]) != tuple(parameter.shape):
                    raise WeightsBuildError(
                        f"LoRA delta shape for {module!r} does not match its base parameter."
                    )
                delta = torch.matmul(lora_b.float(), lora_a.float()) * scaling
                parameter.copy_((parameter.float() + delta).to(parameter.dtype))
        model.save_pretrained(str(output_dir), safe_serialization=True)
    except WeightsBuildError:
        raise
    except Exception as error:
        raise WeightsBuildError(f"Could not load or save full model from {base_dir}.") from error


# ------------------------------------------------------------------
# Shared public build dispatch
# ------------------------------------------------------------------

def build_merged_model(
    *, base_model: str, adapter_path: str | os.PathLike[str], output_path: str | os.PathLike[str],
    base_source: Literal["huggingface", "modelscope"], dtype: str = "bfloat16",
    trust_remote_code: bool = False, merge_strategy: MergeStrategy = "auto",
    show_progress: bool = False,
) -> Path:
    """Resolve the base, merge validated LoRA tensors, and atomically publish output."""

    if merge_strategy not in {"auto", "shard", "full"}:
        raise ValueError("merge_strategy must be 'auto', 'shard', or 'full'.")
    if dtype not in _DTYPES:
        raise ValueError("dtype must be bfloat16, float16, or float32.")
    try:
        resolver = resolve_huggingface_model if base_source == "huggingface" else resolve_modelscope_model
        if base_source not in {"huggingface", "modelscope"}:
            raise ValueError("base_source must be 'huggingface' or 'modelscope'.")
        validate_adapter_directory(adapter_path)
        base_dir = validate_model_directory(resolver(base_model))
        staging, destination = temporary_output(output_path)
        try:
            shutil.copy2(base_dir / "config.json", staging / "config.json")
            copy_model_sidecars(base_dir, staging)
            if merge_strategy == "full":
                _merge_full_model(
                    base_dir, Path(adapter_path), staging, dtype, trust_remote_code, show_progress=show_progress
                )
            else:
                _merge_shards(base_dir, Path(adapter_path), staging, dtype, show_progress=show_progress)
            validate_model_directory(staging)
            return commit_output(staging, destination)
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            raise
    except (ValueError, WeightsBuildError):
        raise
    except Exception as error:
        raise WeightsBuildError(f"Could not build merged model at {output_path}.") from error


def build_hf_model(
    *, base_model: str, adapter_path: str | os.PathLike[str], output_path: str | os.PathLike[str],
    dtype: Literal["bfloat16", "float16", "float32"] = "bfloat16",
    trust_remote_code: bool = False, merge_strategy: MergeStrategy = "auto",
    show_progress: bool = False,
) -> Path:
    """Build from a Hugging Face snapshot, with optional local merge progress."""

    return build_merged_model(
        base_model=base_model, adapter_path=adapter_path, output_path=output_path,
        base_source="huggingface", dtype=dtype, trust_remote_code=trust_remote_code,
        merge_strategy=merge_strategy, show_progress=show_progress,
    )


def build_ms_model(
    *, base_model: str, adapter_path: str | os.PathLike[str], output_path: str | os.PathLike[str],
    dtype: Literal["bfloat16", "float16", "float32"] = "bfloat16",
    trust_remote_code: bool = False, merge_strategy: MergeStrategy = "auto",
    show_progress: bool = False,
) -> Path:
    """Build from a ModelScope snapshot, with optional local merge progress."""

    return build_merged_model(
        base_model=base_model, adapter_path=adapter_path, output_path=output_path,
        base_source="modelscope", dtype=dtype, trust_remote_code=trust_remote_code,
        merge_strategy=merge_strategy, show_progress=show_progress,
    )
