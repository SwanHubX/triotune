"""LoRA merge operations for the supported PEFT safetensors format."""

from __future__ import annotations

import json
import math
import os
import shutil
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from tqdm import tqdm

from .artifacts import (
    commit_output,
    copy_model_sidecars,
    temporary_output,
    validate_adapter_directory,
    validate_model_directory,
)
from .errors import WeightsBuildError
from .models import resolve_huggingface_model, resolve_modelscope_model

if TYPE_CHECKING:
    from torch import Tensor

MergeStrategy = Literal["auto", "shard", "full"]
_DTYPES = {"bfloat16": "torch.bfloat16", "float16": "torch.float16", "float32": "torch.float32"}
# Qwen4 stores gate and up as consecutive row slices of one expert tensor.
# PyTRIO names the three logical projections separately in its adapter.
_QWEN4_EXPERT_PROJECTIONS = {
    "w1": ("gate_up_proj", 0),
    "w2": ("down_proj", None),
    "w3": ("gate_up_proj", 1),
}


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
        if side in grouped[module]:
            raise WeightsBuildError(f"Multiple LoRA {side} tensors found for adapter module {module!r}.")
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
# Qwen4 PyTRIO expert layout
# ------------------------------------------------------------------

def _qwen4_expert_targets(
    pairs: dict[str, dict[str, Tensor]], weight_names: set[str] | None = None,
) -> dict[str, tuple[str, int | None]]:
    """Map PyTRIO's expert projections to a complete tensor or a fused half."""

    targets = {}
    claimed = set()
    for module in pairs:
        prefix, separator, projection = _base_module_name(module).rpartition(".mlp.experts.")
        if not separator or projection not in _QWEN4_EXPERT_PROJECTIONS:
            continue
        leaf, half = _QWEN4_EXPERT_PROJECTIONS[projection]
        weight = f"{prefix}.mlp.experts.{leaf}"
        if weight_names is not None and weight not in weight_names:
            raise WeightsBuildError(f"No Qwen4 expert tensor {weight!r} matches adapter module {module!r}.")
        target = weight, half
        if target in claimed:
            raise WeightsBuildError(f"Multiple Qwen4 adapter modules target the same expert slice of {weight!r}.")
        claimed.add(target)
        targets[module] = target
    return targets


def _qwen4_lora_options(
    adapter_config: dict[str, Any], module: str, rank: int, alpha: float,
) -> tuple[int, float]:
    """Resolve PyTRIO's exact per-module overrides, including the fused QKV rank."""

    name = _base_module_name(module)
    rank = (adapter_config.get("rank_pattern") or {}).get(name, rank)
    alpha = (adapter_config.get("alpha_pattern") or {}).get(name, alpha)
    if type(rank) is not int or rank <= 0 or not isinstance(alpha, (int, float)) or not math.isfinite(alpha):
        raise WeightsBuildError(f"Invalid Qwen4 LoRA rank or alpha for {module!r}.")
    return rank, alpha / rank


def _validate_qwen4_lora(adapter_config: dict[str, Any], *, has_experts: bool) -> None:
    """Require the PyTRIO expert layout and standard LoRA scaling rules."""

    if has_experts and adapter_config.get("trio_moe_format") not in (None, "vllm_shared_outer_v1"):
        raise WeightsBuildError("Unsupported PyTRIO Qwen4 expert adapter layout.")
    if any(adapter_config.get(option) for option in ("use_rslora", "use_dora", "fan_in_fan_out")):
        raise WeightsBuildError("Qwen4 merging requires standard LoRA scaling and weight orientation.")


def _qwen4_expert_factors(
    pair: dict[str, Tensor], shape: tuple[int, int, int], rank: int, module: str,
) -> tuple[Tensor, Tensor]:
    """Validate the expert, input, output, and rank axes of PyTRIO LoRA."""

    experts, out_dim, in_dim = shape
    lora_a, lora_b = pair["A"], pair["B"]
    # PyTRIO shares A for gate/up and B for down. At least one factor must
    # describe every expert so an accidentally truncated pair fails.
    if (
        lora_a.ndim != 3 or lora_b.ndim != 3
        or lora_a.shape[1:] != (rank, in_dim) or lora_b.shape[1:] != (out_dim, rank)
        or lora_a.shape[0] not in (1, experts) or lora_b.shape[0] not in (1, experts)
        or max(lora_a.shape[0], lora_b.shape[0]) != experts
    ):
        raise WeightsBuildError(f"Qwen4 expert LoRA shapes for {module!r} do not match the base tensor.")
    return lora_a, lora_b


def _apply_qwen4_expert_delta(
    source: Tensor,
    destination: Tensor,
    pair: dict[str, Tensor],
    *,
    module: str,
    half: int | None,
    rank: int,
    scaling: float,
) -> None:
    """Apply one projection to the original BF16/FP16/FP32 expert weights."""

    import torch

    if source.ndim != 3 or source.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise WeightsBuildError(f"Qwen4 base expert tensor for {module!r} must be an unquantized 3D tensor.")
    if half is not None:
        if source.shape[1] % 2:
            raise WeightsBuildError(f"Qwen4 gate/up tensor for {module!r} must contain two equal row slices.")
        width = source.shape[1] // 2
        rows = slice(half * width, (half + 1) * width)
        source, destination = source[:, rows, :], destination[:, rows, :]

    experts, out_dim, in_dim = source.shape
    lora_a, lora_b = _qwen4_expert_factors(pair, (experts, out_dim, in_dim), rank, module)

    # Process a small batch at a time. A full FP32 delta for one projection
    # would otherwise occupy about 1 GiB for the 256-expert Qwen4 deployment.
    batch_size = 8
    for start in range(0, experts, batch_size):
        batch = slice(start, start + batch_size)
        a = lora_a if lora_a.shape[0] == 1 else lora_a[batch]
        b = lora_b if lora_b.shape[0] == 1 else lora_b[batch]
        delta = torch.matmul(b.float(), a.float()).mul_(scaling)
        destination[batch].copy_(delta.add_(source[batch]))


def _merge_targets(pairs, weight_names, adapter_config, rank, alpha, model_type):
    """Resolve the same adapter targets for sharded and loaded-model merges."""

    experts = {}
    qwen4_options = {}
    if model_type == "qwen4_moe":
        experts = _qwen4_expert_targets(pairs, weight_names)
        _validate_qwen4_lora(adapter_config, has_experts=bool(experts))
        qwen4_options = {
            module: _qwen4_lora_options(adapter_config, module, rank, alpha) for module in pairs
        }
    weights = {
        module: experts[module][0] if module in experts else _base_weight_key(module, weight_names)
        for module in pairs
    }
    return weights, experts, qwen4_options


def _merge_linear_weight(source, pair, module, target, qwen4_options, scaling, output_dtype):
    """Apply a standard two-dimensional update and cast the sum once."""

    a, b = pair["A"], pair["B"]
    if a.ndim != 2 or b.ndim != 2 or b.shape[1] != a.shape[0]:
        raise WeightsBuildError(f"LoRA tensor shapes are invalid for {module!r}.")
    if (b.shape[0], a.shape[1]) != tuple(source.shape):
        raise WeightsBuildError(f"LoRA delta shape for {module!r} does not match base tensor {target!r}.")
    rank, scale = qwen4_options.get(module, (a.shape[0], scaling))
    if a.shape[0] != rank:
        raise WeightsBuildError(f"LoRA tensor rank for {module!r} does not match its adapter config.")
    return (source.float() + (b.float() @ a.float()) * scale).to(output_dtype)


# ------------------------------------------------------------------
# Memory-bounded shard merge and full Transformers merge
# ------------------------------------------------------------------

def _merge_shards(
    base_dir: Path, adapter_path: Path, output_dir: Path, dtype: str, *,
    model_config: dict[str, Any], show_progress: bool,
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
    config = model_config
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

    module_to_weight, expert_targets, qwen4_options = _merge_targets(
        pairs, all_weight_names, adapter_config, rank, alpha, config.get("model_type"),
    )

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
            expert_outputs = {}
            for module, pair in pairs.items():
                weight_name = module_to_weight[module]
                source_name = head_source if weight_name == head_key else weight_name
                if source_name not in tensors:
                    continue
                base_weight = tensors[source_name]
                if module in expert_targets:
                    if weight_name not in expert_outputs:
                        # Always read from the original shard. Casting gate
                        # first must not round the untouched up slice before
                        # its own delta is added, and vice versa.
                        expert_outputs[weight_name] = base_weight.to(output_dtype, copy=True)
                    module_rank, module_scaling = qwen4_options[module]
                    _apply_qwen4_expert_delta(
                        base_weight, expert_outputs[weight_name], pair,
                        module=module, half=expert_targets[module][1], rank=module_rank, scaling=module_scaling,
                    )
                    merged_modules.add(module)
                    continue
                tensors[weight_name] = _merge_linear_weight(
                    base_weight, pair, module, weight_name, qwen4_options, scaling, output_dtype,
                )
                if index is not None and source_name != weight_name:
                    index["weight_map"][weight_name] = shard_name
                merged_modules.add(module)
            tensors.update(expert_outputs)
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
    model_config: dict[str, Any],
    show_progress: bool,
) -> None:
    """Load through Transformers, apply every LoRA delta, then save safely."""

    try:
        import torch
        import transformers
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

    model_type = model_config.get("model_type")
    qwen_conditional = model_type in {"qwen3_5", "qwen4_moe"}
    if model_type == "qwen4_moe" and model_type not in transformers.CONFIG_MAPPING:
        raise WeightsBuildError(
            "Qwen4 full merge requires a Transformers runtime with qwen4_moe support. "
            "Use merge_strategy='auto' or 'shard' with this runtime."
        )
    try:
        # Load the conditional-generation class so the output head and vision
        # parameters survive saving. Keep source precision until applying LoRA.
        loader = transformers.AutoModelForImageTextToText if qwen_conditional else transformers.AutoModel
        model = loader.from_pretrained(
            str(base_dir), torch_dtype="auto" if qwen_conditional else torch_dtype,
            trust_remote_code=trust_remote_code,
        )
        if (
            model_type == "qwen3_5"
            and model_config.get("tie_word_embeddings")
            and any(_base_module_name(module) == "lm_head" for module in pairs)
        ):
            # A LoRA on lm_head updates only the output projection. Untie
            # before enumerating named parameters, which otherwise deduplicate it.
            head = model.get_output_embeddings()
            head.weight = torch.nn.Parameter(head.weight.detach().clone(), requires_grad=head.weight.requires_grad)
            model.config.tie_word_embeddings = False
            model.config.get_text_config().tie_word_embeddings = False
        parameters = dict(model.named_parameters())
        module_to_weight, expert_targets, qwen4_options = _merge_targets(
            pairs, set(parameters), adapter_config, rank, alpha, model_type,
        )
        # Two disjoint expert slices can target the same parameter. Keep both
        # reads at the original precision and replace it after both writes.
        expert_outputs = {}
        with (
            torch.no_grad(),
            tqdm(
                pairs.items(), desc="Merging LoRA tensors", unit="pair", disable=not show_progress
            ) as updates,
        ):
            for module, pair in updates:
                name = module_to_weight[module]
                parameter = parameters[name]
                if module in expert_targets:
                    if name not in expert_outputs:
                        expert_outputs[name] = parameter.to(torch_dtype, copy=True)
                    module_rank, module_scaling = qwen4_options[module]
                    _apply_qwen4_expert_delta(
                        parameter, expert_outputs[name], pair,
                        module=module, half=expert_targets[module][1], rank=module_rank, scaling=module_scaling,
                    )
                else:
                    updated = _merge_linear_weight(
                        parameter, pair, module, name, qwen4_options, scaling,
                        torch_dtype if qwen_conditional else parameter.dtype,
                    )
                    if qwen_conditional:
                        parameter.data = updated
                    else:
                        parameter.copy_(updated)
            for name, updated in expert_outputs.items():
                parameters[name].data = updated
        if qwen_conditional:
            model.to(dtype=torch_dtype)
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
        model_config = json.loads((base_dir / "config.json").read_text(encoding="utf-8"))
        staging, destination = temporary_output(output_path)
        try:
            shutil.copy2(base_dir / "config.json", staging / "config.json")
            copy_model_sidecars(base_dir, staging, model_type=model_config.get("model_type"))
            if merge_strategy == "full":
                _merge_full_model(
                    base_dir, Path(adapter_path), staging, dtype, trust_remote_code,
                    model_config=model_config, show_progress=show_progress,
                )
            else:
                _merge_shards(
                    base_dir, Path(adapter_path), staging, dtype,
                    model_config=model_config, show_progress=show_progress,
                )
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
