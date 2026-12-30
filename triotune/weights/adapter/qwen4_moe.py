"""Convert PyTRIO's shared expert LoRA factors to PEFT target parameters."""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING, Any

from ..errors import WeightsBuildError, _UnsupportedAdapterLayout
from ..merge import (
    _base_module_name,
    _qwen4_expert_factors,
    _qwen4_expert_targets,
    _qwen4_lora_options,
    _validate_qwen4_lora,
)

if TYPE_CHECKING:
    from torch import Tensor


def is_expert_module(module: str) -> bool:
    """Recognize the raw PyTRIO expert projection names."""

    return module.endswith((".mlp.experts.w1", ".mlp.experts.w2", ".mlp.experts.w3"))


def normalize_copy_config(config: dict[str, Any]) -> None:
    """Clean a Qwen4 adapter that needs no expert tensor conversion."""

    if any(is_expert_module(name) for name in config.get("target_modules") or ()):
        raise _UnsupportedAdapterLayout("Qwen4 adapter config declares missing expert tensors.")
    config.pop("trio_moe_format", None)


def convert_expert_adapter(
    pairs: dict[str, dict[str, Tensor]], config: dict[str, Any], base_config: dict[str, Any],
) -> tuple[dict[str, Tensor], dict[str, Any]]:
    """Build PEFT tensors for Qwen4's canonical unquantized expert parameters."""

    import torch

    targets = _qwen4_expert_targets(pairs)
    _validate_qwen4_lora(config, has_experts=bool(targets))
    if not targets or config.get("target_parameters"):
        raise WeightsBuildError("Expected PyTRIO w1/w2/w3 expert factors without existing PEFT parameter targets.")
    if config.get("lora_dropout") or config.get("lora_bias") or config.get("bias", "none") != "none":
        raise WeightsBuildError("PEFT expert parameters require zero LoRA dropout and no bias.")

    text = base_config.get("text_config") or base_config
    experts, hidden, width, layers = (
        text.get(key) for key in ("num_experts", "hidden_size", "moe_intermediate_size", "num_hidden_layers")
    )
    if any(type(size) is not int or size <= 0 for size in (experts, hidden, width, layers)):
        raise WeightsBuildError("Qwen4 base config must declare the expert count and projection dimensions.")
    expert_modules = {f"model.language_model.layers.{layer}.mlp.experts" for layer in range(layers)}
    raw_names = {_base_module_name(module) for module in targets}
    known_projections = {f"{name}.{projection}" for name in expert_modules for projection in ("w1", "w2", "w3")}
    declared_modules = config.get("target_modules") or []
    if raw_names - known_projections or (set(declared_modules) & known_projections) - raw_names:
        raise WeightsBuildError("PyTRIO Qwen4 expert targets do not match the base layers or adapter tensors.")

    rank = config.get("r")
    alpha = config.get("lora_alpha", rank)
    dense = {}
    by_parameter = defaultdict(dict)
    for module, pair in pairs.items():
        if module not in targets:
            name = _base_module_name(module)
            if name in dense or any(tensor.ndim != 2 for tensor in pair.values()):
                raise WeightsBuildError("Unrecognized or duplicate Qwen4 module adapter target.")
            dense[name] = pair
            continue
        parameter, half = targets[module]
        r, scale = _qwen4_lora_options(config, module, rank, alpha)
        out_dim, in_dim = (hidden, width) if half is None else (width, hidden)
        a, b = _qwen4_expert_factors(pair, (experts, out_dim, in_dim), r, module)
        by_parameter[parameter][half] = (a.expand(experts, -1, -1), b.expand(experts, -1, -1), scale)

    state = {
        f"base_model.model.{module}.lora_{side}.weight": tensor
        for module, pair in dense.items() for side, tensor in pair.items()
    }
    ranks = {name: value for name, value in (config.get("rank_pattern") or {}).items() if name not in raw_names}
    alphas = {name: value for name, value in (config.get("alpha_pattern") or {}).items() if name not in raw_names}
    for parameter, parts in by_parameter.items():
        module, _, projection = parameter.rpartition(".")
        if projection == "down_proj":
            a, b, scale = parts[None]
        else:
            # Each logical projection contributes its own rank block. Pad B
            # with zeros on the opposite half so the two products stay independent.
            scales = {part[2] for part in parts.values()}
            scale = next(iter(scales)) if len(scales) == 1 else 1.0
            factors_a, factors_b = [], []
            for half, (part_a, part_b, part_scale) in sorted(parts.items()):
                factors_a.append(part_a)
                if len(scales) > 1:
                    part_b = part_b.float() * part_scale
                zeros = torch.zeros_like(part_b)
                factors_b.append(torch.cat((part_b, zeros) if half == 0 else (zeros, part_b), dim=1))
            a, b = torch.cat(factors_a, dim=1), torch.cat(factors_b, dim=2)

        r = a.shape[1]
        # PEFT 0.22 wraps the parameters in registration order (gate first,
        # down second), so gate is nested under base_layer when both exist.
        nested = projection == "gate_up_proj" and f"{module}.down_proj" in by_parameter
        prefix = f"base_model.model.{module}" + (".base_layer" if nested else "")
        # ParamWrapper views A as [expert, rank, in] and B as [out, rank, expert].
        state[f"{prefix}.lora_A.weight"] = a.reshape(experts * r, a.shape[2]).contiguous()
        state[f"{prefix}.lora_B.weight"] = b.permute(1, 2, 0).reshape(b.shape[1], r * experts).contiguous()
        ranks[parameter] = r
        alphas[parameter] = r * scale

    converted = {key: value for key, value in config.items() if key != "trio_moe_format"}
    converted.update(
        target_modules=sorted(dense), target_parameters=sorted(by_parameter),
        rank_pattern=ranks, alpha_pattern=alphas,
    )
    return state, converted
