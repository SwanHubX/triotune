"""Configuration loading and explicit CLI overlays for SFT.

Configuration files provide nested ``SFTConfig`` sections. Explicit command-
line values are applied afterwards, while omitted argparse values are absent
and therefore cannot replace file values. Relative paths from a configuration
file are interpreted from that file's directory.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import yaml

from ..api.cli_args import (
    BaseTrainerConfig, SFTConfig, _coerce_media_config, _normalize_template_inputs,
)
from ..utils.config import load_yaml_config
from ..utils.output_paths import (
    run_state_directory, standalone_state_version, versioned_output,
)


def _boolean(value: str) -> bool:
    """Parse an explicit true/false CLI value without Python truthiness traps."""

    normalized = value.strip().lower()
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    raise argparse.ArgumentTypeError("value must be true or false")


PYTRIO_OPTION_ROUTES = {
    key: route for key, route in BaseTrainerConfig._COMMON_ROUTES.items()
    if route[0] == "pytrio"
}


def pytrio_option_help(name: str) -> str:
    _, resource, key = PYTRIO_OPTION_ROUTES[name]
    target = resource.replace("_", " ")
    help_text = f"{key.replace('_', ' ').capitalize()} for PyTRIO {target}."
    if key == "display_name" and resource in {"train_checkpoint", "sampler_weights"}:
        help_text += " Templates support {algorithm}, {step}, {phase} and {component}."
    return help_text


def _positive_int(value: str) -> int:
    """Parse a positive integer for CLI fields that cannot be disabled."""

    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("value must be a positive integer") from error
    if str(parsed) != value.strip() or parsed < 1:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


REPORTING_OPTION_ROUTES = {
    name: ("reporting", name)
    for name in ("project", "workspace", "tags", "log_dir", "logging_steps")
}


def add_reporting_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--project", default=argparse.SUPPRESS, help="Experiment project name.")
    parser.add_argument("--workspace", default=argparse.SUPPRESS, help="SwanLab workspace or W&B entity.")
    parser.add_argument(
        "--tag", dest="tags", action="append", default=argparse.SUPPRESS, metavar="TAG",
        help="Repeat to supply an ordered list of tags in place of the configured list.",
    )
    parser.add_argument("--log-dir", default=argparse.SUPPRESS)
    parser.add_argument("--logging-steps", type=int, default=argparse.SUPPRESS)


def add_dataset_role_arguments(parser: argparse.ArgumentParser, *, train_split_flag: str) -> None:
    parser.add_argument(
        train_split_flag, dest="train_dataset_split",
        default=argparse.SUPPRESS,
        help="Override the split for all training sources.",
    )
    parser.add_argument(
        "--valid-dataset-split",
        default=argparse.SUPPRESS,
        help="Override the split for all validation sources.",
    )
    parser.add_argument(
        "--train-shuffle",
        dest="train_dataset_shuffle",
        type=_boolean,
        metavar="{true,false}",
        default=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--valid-shuffle",
        dest="valid_dataset_shuffle",
        type=_boolean,
        metavar="{true,false}",
        default=argparse.SUPPRESS,
    )


SFT_OPTION_ROUTES: dict[str, tuple[str, ...]] = {
    **PYTRIO_OPTION_ROUTES,
    "base_model": ("model", "name"),
    "lora_rank": ("model", "lora_rank"),
    "trust_remote_code": ("model", "trust_remote_code"),
    "dataset": ("train_dataset", "path"),
    "train_dataset": ("data", "train_dataset"),
    "dataset_split": ("train_dataset", "split"),
    "dataset_max_examples": ("train_dataset", "max_examples"),
    "dataset_shuffle": ("train_dataset", "shuffle"),
    "eval_dataset": ("valid_dataset", "path"),
    "valid_dataset": ("data", "valid_dataset"),
    "test_dataset": ("data", "test_dataset"),
    "dataset_info": ("data", "dataset_info"),
    "dataset_plugin": ("data", "dataset_plugins"),
    "default_hub": ("data", "default_hub"),
    "split_dataset_ratio": ("data", "split_dataset_ratio"),
    "dataset_seed": ("data", "dataset_seed"),
    "dataset_strict": ("data", "dataset_strict"),
    "dataset_columns": ("data", "dataset_columns"),
    "eval_dataset_split": ("valid_dataset", "split"),
    "eval_max_examples": ("valid_dataset", "max_examples"),
    "batch_size": ("training", "batch_size"),
    "max_steps": ("training", "max_steps"),
    "epochs": ("training", "epochs"),
    "seed": ("training", "seed"),
    "learning_rate": ("optimizer", "learning_rate"),
    "adam_beta1": ("optimizer", "beta1"),
    "adam_beta2": ("optimizer", "beta2"),
    "adam_eps": ("optimizer", "eps"),
    "weight_decay": ("optimizer", "weight_decay"),
    "grad_clip_norm": ("optimizer", "grad_clip_norm"),
    "lr_scheduler": ("optimizer", "scheduler", "type"),
    "warmup_steps": ("optimizer", "scheduler", "warmup_steps"),
    "max_length": ("data", "max_length"),
    "completion_only_loss": ("data", "completion_only_loss"),
    "assistant_only_loss": ("data", "assistant_only_loss"),
    "add_eos_token": ("data", "add_eos_token"),
    "max_in_flight": ("execution", "max_in_flight"),
    "eval_steps": ("evaluation", "steps"),
    "eval_before_train": ("evaluation", "before_train"),
    "eval_after_train": ("evaluation", "after_train"),
    "eval_batch_size": ("evaluation", "batch_size"),
    "eval_max_batches": ("evaluation", "max_batches"),
    "save_steps": ("checkpoint", "save_every"),
    "sampler_enabled": ("checkpoint", "sampler", "enabled"),
    "sampler_save_steps": ("checkpoint", "sampler", "save_every"),
    "state_dir": ("checkpoint", "state_dir"),
    "resume_from": ("checkpoint", "resume_from"),
    "weights_from": ("checkpoint", "weights_from"),
    "display_name": ("checkpoint", "display_name"),
    "description": ("checkpoint", "description"),
    "report_to": ("reporting", "report_to"),
    "run_name": ("reporting", "run_name"),
    **REPORTING_OPTION_ROUTES,
    "record_histograms": ("reporting", "record_histograms"),
    "output_dir": ("output", "output_dir"),
}

_DATASET_ROLE_OVERRIDES: dict[str, dict[str, str]] = {
    "train_dataset": {
        "train_dataset_split": "split",
        "train_dataset_shuffle": "shuffle",
    },
    "valid_dataset": {
        "valid_dataset_split": "split",
        "valid_dataset_shuffle": "shuffle",
    },
}

_CONFIG_PATH_ROUTES: tuple[tuple[str, ...], ...] = (
    ("train_dataset", "path"),
    ("valid_dataset", "path"),
    ("checkpoint", "state_dir"),
    ("checkpoint", "resume_from"),
    ("reporting", "log_dir"),
    ("output", "output_dir"),
)


# ---------------------------------------------------------------------------
# Configuration files and path semantics
# ---------------------------------------------------------------------------


def _config_path(namespace: argparse.Namespace) -> Path | None:
    """Return the explicitly selected config path."""

    selected = getattr(namespace, "config", None)
    return None if selected is None else Path(selected).expanduser().resolve()


def _nested_value(settings: Mapping[str, Any], route: Sequence[str]) -> Any:
    """Read a nested route, returning ``None`` when an intermediate is absent."""

    value: Any = settings
    for part in route:
        if not isinstance(value, Mapping) or part not in value:
            return None
        value = value[part]
    return value


def _set_nested(settings: dict[str, Any], route: Sequence[str], value: Any) -> None:
    """Set one explicitly routed value without reflecting over dataclasses."""

    owner = settings
    for part in route[:-1]:
        current = owner.get(part)
        if current is None:
            current = {}
            owner[part] = current
        if not isinstance(current, dict):
            raise ValueError(f"Configuration section {part!r} must be a mapping.")
        owner = current
    owner[route[-1]] = value


def _setdefault_nested(settings: dict[str, Any], route: Sequence[str], value: Any) -> None:
    """Set a CLI default only when neither a file nor an override supplied it."""

    owner = settings
    for part in route[:-1]:
        current = owner.get(part)
        if current is None:
            current = {}
            owner[part] = current
        if not isinstance(current, dict):
            raise ValueError(f"Configuration section {part!r} must be a mapping.")
        owner = current
    owner.setdefault(route[-1], value)


def _resolve_file_paths(
    settings: dict[str, Any], directory: Path, *, extra_routes=()
) -> None:
    """Resolve file-owned paths relative to the configuration directory."""

    for route in (*_CONFIG_PATH_ROUTES, *extra_routes):
        value = _nested_value(settings, route)
        if not isinstance(value, str) or not value.strip():
            continue
        if route[0] == "checkpoint" and value.startswith("trio://"):
            continue
        path = Path(value).expanduser()
        if path.is_absolute():
            continue
        if route[0] == "dataset" and route[-1] == "source":
            if value.startswith(("hf::", "ms::")) or not (
                path.suffix.lower() in {
                    ".json", ".jsonl", ".ndjson", ".csv", ".parquet", ".arrow", ".txt"
                }
                or value.startswith(".")
                or (directory / path).exists()
            ):
                continue
        if route[0] in {"train_dataset", "valid_dataset"}:
            candidate = directory / path
            looks_local = (
                path.suffix.lower() in {".json", ".jsonl", ".ndjson"}
                or value.startswith(".")
                or candidate.exists()
            )
            # Hub identifiers also contain slashes. Preserve them unless the
            # value has an explicit local signal so config-relative handling
            # does not turn ``organization/dataset`` into a filesystem path.
            if not looks_local:
                continue
        _set_nested(settings, route, str((directory / path).resolve()))

    data = settings.get("data")
    if not isinstance(data, dict):
        return
    if "media" in data:
        # Reuse the public schema before touching paths; preview opens no media.
        media = data["media"]
        data["media"] = asdict(_coerce_media_config(media).resolved(directory))
    for path_field in ("dataset_info", "dataset_plugins"):
        paths = data.get(path_field)
        if isinstance(paths, str):
            paths = [paths]
        if isinstance(paths, list):
            data[path_field] = [
                str((directory / Path(item).expanduser()).resolve())
                if isinstance(item, str) and not Path(item).expanduser().is_absolute()
                else item
                for item in paths
            ]

    def resolve_source(value: str) -> str:
        path = Path(value).expanduser()
        candidate = directory / path
        looks_local = (
            path.suffix.lower() in {".json", ".jsonl", ".ndjson", ".csv", ".parquet", ".arrow"}
            or value.startswith(".")
            or candidate.exists()
        )
        if not looks_local or path.is_absolute() or value.startswith(("hf::", "ms::")):
            return value
        return str(candidate.resolve())

    for role in ("train_dataset", "valid_dataset", "test_dataset"):
        entries = data.get(role)
        if entries is None:
            continue
        if isinstance(entries, (str, Mapping)):
            entries = [entries]
        if not isinstance(entries, list):
            continue
        resolved = []
        for entry in entries:
            if isinstance(entry, str):
                resolved.append(resolve_source(entry))
            elif isinstance(entry, Mapping):
                item = dict(entry)
                if isinstance(item.get("source"), str):
                    item["source"] = resolve_source(item["source"])
                resolved.append(item)
            else:
                resolved.append(entry)
        data[role] = resolved


def load_settings(path: Path) -> dict[str, Any]:
    settings = load_yaml_config(path)
    if not isinstance(settings, dict):
        raise ValueError(f"Config {path} must contain a mapping.")
    settings = deepcopy(settings)
    if any(name in settings for name in ("data", "rollout", "chat_template_kwargs", "template_name")):
        data, rollout = _normalize_template_inputs(settings.get("data"), settings, settings.get("rollout"))
        settings["data"] = data
        if "rollout" in settings:
            settings["rollout"] = rollout
    return settings


def normalize_pytrio_options(settings: dict[str, Any]) -> None:
    """Resolve flat aliases before a higher-priority source overlays the file."""
    for alias, route in PYTRIO_OPTION_ROUTES.items():
        if alias in settings:
            resource = _nested_value(settings, route[:-1])
            if isinstance(resource, Mapping) and route[-1] in resource:
                raise ValueError(f"Specify only one of {alias} and {'.'.join(route)}.")
            _set_nested(settings, route, settings.pop(alias))


def apply_overrides(settings: dict[str, Any], overrides: Sequence[str]) -> None:
    """Apply ordered dotted configuration overrides with YAML value types."""
    for override in overrides:
        key, separator, value = override.partition("=")
        route = PYTRIO_OPTION_ROUTES.get(key, key.split("."))
        if route[0] in {"chat_template_kwargs", "template_name"}:
            route = ["data", *route]
        elif route[:2] == ["rollout", "chat_template_kwargs"]:
            route = ["data", *route[1:]]
        if not separator or any(not part for part in route):
            raise ValueError(f"Expected --set SECTION.KEY=VALUE, got {override!r}.")
        _set_nested(settings, route, yaml.safe_load(value))
        if route[:2] == ["data", "media"]:
            settings["data"]["media"] = asdict(
                _coerce_media_config(settings["data"]["media"]).resolved()
            )


def load_sft_settings(path: Path) -> dict[str, Any]:
    """Load a YAML or JSON mapping and resolve its relative path fields.

    Args:
        path: Configuration file. JSON is accepted because it is a YAML subset.

    Returns:
        A mutable copy of the root mapping with file-relative paths resolved.

    Raises:
        ValueError: The document root is not a mapping.
        OSError: The file cannot be read.
    """

    result = load_settings(path)
    normalize_pytrio_options(result)
    _resolve_file_paths(result, path.parent)
    return result


# ---------------------------------------------------------------------------
# Explicit command-line overlays
# ---------------------------------------------------------------------------


def apply_dataset_role_overrides(settings: dict[str, Any], namespace: argparse.Namespace) -> None:
    """Apply split and shuffle to each source after merging file and command-line datasets."""
    data = settings.get("data")
    for role, overrides in _DATASET_ROLE_OVERRIDES.items():
        selected = {
            field_name: getattr(namespace, option)
            for option, field_name in overrides.items()
            if hasattr(namespace, option)
        }
        if not selected:
            continue
        if not isinstance(data, dict) or not data.get(role):
            if isinstance(settings.get(role), dict):
                settings[role].update(selected)
                continue
            raise ValueError(f"Split and shuffle overrides require at least one --{role.replace('_', '-')} source.")
        entries = data[role]
        if isinstance(entries, (str, Mapping)):
            entries = [entries]
        normalized = []
        for entry in entries:
            item = {"source": entry} if isinstance(entry, str) else dict(entry)
            item.update(selected)
            normalized.append(item)
        data[role] = normalized


def set_training_option(settings: dict[str, Any], route: tuple[str, ...], value: Any) -> None:
    """Keep legacy flat trainer inputs from overriding an explicit option."""
    if route[0] == "reporting":
        settings.pop(route[1], None)
        if route[1] == "logging_steps":
            settings.pop("logging_step", None)
            if isinstance(settings.get("reporting"), dict):
                settings["reporting"].pop("logging_step", None)
    elif route[0] == "evaluation":
        settings.pop(f"eval_{route[1]}", None)
    elif route in {("rollout", "temperature"), ("rollout", "top_p")}:
        settings.pop(route[1], None)
    _set_nested(settings, route, value)


def resolve_sft_settings(namespace: argparse.Namespace) -> dict[str, Any]:
    """Merge defaults indirectly through ``SFTConfig``, file, then CLI.

    Argparse options that affect configuration use ``argparse.SUPPRESS``.
    Consequently only attributes actually present on ``namespace`` are
    overlaid, preserving all values explicitly supplied by YAML or JSON.
    """

    if hasattr(namespace, "dataset") and hasattr(namespace, "train_dataset"):
        raise ValueError("--dataset and --train-dataset cannot both be set.")
    if hasattr(namespace, "eval_dataset") and hasattr(namespace, "valid_dataset"):
        raise ValueError("--eval-dataset and --valid-dataset cannot both be set.")
    path = _config_path(namespace)
    settings = {} if path is None else load_sft_settings(path)
    for option, route in SFT_OPTION_ROUTES.items():
        if hasattr(namespace, option):
            set_training_option(settings, route, getattr(namespace, option))
    apply_dataset_role_overrides(settings, namespace)
    default_model = _nested_value(settings, ("model", "name")) is None
    if default_model:
        _set_nested(settings, ("model", "name"), "Qwen/Qwen3.5-4B")
    _setdefault_nested(settings, ("model", "lora_rank"), 32)
    if default_model:
        _setdefault_nested(settings, ("data", "chat_template_kwargs", "enable_thinking"), False)
    data = settings.setdefault("data", {})
    if "train_dataset" not in data and "train_dataset" not in settings:
        data["train_dataset"] = ["gsm8k"]
    _setdefault_nested(settings, ("training", "max_steps"), 20)
    _setdefault_nested(settings, ("training", "seed"), 42)
    _setdefault_nested(settings, ("optimizer", "scheduler", "type"), "linear")
    return settings


def build_sft_config(namespace: argparse.Namespace) -> SFTConfig:
    """Construct the existing public SFT configuration from merged settings."""

    return SFTConfig(**resolve_sft_settings(namespace))


def render_config(config, **sections: Any) -> str:
    """Serialize the effective typed configuration as stable, readable YAML."""

    def public(value: Any) -> Any:
        if isinstance(value, dict):
            return {
                key: public(item)
                for key, item in value.items()
                if not str(key).startswith("_")
            }
        if isinstance(value, list):
            return [public(item) for item in value]
        return value

    payload = public(asdict(config))
    for resource, fields in payload.pop("pytrio", {}).items():
        explicit = {key: value for key, value in fields.items() if value is not None}
        if explicit:
            payload.setdefault("pytrio", {})[resource] = explicit
    checkpoint = payload.get("checkpoint", {})
    for name in ("display_name", "description"):
        if checkpoint.get(name) is None:
            checkpoint.pop(name, None)
    payload.pop("train_dataset", None)
    payload.pop("valid_dataset", None)
    payload.update(public({
        key: asdict(value) if is_dataclass(value) else value
        for key, value in sections.items()
    }))
    media = payload.get("data", {}).get("media", {})
    if isinstance(media, dict) and media.get("enabled") is None:
        payload.setdefault("data", {})["_image_processor"] = (
            "automatic; resolved only when an image row is prepared"
        )
    automatic_run = False
    if isinstance(config, BaseTrainerConfig):
        output = payload["output"]
        automatic_run = output["enabled"] and output["output_dir"] is None
        for section, names in (
            (output, ("output_dir",)),
            (payload["checkpoint"], ("state_dir", "resume_from")),
            (payload["reporting"], ("log_dir",)),
            (payload.get("agent", {}), ("log_path",)),
        ):
            for name in names:
                value = section.get(name)
                if isinstance(value, str) and value and not value.startswith("trio://"):
                    section[name] = str(Path(value).expanduser().resolve())
    else:
        for name in ("output_dir", "output"):
            value = payload.get(name)
            if isinstance(value, str) and value and value != "-":
                payload[name] = str(Path(value).expanduser().resolve())
    rendered = yaml.safe_dump(payload, sort_keys=False, allow_unicode=True).rstrip()
    if automatic_run:
        configured_root = os.getenv("TRIOTUNE_OUTPUT_DIR", "output")
        if not configured_root.strip():
            raise ValueError("The artifact output root must be a non-empty path.")
        root = Path(configured_root).expanduser()
        if not root.is_absolute():
            root = Path.cwd() / root
        rendered += f"\n# Run directory: {root.resolve()}/<algorithm>/<run_id>"
    elif isinstance(config, BaseTrainerConfig) and versioned_output(config):
        rendered += "\n# Run directory: <output_dir>/v<index>-<timestamp>"
        if config.checkpoint.state_dir or config.checkpoint.resume_from:
            rendered += "\n# State directory: follows the allocated output version"
    if isinstance(config, BaseTrainerConfig) and standalone_state_version(config):
        rendered += "\n# State directory: <state_dir>/v<index>-<timestamp>"
    return rendered


def report_training_paths(namespace: argparse.Namespace, config: BaseTrainerConfig) -> None:
    """Show the input path bases before training creates remote resources."""

    print(f"[INFO:triotune] cwd: {Path.cwd().resolve()}", file=sys.stderr)
    path = _config_path(namespace)
    if path is not None:
        print(f"[INFO:triotune] config_file: {path}", file=sys.stderr)
    checkpoint = config.checkpoint
    resume = checkpoint.resume_from
    state_dir = checkpoint.state_dir
    if versioned_output(config):
        parent = Path(config.output.output_dir).expanduser().resolve()
        print(
            f"[INFO:triotune] run_directory_rule: {parent}/v<index>-<timestamp>",
            file=sys.stderr,
        )
        mapped = run_state_directory(config, parent / "v<index>-<timestamp>")
        if mapped is not None:
            print(f"[INFO:triotune] state_directory_rule: {mapped}", file=sys.stderr)
        state_dir = None
    elif standalone_state_version(config):
        mapped = run_state_directory(config, None)
        print(f"[INFO:triotune] state_directory_rule: {mapped}", file=sys.stderr)
        state_dir = None
    if state_dir is None and resume and not resume.startswith("trio://"):
        if not versioned_output(config) and not standalone_state_version(config):
            state_dir = str(Path(resume).expanduser().parent)
    if state_dir is not None:
        print(
            f"[INFO:triotune] state_manifests: {Path(state_dir).expanduser().resolve()}",
            file=sys.stderr,
        )
    if resume:
        source = resume if resume.startswith("trio://") else str(Path(resume).expanduser().resolve())
        print(f"[INFO:triotune] resume_from: {source}", file=sys.stderr)
    if checkpoint.weights_from:
        print(f"[INFO:triotune] weights_from: {checkpoint.weights_from}", file=sys.stderr)
