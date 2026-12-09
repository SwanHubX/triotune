"""Configuration loading and explicit CLI overlays for SFT.

Configuration files provide nested ``SFTConfig`` sections. Explicit command-
line values are applied afterwards, while omitted argparse values are absent
and therefore cannot replace file values. Relative paths from a configuration
file are interpreted from that file's directory.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from typing import Any

import yaml

from ..api.cli_args import SFTConfig
from ..utils.config import load_yaml_config


SFT_OPTION_ROUTES: dict[str, tuple[str, ...]] = {
    "base_model": ("model", "name"),
    "lora_rank": ("model", "lora_rank"),
    "dataset": ("train_dataset", "path"),
    "dataset_split": ("train_dataset", "split"),
    "dataset_max_examples": ("train_dataset", "max_examples"),
    "dataset_shuffle": ("train_dataset", "shuffle"),
    "eval_dataset": ("valid_dataset", "path"),
    "eval_dataset_split": ("valid_dataset", "split"),
    "eval_max_examples": ("valid_dataset", "max_examples"),
    "batch_size": ("training", "batch_size"),
    "max_steps": ("training", "max_steps"),
    "seed": ("training", "seed"),
    "learning_rate": ("optimizer", "learning_rate"),
    "adam_beta1": ("optimizer", "beta1"),
    "adam_beta2": ("optimizer", "beta2"),
    "adam_eps": ("optimizer", "eps"),
    "max_length": ("data", "max_length"),
    "max_in_flight": ("execution", "max_in_flight"),
    "save_steps": ("checkpoint", "save_every"),
    "state_dir": ("checkpoint", "state_dir"),
    "resume_from": ("checkpoint", "resume_from"),
    "report_to": ("reporting", "report_to"),
    "run_name": ("reporting", "run_name"),
    "log_dir": ("reporting", "log_dir"),
    "logging_steps": ("reporting", "logging_steps"),
    "record_histograms": ("reporting", "record_histograms"),
    "output_dir": ("output", "output_dir"),
    "output_root": ("output", "root_dir"),
    "output_enabled": ("output", "enabled"),
}

_CONFIG_PATH_ROUTES: tuple[tuple[str, ...], ...] = (
    ("train_dataset", "path"),
    ("valid_dataset", "path"),
    ("checkpoint", "state_dir"),
    ("checkpoint", "resume_from"),
    ("reporting", "log_dir"),
)


# ---------------------------------------------------------------------------
# Configuration files and path semantics
# ---------------------------------------------------------------------------


def _config_path(namespace: argparse.Namespace) -> Path | None:
    """Return the one selected config path and reject ambiguous spellings."""

    positional = getattr(namespace, "config_path", None)
    option = getattr(namespace, "config", None)
    if positional is not None and option is not None:
        raise ValueError("Provide the config path either positionally or with --config, not both.")
    selected = option if option is not None else positional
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


def _resolve_file_paths(settings: dict[str, Any], directory: Path) -> None:
    """Resolve file-owned paths relative to the configuration directory."""

    for route in _CONFIG_PATH_ROUTES:
        value = _nested_value(settings, route)
        if not isinstance(value, str) or not value.strip():
            continue
        path = Path(value).expanduser()
        if path.is_absolute():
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

    settings = load_yaml_config(path)
    if not isinstance(settings, dict):
        raise ValueError(f"Config {path} must contain a mapping.")
    result = deepcopy(settings)
    _resolve_file_paths(result, path.parent)
    return result


# ---------------------------------------------------------------------------
# Explicit command-line overlays
# ---------------------------------------------------------------------------


def resolve_sft_settings(namespace: argparse.Namespace) -> dict[str, Any]:
    """Merge defaults indirectly through ``SFTConfig``, file, then CLI.

    Argparse options that affect configuration use ``argparse.SUPPRESS``.
    Consequently only attributes actually present on ``namespace`` are
    overlaid, preserving all values explicitly supplied by YAML or JSON.
    """

    path = _config_path(namespace)
    settings = {} if path is None else load_sft_settings(path)
    for option, route in SFT_OPTION_ROUTES.items():
        if hasattr(namespace, option):
            _set_nested(settings, route, getattr(namespace, option))
    return settings


def build_sft_config(namespace: argparse.Namespace) -> SFTConfig:
    """Construct the existing public SFT configuration from merged settings."""

    return SFTConfig(**resolve_sft_settings(namespace))


def render_config(config: SFTConfig) -> str:
    """Serialize the effective typed configuration as stable, readable YAML."""

    return yaml.safe_dump(asdict(config), sort_keys=False, allow_unicode=True).rstrip()
