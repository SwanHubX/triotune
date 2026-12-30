"""Safe model and adapter validation plus transactional directory helpers."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from .errors import WeightsArtifactError


def validate_adapter_directory(adapter_path: str | os.PathLike[str]) -> tuple[Path, dict[str, Any], Path]:
    """Validate the standard PEFT adapter files without loading tensor data."""

    root = Path(adapter_path).expanduser().resolve()
    config_path = root / "adapter_config.json"
    weight_path = root / "adapter_model.safetensors"
    if not root.is_dir() or not config_path.is_file() or not weight_path.is_file():
        raise WeightsArtifactError(
            f"Adapter directory {root} must contain adapter_config.json and adapter_model.safetensors."
        )
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise WeightsArtifactError(f"Adapter configuration is invalid: {config_path}") from error
    if not isinstance(config, dict):
        raise WeightsArtifactError(f"Adapter configuration must be a JSON object: {config_path}")
    return root, config, weight_path


def validate_model_directory(model_path: str | os.PathLike[str]) -> Path:
    """Require a Transformers config and at least one safe weight file."""

    root = Path(model_path).expanduser().resolve()
    if not root.is_dir() or not (root / "config.json").is_file():
        raise WeightsArtifactError(f"Model directory must contain config.json: {root}")
    index_path = root / "model.safetensors.index.json"
    if index_path.is_file():
        try:
            index = json.loads(index_path.read_text(encoding="utf-8"))
            weight_map = index["weight_map"]
            if not isinstance(weight_map, dict) or not weight_map:
                raise ValueError("weight_map must be a non-empty object")
            shard_names = set(weight_map.values())
            if any(
                not isinstance(name, str)
                or Path(name).name != name
                or name in {".", ".."}
                for name in shard_names
            ):
                raise ValueError("weight_map contains an unsafe shard path")
            weights = [root / name for name in shard_names]
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            raise WeightsArtifactError(f"Model weight index is invalid: {index_path}") from error
    else:
        weights = list(root.glob("model*.safetensors"))
    if not weights or any(not path.is_file() for path in weights):
        raise WeightsArtifactError(f"Model directory has no complete safetensors weights: {root}")
    return root


def copy_model_sidecars(source: Path, destination: Path, *, model_type: str | None = None) -> None:
    """Copy tokenizer, processor, generation, and chat-template metadata."""

    for item in source.iterdir():
        if item.is_file() and (
            item.name.startswith(("tokenizer", "special_tokens_map", "added_tokens"))
            or item.name.startswith(("processor", "preprocessor", "generation_config"))
            or item.name in {"chat_template.jinja", "vocab.json", "merges.txt"}
        ):
            shutil.copy2(item, destination / item.name)

    if model_type == "qwen4_moe":
        # The model's tokenizer and processor configs reference these local
        # modules. Copy them and the vocabulary without importing any code.
        for name in (
            "encoding_qwen4.py", "processing_qwen4.py", "qwen4_detector.py",
            "tokenization_qwen4.py", "tiktoken.model", "video_preprocessor_config.json",
            "tokenizer-compat/chat_template.jinja", "tokenizer-compat/merges.txt",
            "tokenizer-compat/tokenizer.json", "tokenizer-compat/tokenizer_config.json",
            "tokenizer-compat/vocab.json",
        ):
            item = source / name
            if item.is_file():
                target = destination / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(item, target)


def temporary_output(output_path: str | os.PathLike[str]) -> tuple[Path, Path]:
    """Create a sibling work directory while refusing accidental replacement."""

    destination = Path(output_path).expanduser().resolve()
    if destination.exists():
        raise WeightsArtifactError(f"Output path already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}.", dir=destination.parent))
    return staging, destination


def commit_output(staging: Path, destination: Path) -> Path:
    """Validate a complete directory and atomically expose it at destination."""

    if destination.exists():
        raise WeightsArtifactError(f"Output path appeared during build: {destination}")
    staging.replace(destination)
    return destination
