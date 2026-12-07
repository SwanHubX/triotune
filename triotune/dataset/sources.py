"""Load replayable local and Hugging Face dataset sources.

This module owns source I/O, split selection, deterministic shuffling, example
limits, and the small Alpaca-to-prompt/completion normalization. Tokenization,
masking, batching, and PyTRIO requests remain trainer responsibilities.
"""

from __future__ import annotations

import json
import random
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from ..api.cli_args import DatasetConfig


def _normalize_row(row: Mapping[str, Any], *, location: str) -> dict[str, Any]:
    """Copy one native row or add prompt/completion fields for Alpaca data."""

    result = dict(row)
    if "prompt" in result or not {"instruction", "output"}.issubset(result):
        return result
    instruction = result["instruction"]
    output = result["output"]
    supplied_input = result.get("input", "")
    if not isinstance(instruction, str) or not isinstance(output, str):
        raise TypeError(f"{location} Alpaca instruction and output must be strings.")
    if supplied_input is not None and not isinstance(supplied_input, str):
        raise TypeError(f"{location} Alpaca input must be a string or null.")
    result["prompt"] = (
        instruction if not supplied_input else f"{instruction}\n\n{supplied_input}"
    )
    result["completion"] = output
    return result


def _load_local(path: Path, split: str) -> list[dict[str, Any]]:
    """Read a JSON array/object or JSONL file into a replayable row list."""

    if path.suffix.lower() in {".jsonl", ".ndjson"}:
        rows: list[Any] = []
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as error:
                    raise ValueError(f"Invalid JSONL at {path}:{line_number}.") from error
    else:
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid JSON in {path}.") from error
        if isinstance(document, Mapping) and isinstance(document.get(split), list):
            rows = document[split]
        elif isinstance(document, list):
            rows = document
        else:
            rows = [document]

    normalized: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise TypeError(f"Dataset row {index} in {path} must be an object.")
        normalized.append(_normalize_row(row, location=f"Dataset row {index}"))
    return normalized


def _load_hugging_face(source: DatasetConfig) -> Iterable[Mapping[str, Any]]:
    """Load one named Hub dataset split through the optional datasets backend."""

    from datasets import load_dataset

    dataset = load_dataset(source.path, split=source.split, **source.loader_options)
    if source.shuffle:
        dataset = dataset.shuffle(seed=source.seed)
    if source.max_examples is not None:
        dataset = dataset.select(range(min(source.max_examples, len(dataset))))
    if {"instruction", "output"}.issubset(getattr(dataset, "column_names", ())):
        dataset = dataset.map(lambda row: _normalize_row(row, location="Dataset row"))
    return dataset


def load_dataset_source(
    source: DatasetConfig | None,
    *,
    default_seed: int | None = None,
) -> Iterable[Mapping[str, Any]] | None:
    """Materialize a configured local or Hugging Face source.

    Args:
        source: Public dataset configuration, or ``None`` for no dataset.
        default_seed: Training seed used when dataset shuffle has no own seed.

    Returns:
        A replayable local list or Hugging Face Dataset. Native TrioTune rows
        are copied unchanged; Alpaca rows additionally receive ``prompt`` and
        ``completion`` fields.

    Raises:
        ValueError: The path is missing or the selected source is empty.
        FileNotFoundError: A local JSON/JSONL-looking path does not exist.
        TypeError: A local row is not an object or Alpaca fields are invalid.
    """

    if source is None:
        return None
    if source.path is None:
        raise ValueError("dataset.path is required.")
    path = Path(source.path).expanduser()
    local_suffix = path.suffix.lower() in {".json", ".jsonl", ".ndjson"}
    if path.exists():
        rows = _load_local(path, source.split)
        if source.shuffle:
            random.Random(
                source.seed if source.seed is not None else default_seed
            ).shuffle(rows)
        if source.max_examples is not None:
            rows = rows[: source.max_examples]
        dataset: Iterable[Mapping[str, Any]] = rows
    elif local_suffix or path.is_absolute():
        raise FileNotFoundError(f"Dataset file does not exist: {path}")
    else:
        # DatasetConfig's own seed wins; pass the training seed only as its
        # documented fallback without mutating the caller's configuration.
        resolved = DatasetConfig(
            path=source.path,
            split=source.split,
            max_examples=source.max_examples,
            shuffle=source.shuffle,
            seed=source.seed if source.seed is not None else default_seed,
            loader_options=dict(source.loader_options),
        )
        dataset = _load_hugging_face(resolved)
    if hasattr(dataset, "__len__") and len(dataset) == 0:  # type: ignore[arg-type]
        raise ValueError(f"Dataset {source.path} must contain at least one row.")
    return dataset
