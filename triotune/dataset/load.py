"""Read raw rows before format-specific single-example preparation.

Supported sources are a mapping, a JSONL path, or an existing iterable.
This module parses the source structure; prepare.py validates algorithm fields,
tokenizes content, and applies EOS, masking, and sequence-length policies.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

from .images import resolve_image_paths


class _ImageRows:
    """Normalize on iteration while retaining the underlying replay semantics."""

    def __init__(self, source, base_dir):
        self.source = source
        self.base_dir = base_dir

    def __getattr__(self, name):
        # Keep provenance/fingerprint information visible to checkpoints.
        return getattr(self.source, name)

    def __iter__(self):
        for index, row in enumerate(self.source):
            yield (
                resolve_image_paths(row, base_dir=self.base_dir, location=f"Dataset row {index}")
                if isinstance(row, Mapping) else row
            )


class _IndexedImageRows(_ImageRows):
    """Retain random access only when the original source provides it."""

    def __len__(self):
        return len(self.source)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[position] for position in range(*index.indices(len(self)))]
        position = index if index >= 0 else len(self) + index
        row = self.source[index]
        return (resolve_image_paths(row, base_dir=self.base_dir, location=f"Dataset row {position}")
                if isinstance(row, Mapping) else row)


def load_rows(source: Any, *, base_dir: str | Path | None = None) -> Iterable[Mapping[str, Any]]:
    """Expose a source as an iterable of raw dataset rows.

    Args:
        source: One mapping, a JSONL path, or a dataset iterable such as HF Dataset.
        base_dir: Absolute base for relative images in memory. Files always use
            their own directory. Image bytes are not loaded here.

    Returns:
        A one-element tuple for a mapping, a lazy generator for a file, or
        a lazy view over an iterable. Non-mapping iterable rows are validated
        later by prepare. File contents are not collected into an in-memory list.

    Raises:
        ValueError: A JSONL line contains invalid JSON; includes path and line.
        TypeError: The source is unsupported or a JSONL row is not an object.

    Files are opened and checked during iteration. The returned file generator
    is single-pass; call this function again to reopen it. Existing iterators
    retain their original replay and consumption semantics.
    """

    if isinstance(source, Mapping):
        # Iterating a mapping yields keys, so wrap it to preserve the whole row.
        return (resolve_image_paths(source, base_dir=base_dir, location="Dataset row 0"),)
    if isinstance(source, (str, bytes)) or hasattr(source, "__fspath__"):
        path = Path(source).expanduser().resolve()

        def read_jsonl() -> Iterator[Mapping[str, Any]]:
            """Parse nonempty lines lazily and retain source locations in errors."""

            with path.open("r", encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, start=1):
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError as error:
                        raise ValueError(
                            f"Invalid JSONL at {path}:{line_number}."
                        ) from error
                    if not isinstance(row, Mapping):
                        raise TypeError(
                            f"JSONL row at {path}:{line_number} must be an object."
                        )
                    yield resolve_image_paths(
                        row, base_dir=path.parent, location=f"Dataset row at {path}:{line_number}"
                    )

        return read_jsonl()
    if isinstance(source, Iterable):
        if hasattr(source, "__len__") and hasattr(source, "__getitem__"):
            return _IndexedImageRows(source, base_dir)
        rows = _ImageRows(source, base_dir)
        return iter(rows) if iter(source) is source else rows
    raise TypeError("Dataset source must be a mapping, JSONL path, or iterable.")
