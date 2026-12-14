"""Validated ``dataset_info.json`` registrations for reusable data sources."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

_ALLOWED_KEYS = {
    "dataset_name",
    "dataset_path",
    "hf_dataset_id",
    "ms_dataset_id",
    "hf_revision",
    "ms_revision",
    "default_subset",
    "default_split",
    "subsets",
    "format",
    "formatting",
    "columns",
    "tags",
    "help",
    "huge_dataset",
    "eval_only",
}


@dataclass(frozen=True, slots=True)
class DatasetRegistration:
    """One registry record with optional provider-specific identities."""

    dataset_name: str | None = None
    dataset_path: str | None = None
    hf_dataset_id: str | None = None
    ms_dataset_id: str | None = None
    hf_revision: str | None = None
    ms_revision: str | None = None
    default_subset: str | None = None
    default_split: str = "train"
    format: str = "auto"
    columns: dict[str, str] = field(default_factory=dict)
    subsets: tuple[dict[str, Any], ...] = ()
    tags: tuple[str, ...] = ()
    help: str | None = None
    huge_dataset: bool = False
    registry_path: str | None = None
    eval_only: bool = False

    def for_subset(self, subset: str | None) -> DatasetRegistration:
        """Apply exact subset-level format, columns and split defaults."""

        if subset is None:
            return self
        for item in self.subsets:
            name = item.get("name", item.get("subset"))
            if name != subset:
                continue
            columns = {**self.columns, **dict(item.get("columns") or {})}
            return replace(
                self,
                default_subset=item.get("subset", subset),
                default_split=item.get("default_split", item.get("split", self.default_split)),
                format=item.get("format", item.get("formatting", self.format)),
                columns=columns,
            )
        return self


class DatasetRegistry:
    """Exact alias and provider-ID indexes assembled from JSON files."""

    def __init__(self) -> None:
        self.entries: list[DatasetRegistration] = []
        self.aliases: dict[str, DatasetRegistration] = {}
        self.hf_ids: dict[str, DatasetRegistration] = {}
        self.ms_ids: dict[str, DatasetRegistration] = {}
        self.paths: dict[str, DatasetRegistration] = {}
        self.loaded_files: list[str] = []

    def add(self, registration: DatasetRegistration) -> None:
        for mapping, key, kind in (
            (self.aliases, registration.dataset_name, "dataset_name"),
            (self.hf_ids, registration.hf_dataset_id, "hf_dataset_id"),
            (self.ms_ids, registration.ms_dataset_id, "ms_dataset_id"),
            (self.paths, registration.dataset_path, "dataset_path"),
        ):
            if key is None:
                continue
            if key in mapping:
                raise ValueError(f"Duplicate {kind} {key!r} in dataset registry.")
            mapping[key] = registration
        self.entries.append(registration)

    def find(self, source: str) -> DatasetRegistration | None:
        """Return only exact alias, ID or normalized local-path matches."""

        result = self.aliases.get(source) or self.hf_ids.get(source) or self.ms_ids.get(source)
        if result is not None:
            return result
        try:
            normalized = str(Path(source).expanduser().resolve())
        except OSError:
            return None
        return self.paths.get(normalized)


def _string(value: Any, *, field_name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string.")
    return value.strip()


def _registration(record: Any, *, path: Path) -> DatasetRegistration:
    if not isinstance(record, dict):
        raise ValueError(f"Dataset registrations in {path} must be objects.")
    unknown = sorted(set(record).difference(_ALLOWED_KEYS))
    if unknown:
        raise ValueError(f"Unknown dataset registration fields in {path}: {', '.join(unknown)}.")
    eval_only = record.get("eval_only", False)
    if type(eval_only) is not bool:
        raise ValueError(f"eval_only in {path} must be a boolean.")
    identities = [record.get(key) for key in ("dataset_path", "hf_dataset_id", "ms_dataset_id")]
    if not any(identities):
        raise ValueError(
            f"A registration in {path} needs dataset_path, hf_dataset_id or ms_dataset_id."
        )
    dataset_path = _string(record.get("dataset_path"), field_name="dataset_path")
    if dataset_path is not None:
        candidate = Path(dataset_path).expanduser()
        if not candidate.is_absolute():
            candidate = path.parent / candidate
        dataset_path = str(candidate.resolve())
    columns = record.get("columns") or {}
    if not isinstance(columns, dict) or any(
        not isinstance(key, str) or not isinstance(value, str) for key, value in columns.items()
    ):
        raise ValueError(f"columns in {path} must map strings to strings.")
    subsets = record.get("subsets") or []
    if not isinstance(subsets, list) or any(not isinstance(item, (str, dict)) for item in subsets):
        raise ValueError(f"subsets in {path} must be a list of strings or objects.")
    normalized_subsets = tuple(
        {"name": item, "subset": item} if isinstance(item, str) else dict(item)
        for item in subsets
    )
    tags = record.get("tags") or []
    if not isinstance(tags, list) or any(not isinstance(tag, str) for tag in tags):
        raise ValueError(f"tags in {path} must be a list of strings.")
    return DatasetRegistration(
        dataset_name=_string(record.get("dataset_name"), field_name="dataset_name"),
        dataset_path=dataset_path,
        hf_dataset_id=_string(record.get("hf_dataset_id"), field_name="hf_dataset_id"),
        ms_dataset_id=_string(record.get("ms_dataset_id"), field_name="ms_dataset_id"),
        hf_revision=_string(record.get("hf_revision"), field_name="hf_revision"),
        ms_revision=_string(record.get("ms_revision"), field_name="ms_revision"),
        default_subset=_string(record.get("default_subset"), field_name="default_subset"),
        default_split=_string(record.get("default_split", "train"), field_name="default_split") or "train",
        format=_string(record.get("format", record.get("formatting", "auto")), field_name="format") or "auto",
        columns=dict(columns),
        subsets=normalized_subsets,
        tags=tuple(tags),
        help=_string(record.get("help"), field_name="help"),
        huge_dataset=bool(record.get("huge_dataset", False)),
        registry_path=str(path),
        eval_only=eval_only,
    )


def register_dataset_info(
    path: str | Path,
    registry: DatasetRegistry | None = None,
    *,
    include_eval_only: bool = False,
) -> DatasetRegistry:
    """Validate a registry file and index the records visible to the caller."""

    registry = registry or DatasetRegistry()
    source = Path(path).expanduser().resolve()
    try:
        document = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid dataset registry JSON in {source}.") from error
    if not isinstance(document, list):
        raise ValueError(f"Dataset registry {source} must contain a JSON list.")
    registrations = [_registration(record, path=source) for record in document]
    for item in registrations:
        if include_eval_only or not item.eval_only:
            registry.add(item)
    registry.loaded_files.append(str(source))
    return registry


def load_dataset_registry(
    paths: list[str] | tuple[str, ...] = (), *, include_eval_only: bool = False,
) -> DatasetRegistry:
    """Load the built-in registry followed by explicitly supplied registries."""

    registry = DatasetRegistry()
    built_in = Path(__file__).with_name("data") / "dataset_info.json"
    if built_in.is_file():
        register_dataset_info(built_in, registry, include_eval_only=include_eval_only)
    for path in paths:
        register_dataset_info(path, registry)
    return registry


__all__ = [
    "DatasetRegistration",
    "DatasetRegistry",
    "load_dataset_registry",
    "register_dataset_info",
]
