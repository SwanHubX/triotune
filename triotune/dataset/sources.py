"""Resolve, load and normalize local, Hugging Face and ModelScope datasets."""

from __future__ import annotations

import importlib.util
import json
import random
from bisect import bisect_right
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal

from ..api.cli_args import DatasetConfig, DatasetSourcesConfig
from .images import _SourceRow, normalize_messages, resolve_image_paths
from .registry import DatasetRegistration, DatasetRegistry, load_dataset_registry
from .syntax import HubName, parse_dataset_reference

_DATASET_CONVERTERS: dict[str, Any] = {}
_IMPORTED_DATASET_PLUGINS: set[str] = set()


def register_dataset_converter(name: str):
    """Register an explicitly imported row converter by stable format name."""

    if not isinstance(name, str) or not name.strip():
        raise ValueError("Dataset converter names must be non-empty strings.")
    normalized = name.strip().lower()

    def decorator(function):
        if normalized in _DATASET_CONVERTERS:
            raise ValueError(f"Dataset converter {normalized!r} is already registered.")
        if not callable(function):
            raise TypeError("A dataset converter must be callable.")
        _DATASET_CONVERTERS[normalized] = function
        return function

    return decorator


def _import_dataset_plugin(path: str) -> None:
    source = Path(path).expanduser().resolve()
    if str(source) in _IMPORTED_DATASET_PLUGINS:
        return
    if not source.is_file():
        raise FileNotFoundError(f"Dataset plugin does not exist: {source}")
    module_name = f"triotune_dataset_plugin_{abs(hash(str(source)))}"
    spec = importlib.util.spec_from_file_location(module_name, source)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import dataset plugin: {source}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _IMPORTED_DATASET_PLUGINS.add(str(source))


@dataclass(frozen=True, slots=True)
class DatasetProvenance:
    """Sanitized facts describing one resolved and prepared dataset."""

    role: Literal["train", "validation", "test"]
    registration: Literal["direct", "registry"]
    registry_path: str | None
    dataset_name: str | None
    provider: HubName
    dataset_id: str
    subset: str | None
    split: str
    requested_revision: str | None
    resolved_revision: str | None
    format: str
    rows_before_filter: int | None
    filtered_rows: int
    rows: int | None


@dataclass(frozen=True, slots=True)
class LoadedDataset:
    data: Iterable[Mapping[str, Any]]
    provenance: DatasetProvenance


@dataclass(frozen=True, slots=True)
class DatasetBundle:
    train: Iterable[Mapping[str, Any]] | None
    validation: Iterable[Mapping[str, Any]] | None
    test: Iterable[Mapping[str, Any]] | None
    provenance: dict[str, tuple[DatasetProvenance, ...]]
    registry_files: tuple[str, ...] = ()


class DatasetCollection(Sequence[Mapping[str, Any]]):
    """Replayable, sized view over one or more map-style datasets."""

    def __init__(self, datasets: Sequence[Any], provenance: Sequence[DatasetProvenance]):
        self.datasets = tuple(datasets)
        self.provenance = tuple(provenance)
        total = 0
        ends = []
        for dataset in self.datasets:
            total += len(dataset)
            ends.append(total)
        self._ends = tuple(ends)

    def __len__(self) -> int:
        return self._ends[-1] if self._ends else 0

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[position] for position in range(*index.indices(len(self)))]
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        owner = bisect_right(self._ends, index)
        start = 0 if owner == 0 else self._ends[owner - 1]
        return self.datasets[owner][index - start]

    def __iter__(self) -> Iterator[Mapping[str, Any]]:
        for dataset in self.datasets:
            yield from dataset


def dataset_provenance_metadata(train_dataset: object, eval_dataset: object) -> dict[str, Any]:
    """Return JSON-safe resolved source metadata for experiment backends."""

    return {
        "train": [asdict(item) for item in getattr(train_dataset, "provenance", ())],
        "validation": [asdict(item) for item in getattr(eval_dataset, "provenance", ())],
    }


def _normalize_messages(value: Any, *, location: str) -> list[dict[str, Any]]:
    return normalize_messages(value, location=location)


def _sharegpt_messages(row: Mapping[str, Any]) -> list[dict[str, Any]]:
    conversations = row.get("conversations", row.get("conversation"))
    if not isinstance(conversations, (list, tuple)) or not conversations:
        raise TypeError("ShareGPT data needs a non-empty conversations list.")
    if all(isinstance(item, Mapping) and ("from" in item or "role" in item) for item in conversations):
        return _normalize_messages(conversations, location="conversations")
    messages: list[dict[str, Any]] = []
    system = row.get("system")
    if isinstance(system, str) and system:
        messages.append({"role": "system", "content": system})
    for index, turn in enumerate(conversations):
        if not isinstance(turn, Mapping):
            raise TypeError(f"conversation[{index}] must be an object.")
        human = turn.get("human")
        assistant = turn.get("assistant")
        if not isinstance(human, str) or not isinstance(assistant, str):
            raise TypeError("ShareGPT human and assistant values must be strings.")
        messages.extend(
            (
                {"role": "user", "content": human},
                {"role": "assistant", "content": assistant},
            )
        )
    return messages


def _apply_columns(row: Mapping[str, Any], columns: Mapping[str, str]) -> dict[str, Any]:
    result = dict(row)
    for source, target in columns.items():
        if source not in row:
            continue
        if target in {"_", "-"}:
            result.pop(source, None)
            continue
        if target in result and target != source:
            raise ValueError(f"Column mapping {source!r} -> {target!r} would overwrite an existing field.")
        result[target] = result.pop(source)
    return result


def _detect_format(row: Mapping[str, Any]) -> str:
    if "input_ids" in row:
        return "pretokenized"
    # OPSD rows intentionally keep problem/reference solution as separate
    # fields. Preserve this native shape so algorithm specific validation can
    # inspect both fields without forcing a generic prompt/completion format.
    if "problem" in row and "solution" in row:
        return "native"
    if "chosen" in row and "rejected" in row:
        return "preference"
    if "conversations" in row or "conversation" in row:
        return "sharegpt"
    if "messages" in row:
        return "messages"
    if "instruction" in row and "output" in row:
        return "alpaca"
    if "prompt" in row and "completion" in row:
        return "prompt_completion"
    if "query" in row and "response" in row:
        return "response"
    if "text" in row or "content" in row:
        return "text"
    if "prompt" in row or "query" in row:
        return "prompt"
    raise ValueError("Cannot infer dataset format; set format and columns explicitly.")


def _normalize_row(
    row: Mapping[str, Any],
    *,
    format_name: str,
    columns: Mapping[str, str],
    location: str,
) -> dict[str, Any]:
    result = _apply_columns(row, columns)
    selected = _detect_format(result) if format_name == "auto" else format_name.lower()
    if selected in {"native", "messages", "openai"}:
        if "messages" in result and not isinstance(result["messages"], str):
            result["messages"] = _normalize_messages(
                result["messages"], location=f"{location}.messages"
            )
        return result
    if selected == "sharegpt":
        result["messages"] = _sharegpt_messages(result)
        return result
    if selected == "alpaca":
        instruction = result.get("instruction", result.get("prompt"))
        output = result.get("output", result.get("response", result.get("completion")))
        supplied_input = result.get("input", result.get("query", ""))
        if not isinstance(instruction, str) or not isinstance(output, str):
            raise TypeError(f"{location} Alpaca instruction and output must be strings.")
        if supplied_input is not None and not isinstance(supplied_input, str):
            raise TypeError(f"{location} Alpaca input must be a string or null.")
        result["prompt"] = instruction if not supplied_input else f"{instruction}\n\n{supplied_input}"
        result["completion"] = output
        return result
    if selected in {"response", "query_response"}:
        prompt = result.get("query", result.get("prompt"))
        response = result.get("response", result.get("answer"))
        if not isinstance(prompt, str) or not isinstance(response, str):
            raise TypeError(f"{location} query and response must be strings.")
        result["prompt"], result["completion"] = prompt, response
        return result
    if selected == "prompt_completion":
        for key in ("prompt", "completion"):
            value = result.get(key)
            if isinstance(value, (list, tuple)):
                result[key] = _normalize_messages(value, location=f"{location}.{key}")
            elif not isinstance(value, str):
                raise TypeError(f"{location}.{key} must be text or a message list.")
        return result
    if selected == "preference":
        prompt = result.get("messages", result.get("prompt", result.get("query")))
        if prompt is None or "chosen" not in result or "rejected" not in result:
            raise ValueError(f"{location} preference data needs messages/prompt, chosen and rejected.")
        result["messages"] = prompt
        if isinstance(prompt, (list, tuple)):
            result["messages"] = _normalize_messages(prompt, location=f"{location}.messages")
        return result
    if selected == "prompt":
        prompt = result.get("messages", result.get("prompt", result.get("query")))
        if prompt is None:
            raise ValueError(f"{location} prompt data needs messages, prompt or query.")
        result["messages"] = (
            _normalize_messages(prompt, location=f"{location}.messages")
            if isinstance(prompt, (list, tuple)) else prompt
        )
        return result
    if selected == "text":
        text = result.get("text", result.get("content"))
        if not isinstance(text, str):
            raise TypeError(f"{location} text content must be a string.")
        result["text"] = text
        return result
    if selected == "pretokenized":
        if "input_ids" not in result or not any(key in result for key in ("labels", "loss_mask")):
            raise ValueError(f"{location} pretokenized data needs input_ids and labels/loss_mask.")
        return result
    converter = _DATASET_CONVERTERS.get(selected)
    if converter is not None:
        converted = converter(dict(result))
        if not isinstance(converted, Mapping):
            raise TypeError(f"Dataset converter {selected!r} must return a mapping.")
        return dict(converted)
    raise ValueError(f"Unsupported dataset format: {format_name!r}.")


def _load_local(path: Path, split: str) -> Any:
    if path.is_dir():
        files = sorted(
            item
            for item in path.rglob("*")
            if item.is_file() and item.suffix.lower()
            in {".json", ".jsonl", ".ndjson", ".csv", ".parquet", ".arrow", ".txt"}
        )
        if not files:
            raise ValueError(f"Dataset directory contains no supported data files: {path}")
        rows = []
        for item in files:
            for index, row in enumerate(_load_local(item, split)):
                rows.append(row if isinstance(row, _SourceRow) else _SourceRow(
                    row, base_dir=item.parent, location=f"Dataset row {index} in {item}"
                ))
        return rows
    suffix = path.suffix.lower()
    if suffix in {".csv", ".parquet", ".arrow", ".txt"}:
        from datasets import load_dataset

        builder = {".txt": "text"}.get(suffix, suffix.lstrip("."))
        return load_dataset(builder, data_files={split: str(path)}, split=split)
    if suffix in {".jsonl", ".ndjson"}:
        rows: list[Any] = []
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    rows.append(_SourceRow(
                        row, base_dir=path.parent, location=f"Dataset row at {path}:{line_number}"
                    ) if isinstance(row, Mapping) else row)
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
    result = []
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise TypeError(f"Dataset row {index} in {path} must be an object.")
        result.append(_SourceRow(
            row, base_dir=path.parent,
            location=getattr(row, "location", f"Dataset row {index} in {path}")
        ))
    return result


def _load_hugging_face(config: DatasetConfig, dataset_id: str):
    from datasets import load_dataset

    options = dict(config.loader_options)
    reserved = {"path", "name", "split", "revision"}.intersection(options)
    if reserved:
        raise ValueError("loader_options must not override " + ", ".join(sorted(reserved)) + ".")
    return load_dataset(
        dataset_id,
        name=config.subset,
        split=config.split,
        revision=config.revision,
        **options,
    )


def _load_modelscope(config: DatasetConfig, dataset_id: str):
    """Use MsDataset when available, with a standard-repository fallback."""

    try:
        from modelscope import MsDataset
    except (ImportError, RuntimeError):
        from datasets import load_dataset
        from modelscope_hub import HubApi

        snapshot = HubApi().download_repo(dataset_id, "dataset", revision=config.revision)
        return load_dataset(
            str(snapshot),
            name=config.subset,
            split=config.split,
            **config.loader_options,
        )
    kwargs = dict(config.loader_options)
    if config.revision is not None:
        kwargs["version"] = config.revision
    dataset = MsDataset.load(
        dataset_name=dataset_id,
        subset_name=config.subset,
        split=config.split,
        **kwargs,
    )
    return dataset.to_hf_dataset() if hasattr(dataset, "to_hf_dataset") else dataset


def _length(value: Any) -> int | None:
    try:
        return len(value)
    except (TypeError, OSError, RuntimeError, ValueError):
        return None


def _map_rows(
    dataset: Any, *, format_name: str, columns: Mapping[str, str], strict: bool,
    include_source_rows: bool = False,
    base_dir: str | Path | None = None,
):
    before = _length(dataset)

    def normalize(row, index=None):
        location = getattr(row, "location", "Dataset row" if index is None else f"Dataset row {index}")
        result = _normalize_row(row, format_name=format_name, columns=columns, location=location)
        result = resolve_image_paths(
            result, base_dir=getattr(row, "base_dir", base_dir), location=location
        )
        if include_source_rows:
            if "_triotune_source_row" in result:
                raise ValueError(f"{location} uses reserved field _triotune_source_row.")
            result["_triotune_source_row"] = {"index": index, "fields": dict(row)}
        return result

    if hasattr(dataset, "map") and hasattr(dataset, "column_names") and strict:
        dataset = dataset.map(
            normalize, with_indices=True,
            desc="Normalizing TrioTune dataset",
        )
        return dataset, before, 0
    normalized = []
    filtered = 0
    for index, row in enumerate(dataset):
        if not isinstance(row, Mapping):
            if strict:
                raise TypeError(f"Dataset row {index} must be an object.")
            filtered += 1
            continue
        try:
            normalized.append(normalize(row, index))
        except (KeyError, TypeError, ValueError):
            if strict:
                raise
            filtered += 1
    return normalized, before, filtered



class _LocatedDataset(Sequence):
    """Retain source indices around Arrow map/select without adding data columns."""

    def __init__(self, dataset, *, base_dir=None, location="Dataset row", indices=None):
        self.dataset = dataset
        self.base_dir = base_dir
        self.location = location
        self.indices = range(len(dataset)) if indices is None else indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return self.select(range(*index.indices(len(self))))
        original = self.indices[index]
        return _SourceRow(self.dataset[original], base_dir=self.base_dir,
                          location=f"{self.location} {original}")

    def select(self, indices):
        return _LocatedDataset(self.dataset, base_dir=self.base_dir, location=self.location,
                               indices=[self.indices[index] for index in indices])

    def shuffle(self, *, seed):
        indices = list(range(len(self)))
        random.Random(seed).shuffle(indices)
        return self.select(indices)

    def __getattr__(self, name):
        return getattr(self.dataset, name)

def _select_rows(dataset: Any, config: DatasetConfig, *, default_seed: int):
    seed = config.seed if config.seed is not None else default_seed
    if config.shuffle:
        if hasattr(dataset, "shuffle"):
            dataset = dataset.shuffle(seed=seed)
        else:
            dataset = list(dataset)
            random.Random(seed).shuffle(dataset)
    if config.sample is not None:
        size = _length(dataset)
        if size is None:
            from itertools import islice

            dataset = list(islice(dataset, config.sample))
        else:
            count = min(config.sample, size)
            dataset = dataset.select(range(count)) if hasattr(dataset, "select") else dataset[:count]
    return dataset


def _resolve_config(
    source: DatasetConfig,
    *,
    registry: DatasetRegistry,
    default_hub: Literal["huggingface", "modelscope"],
) -> tuple[DatasetConfig, str, HubName, DatasetRegistration | None]:
    if source.source is None:
        raise ValueError("dataset.source is required.")
    explicit_prefix = source.source.startswith(("hf::", "ms::"))
    parsed = parse_dataset_reference(source.source, default_hub=source.hub or default_hub)
    if source.hub is not None and explicit_prefix:
        expected = (
            "hf::"
            if source.hub == "huggingface"
            else "ms::"
            if source.hub == "modelscope"
            else ""
        )
        if expected and not source.source.startswith(expected):
            raise ValueError("Dataset source prefix conflicts with its explicit hub field.")
    registration = registry.find(parsed.source)
    provider = parsed.hub
    if registration is None and provider != "local":
        local_hint = Path(parsed.source).expanduser()
        if (
            local_hint.is_absolute()
            or parsed.source.startswith(".")
            or local_hint.suffix.lower()
            in {".json", ".jsonl", ".ndjson", ".csv", ".parquet", ".arrow", ".txt"}
        ):
            raise FileNotFoundError(f"Dataset file does not exist: {local_hint}")
    dataset_id = parsed.source
    subset = source.subset or parsed.subset
    sample = source.sample if source.sample is not None else parsed.sample
    revision = source.revision
    split = source.split
    format_name = source.format
    columns: dict[str, str] = {}
    if registration is not None:
        registration = registration.for_subset(subset)
        subset = subset or registration.default_subset
        if not source._split_explicit:
            split = registration.default_split
        if format_name == "auto":
            format_name = registration.format
        columns.update(registration.columns)
        if registration.dataset_path is not None and not registration.hf_dataset_id and not registration.ms_dataset_id:
            provider, dataset_id = "local", registration.dataset_path
        elif provider == "huggingface":
            if registration.hf_dataset_id is None:
                name = registration.dataset_name or parsed.source
                raise ValueError(
                    f"Dataset {name!r} has no Hugging Face ID; use 'ms::{name}' for ModelScope."
                )
            dataset_id = registration.hf_dataset_id
            revision = revision or registration.hf_revision
        else:
            if registration.ms_dataset_id is None:
                name = registration.dataset_name or parsed.source
                raise ValueError(
                    f"Dataset {name!r} has no ModelScope ID; use 'hf::{name}' for Hugging Face."
                )
            dataset_id = registration.ms_dataset_id
            revision = revision or registration.ms_revision
    columns.update(source.columns)
    resolved = replace(
        source,
        source=dataset_id,
        hub=provider,
        subset=subset,
        split=split,
        revision=revision,
        sample=sample,
        format=format_name,
        columns=columns,
    )
    return resolved, dataset_id, provider, registration


def load_registered_dataset(
    source: DatasetConfig | Mapping[str, Any] | str,
    *,
    role: Literal["train", "validation", "test"] = "train",
    registry: DatasetRegistry | None = None,
    default_hub: Literal["huggingface", "modelscope"] = "huggingface",
    default_seed: int = 42,
    strict: bool = True,
    columns: Mapping[str, str] | None = None,
    include_source_rows: bool = False,
    base_dir: str | Path | None = None,
) -> LoadedDataset:
    """Resolve, load, normalize and sample one configured dataset.

    Standalone policy commands can retain the original payload and row index
    under the reserved _triotune_source_row key before selection or shuffling.
    Local images use their data file's directory; Hub images with relative paths
    require an explicit absolute base_dir. Loading never fetches image bytes.
    """

    if isinstance(source, str):
        source = DatasetConfig(source=source)
    elif isinstance(source, Mapping):
        source = DatasetConfig(**dict(source))
    if not isinstance(source, DatasetConfig):
        raise TypeError("source must be a string, mapping or DatasetConfig.")
    registry = registry or load_dataset_registry()
    config, dataset_id, provider, registration = _resolve_config(
        source, registry=registry, default_hub=default_hub
    )
    all_columns = dict(columns or {})
    all_columns.update(config.columns)
    if provider == "local":
        path = Path(dataset_id).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Dataset file does not exist: {path}")
        raw = _load_local(path, config.split)
    elif provider == "huggingface":
        raw = _load_hugging_face(config, dataset_id)
    else:
        raw = _load_modelscope(config, dataset_id)
    format_name = config.format
    if include_source_rows and format_name == "auto":
        format_name = "native"
    normalized, before, filtered = _map_rows(
        raw,
        format_name=format_name,
        columns=all_columns,
        strict=strict,
        include_source_rows=include_source_rows,
        base_dir=path.parent if provider == "local" and path.is_file() else base_dir,
    )
    if hasattr(normalized, "map") and hasattr(normalized, "column_names"):
        normalized = _LocatedDataset(
            normalized, base_dir=path.parent if provider == "local" and path.is_file() else base_dir,
            location=f"Dataset row in {dataset_id}",
        )
    normalized = _select_rows(normalized, config, default_seed=default_seed)
    rows = _length(normalized)
    if rows == 0:
        raise ValueError(f"Dataset {dataset_id} must contain at least one valid row.")
    provenance = DatasetProvenance(
        role=role,
        registration="registry" if registration is not None else "direct",
        registry_path=None if registration is None else registration.registry_path,
        dataset_name=None if registration is None else registration.dataset_name,
        provider=provider,
        dataset_id=dataset_id,
        subset=config.subset,
        split=config.split,
        requested_revision=source.revision,
        resolved_revision=config.revision,
        format=config.format if config.format != "auto" else "auto-detected",
        rows_before_filter=before,
        filtered_rows=filtered,
        rows=rows,
    )
    return LoadedDataset(normalized, provenance)


def _collection(items: Sequence[LoadedDataset]) -> DatasetCollection | None:
    if not items:
        return None
    return DatasetCollection([item.data for item in items], [item.provenance for item in items])


def _split_collection(dataset: DatasetCollection, ratio: float, seed: int):
    indexes = list(range(len(dataset)))
    random.Random(seed).shuffle(indexes)
    validation_size = max(1, int(len(indexes) * ratio))
    validation_indexes = set(indexes[:validation_size])
    train = [dataset[index] for index in range(len(dataset)) if index not in validation_indexes]
    validation = [dataset[index] for index in range(len(dataset)) if index in validation_indexes]
    if not train:
        raise ValueError("split_dataset_ratio leaves no training rows.")
    return train, validation


def load_dataset_bundle(config: DatasetSourcesConfig, *, seed: int | None = None) -> DatasetBundle:
    """Load all configured roles through one registry and provider pipeline."""

    if not isinstance(config, DatasetSourcesConfig):
        raise TypeError("config must be a DatasetSourcesConfig.")
    registry = load_dataset_registry(tuple(config.dataset_info))
    for plugin in config.dataset_plugins:
        _import_dataset_plugin(plugin)
    effective_seed = config.dataset_seed if seed is None else seed

    def load_role(name: str, role: Literal["train", "validation", "test"]):
        return [
            load_registered_dataset(
                source,
                role=role,
                registry=registry,
                default_hub=config.default_hub,
                default_seed=effective_seed,
                strict=config.dataset_strict,
                columns=config.dataset_columns,
                base_dir=config.media.base_dir,
            )
            for source in getattr(config, name)
        ]

    train_items = load_role("train_dataset", "train")
    valid_items = load_role("valid_dataset", "validation")
    test_items = load_role("test_dataset", "test")
    train = _collection(train_items)
    validation = _collection(valid_items)
    test = _collection(test_items)
    if train is not None and validation is None and config.split_dataset_ratio:
        train_rows, validation_rows = _split_collection(train, config.split_dataset_ratio, effective_seed)
        train = DatasetCollection([train_rows], train.provenance)
        derived = DatasetProvenance(
            role="validation",
            registration="direct",
            registry_path=None,
            dataset_name=None,
            provider="local",
            dataset_id="split-from-train",
            subset=None,
            split="validation",
            requested_revision=None,
            resolved_revision=None,
            format="derived",
            rows_before_filter=len(validation_rows),
            filtered_rows=0,
            rows=len(validation_rows),
        )
        validation = DatasetCollection([validation_rows], [derived])
    provenance = {
        "train": tuple(item.provenance for item in train_items),
        "validation": tuple(validation.provenance if validation is not None else ()),
        "test": tuple(item.provenance for item in test_items),
    }
    return DatasetBundle(
        train=train,
        validation=validation,
        test=test,
        provenance=provenance,
        registry_files=tuple(registry.loaded_files),
    )


def load_dataset_source(
    source: DatasetConfig | None,
    *,
    default_seed: int | None = None,
) -> Iterable[Mapping[str, Any]] | None:
    """Compatibility facade returning only rows for one legacy source."""

    if source is None:
        return None
    loaded = load_registered_dataset(source, default_seed=default_seed or 42)
    return loaded.data


__all__ = [
    "DatasetBundle",
    "DatasetCollection",
    "DatasetProvenance",
    "LoadedDataset",
    "dataset_provenance_metadata",
    "load_dataset_bundle",
    "load_dataset_source",
    "load_registered_dataset",
    "register_dataset_converter",
]
