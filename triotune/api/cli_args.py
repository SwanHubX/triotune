"""Composable configuration contracts for the PyTRIO trainers.

The configuration hierarchy is organized by runtime responsibility rather
than by inheritance depth. Every top-level algorithm configuration composes
small modules for the training loop, optimizer, checkpoints, evaluation and
reporting, then adds only the modules needed by that algorithm. PyTRIO owns
model placement, distributed execution and inference infrastructure, so this
module intentionally does not expose vLLM, FSDP, Megatron or cluster settings.

New code should use nested modules, for example::

    PPOConfig(
        training=TrainingConfig(batch_size=4, max_steps=100),
        optimizer=OptimizerConfig(learning_rate=4e-5),
        rollout=PPORolloutConfig(num_generations=4, max_tokens=1024),
        actor=PPOActorConfig(eps_clip=0.2),
        critic=PPOCriticConfig(enabled=True),
    )

The former flat keyword API remains accepted during migration. Flat attribute
reads and assignments are routed to their owning module, so existing trainers
and callers continue to work while serialized configurations become explicitly
modular. The compatibility layer is deliberately kept at this public boundary;
algorithm implementations do not need duplicate legacy branches.
"""

from __future__ import annotations

import math
import re
import warnings
from collections.abc import Mapping
from copy import copy, deepcopy
from dataclasses import InitVar, asdict, dataclass, field, fields, replace
from importlib.metadata import PackageNotFoundError, version
from string import Formatter
from typing import Any, ClassVar, Literal

from packaging.version import InvalidVersion, Version

from .capabilities import (
    validate_config_context_budget,
    validate_samples_per_prompt,
    validate_training_rank,
)

_MISSING = object()


# ---------------------------------------------------------------------------
# Shared validation and module construction helpers
# ---------------------------------------------------------------------------


def _integer(name: str, value: Any, *, minimum: int) -> None:
    """Require an integer at or above an inclusive lower bound."""

    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")


def _positive(name: str, value: Any) -> None:
    """Require a finite, strictly positive number."""

    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be finite and positive.")


def _nonnegative(name: str, value: Any) -> None:
    """Require a finite number greater than or equal to zero."""

    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(f"{name} must be finite and nonnegative.")


def _probability(name: str, value: Any, *, include_zero: bool) -> None:
    """Validate a coefficient whose upper bound is one."""

    valid = (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and (0 <= value <= 1 if include_zero else 0 < value <= 1)
    )
    if not valid:
        interval = "[0, 1]" if include_zero else "(0, 1]"
        raise ValueError(f"{name} must be finite and in {interval}.")


def _non_empty_string(name: str, value: Any) -> None:
    """Require non-whitespace text for an externally visible identifier."""

    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string.")


def _require_pytrio_0_2_12(feature: str) -> None:
    """Check the minimum SDK version for an opt-in feature."""
    try:
        installed = version("pytrio")
    except PackageNotFoundError as error:
        raise ValueError(
            f"{feature} requires PyTRIO >=0.2.12, but PyTRIO distribution "
            "metadata was not found."
        ) from error
    try:
        installed_version = Version(installed)
    except InvalidVersion as error:
        raise ValueError(
            f"{feature} requires PyTRIO >=0.2.12, but the installed PyTRIO "
            f"version {installed!r} is invalid."
        ) from error
    if installed_version < Version("0.2.12"):
        raise ValueError(
            f"{feature} requires PyTRIO >=0.2.12, "
            f"but {installed} is installed. Upgrade PyTRIO to use this feature."
        )


def _validate_sampler_resume_version() -> None:
    """Require support for sampler-weight sources."""
    _require_pytrio_0_2_12("checkpoint.weights_from")


def _chat_template_options(options: Any, reserved: set[str]) -> None:
    """Reject tokenizer arguments owned by the dataset preparation layer."""

    if not isinstance(options, dict):
        raise ValueError("chat_template_kwargs must be a dictionary.")
    conflicts = reserved.intersection(options)
    if conflicts:
        raise ValueError(
            "chat_template_kwargs must not override "
            + ", ".join(sorted(conflicts))
            + "."
        )


def _coerce_module(
    value: Any,
    module_type: type,
    *,
    defaults: Mapping[str, Any] | None = None,
):
    """Build one typed module from an instance, mapping or omitted value."""

    if isinstance(value, module_type):
        return value
    values = dict(defaults or {})
    if value is not None:
        if not isinstance(value, Mapping):
            raise TypeError(
                f"{module_type.__name__} must be supplied as an instance or mapping."
            )
        values.update(value)
    return module_type(**values)


def _coerce_optimizer(
    value: Any, *, learning_rate: float = 1e-5
) -> OptimizerConfig:
    """Coerce optimizer mappings while accepting the common ``lr`` alias."""

    if isinstance(value, OptimizerConfig):
        return value
    values: dict[str, Any] = {"learning_rate": learning_rate}
    if value is not None:
        if not isinstance(value, Mapping):
            raise TypeError("optimizer must be an OptimizerConfig or mapping.")
        values.update(value)
    if "lr" in values:
        values["learning_rate"] = values.pop("lr")
    return OptimizerConfig(**values)


def _module_values(
    module_type: type,
    source: Mapping[str, Any] | None,
    aliases: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Select fields owned by one module from a larger YAML section."""

    if not isinstance(source, Mapping):
        return {}
    names = {item.name for item in fields(module_type)}
    if issubclass(module_type, _RolloutTemplateCompatibility):
        names.add("chat_template_kwargs")
    aliases = aliases or {}
    result = {}
    for key, value in source.items():
        target = aliases.get(key, key)
        if target in names:
            result[target] = value
    return result


def _reference_values(source: Any) -> Any:
    """Normalize the historical ``reference.path`` spelling to ``name``."""

    if not isinstance(source, Mapping):
        return source
    values = _module_values(ReferenceConfig, source)
    if "name" not in values and "path" in source:
        values["name"] = source["path"]
    return values


# ---------------------------------------------------------------------------
# Framework-wide functional modules
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class ModelConfig:
    """Describe the trainable PyTRIO model owned by an experiment.

    Parameters:
        name (`str` or `None`, default `None`):
            PyTRIO base-model identifier passed to
            ``create_lora_training_client``. ``None`` keeps the historical API
            usable when the model is still supplied directly to a trainer;
            complete YAML experiments should always set this field.
        lora_rank (`int`, default `32`):
            Rank of the trainable LoRA adapter. Larger ranks increase adapter
            capacity and remote training cost. The value must be positive.
        trust_remote_code (`bool` or `None`, default `None`):
            Allow or reject custom tokenizer code for all models in the experiment,
            including references and teachers. ``None`` retains SDK behavior.

    Model placement, numerical precision, sharding and device topology are not
    represented here because the PyTRIO service owns those decisions.
    """

    name: str | None = None
    lora_rank: int = 32
    trust_remote_code: bool | None = None

    def __post_init__(self) -> None:
        if self.name is not None:
            _non_empty_string("model.name", self.name)
        _integer("model.lora_rank", self.lora_rank, minimum=1)
        if self.name is not None:
            validate_training_rank(self.name, self.lora_rank)
        if self.trust_remote_code is not None and type(self.trust_remote_code) is not bool:
            raise ValueError("model.trust_remote_code must be boolean or None.")


@dataclass(slots=True, init=False)
class DatasetConfig:
    """Describe one raw dataset source before algorithm-specific preparation.

    Parameters:
        source (`str` or `None`, default `None`):
            Local file path, dataset repository identifier, or registered alias. ``None`` supports
            callers that inject an in-memory iterable directly into a trainer;
            complete YAML experiments should provide a source.
        hub (`str` or `None`, default `None`):
            Explicit ``huggingface``, ``modelscope`` or ``local`` provider.
            A ``hf::`` or ``ms::`` source prefix has the same purpose.
        subset (`str` or `None`, default `None`):
            Optional Hub dataset configuration/subset name.
        split (`str`, default `"train"`):
            Logical source split requested by the recipe-side loader. Triotune
            does not impose Hugging Face semantics; a JSONL loader may simply
            treat this as descriptive metadata.
        sample (`int` or `None`, default `None`):
            Optional positive cap applied after loading. ``None`` preserves the
            complete source. This is useful for smoke tests without changing
            optimizer step semantics.
        shuffle (`bool`, default `False`):
            Whether the recipe should randomize source order before iteration.
            Trainers themselves consume the iterable they receive and do not
            silently reshuffle it.
        seed (`int` or `None`, default `None`):
            Dataset-only shuffle seed. ``None`` lets a recipe reuse
            ``training.seed`` or retain source order.
        loader_options (`dict`, default `{}`):
            Loader-specific, non-secret options such as a dataset subset or
            revision. Keeping them in one mapping avoids adding backend fields
            to the core contract while still permitting custom data adapters.
    """

    source: str | None = None
    hub: Literal["huggingface", "modelscope", "local"] | None = None
    subset: str | None = None
    split: str = "train"
    revision: str | None = None
    sample: int | None = None
    shuffle: bool = False
    seed: int | None = None
    format: str = "auto"
    columns: dict[str, str] = field(default_factory=dict)
    loader_options: dict[str, Any] = field(default_factory=dict)
    _split_explicit: bool = field(default=False, init=False, repr=False)

    def __init__(
        self,
        source: str | None = None,
        *,
        hub: Literal["huggingface", "modelscope", "local"] | None = None,
        subset: str | None = None,
        split: str | object = _MISSING,
        revision: str | None = None,
        sample: int | None = None,
        shuffle: bool = False,
        seed: int | None = None,
        format: str = "auto",
        columns: Mapping[str, str] | None = None,
        loader_options: Mapping[str, Any] | None = None,
        path: str | None = None,
        max_examples: int | None = None,
    ) -> None:
        """Build a source descriptor while accepting the deprecated spellings."""

        if source is not None and path is not None:
            raise ValueError("dataset.source and deprecated dataset.path cannot both be set.")
        if sample is not None and max_examples is not None:
            raise ValueError("dataset.sample and deprecated dataset.max_examples cannot both be set.")
        if path is not None:
            warnings.warn(
                "DatasetConfig.path is deprecated; use source.",
                DeprecationWarning,
                stacklevel=2,
            )
            source = path
        if max_examples is not None:
            warnings.warn(
                "DatasetConfig.max_examples is deprecated; use sample.",
                DeprecationWarning,
                stacklevel=2,
            )
            sample = max_examples
        self.source = source
        self.hub = hub
        self.subset = subset
        self._split_explicit = split is not _MISSING
        self.split = "train" if split is _MISSING else split
        self.revision = revision
        self.sample = sample
        self.shuffle = shuffle
        self.seed = seed
        self.format = format
        self.columns = dict(columns or {})
        self.loader_options = dict(loader_options or {})
        self.__post_init__()

    @property
    def path(self) -> str | None:
        """Deprecated compatibility alias for ``source``."""

        return self.source

    @property
    def max_examples(self) -> int | None:
        """Deprecated compatibility alias for ``sample``."""

        return self.sample

    def __post_init__(self) -> None:
        if self.source is not None:
            _non_empty_string("dataset.source", self.source)
        if self.hub not in {None, "huggingface", "modelscope", "local"}:
            raise ValueError("dataset.hub must be huggingface, modelscope, local or None.")
        if self.subset is not None:
            _non_empty_string("dataset.subset", self.subset)
        _non_empty_string("dataset.split", self.split)
        if self.revision is not None:
            _non_empty_string("dataset.revision", self.revision)
        if self.sample is not None:
            _integer("dataset.sample", self.sample, minimum=1)
        if not isinstance(self.shuffle, bool):
            raise ValueError("dataset.shuffle must be boolean.")
        if self.seed is not None:
            _integer("dataset.seed", self.seed, minimum=0)
        _non_empty_string("dataset.format", self.format)
        if not isinstance(self.columns, dict) or any(
            not isinstance(key, str) or not isinstance(value, str)
            for key, value in self.columns.items()
        ):
            raise ValueError("dataset.columns must map strings to strings.")
        if not isinstance(self.loader_options, dict):
            raise ValueError("dataset.loader_options must be a dictionary.")


def _coerce_dataset_list(value: Any, *, name: str) -> list[DatasetConfig]:
    """Normalize one public dataset-role list without accepting scalar mappings."""

    if value is None:
        return []
    if isinstance(value, (str, DatasetConfig, Mapping)):
        value = [value]
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"data.{name} must be a dataset source or list of sources.")
    result: list[DatasetConfig] = []
    for item in value:
        if isinstance(item, DatasetConfig):
            result.append(item)
        elif isinstance(item, str):
            result.append(DatasetConfig(source=item))
        elif isinstance(item, Mapping):
            result.append(DatasetConfig(**dict(item)))
        else:
            raise TypeError(f"data.{name} entries must be strings, mappings or DatasetConfig objects.")
    return result


@dataclass(slots=True)
class MediaConfig:
    """Shared image-source policy; enabling it does not assert model support.

    ``enabled=None`` detects image rows automatically; booleans retain explicit
    opt-in/opt-out behavior. Remote image access remains opt-in.

    CLI file paths are resolved relative to the recipe. Python callers resolve
    relative paths once with ``resolved`` when establishing a prepare context.
    ``processor_model_id`` maps a deployment to separate local tokenizer/processor
    assets when needed. No image resources are opened during config construction.
    """

    enabled: bool | None = None
    base_dir: str | None = None
    allow_remote: bool = False
    processor_model_id: str | None = None

    def __post_init__(self) -> None:
        if self.enabled is not None and type(self.enabled) is not bool:
            raise ValueError("data.media.enabled must be boolean or None (automatic).")
        if type(self.allow_remote) is not bool:
            raise ValueError("data.media.allow_remote must be boolean.")
        if self.base_dir is not None and (
            not isinstance(self.base_dir, str) or not self.base_dir.strip()
            or "://" in self.base_dir
        ):
            raise ValueError("data.media.base_dir must be a non-empty local path or None.")
        if self.processor_model_id is not None:
            _non_empty_string("data.media.processor_model_id", self.processor_model_id)

    def resolved(self, directory=None) -> MediaConfig:
        """Return a copy with a fixed absolute base, without opening resources."""
        from pathlib import Path

        result = _coerce_media_config(self)
        if result.base_dir is not None:
            path = Path(result.base_dir).expanduser()
            result.base_dir = str(((Path(directory) if directory is not None else Path.cwd()) / path).resolve())
        return result


def _coerce_media_config(value: Any) -> MediaConfig:
    if isinstance(value, MediaConfig):
        return MediaConfig(**asdict(value))
    if value is None:
        return MediaConfig()
    if not isinstance(value, Mapping):
        raise TypeError("data.media must be a MediaConfig or mapping.")
    unknown = [key for key in value if key not in {
        "enabled", "base_dir", "allow_remote", "processor_model_id",
    }]
    if unknown:
        raise TypeError(f"Unknown data.media field(s): {', '.join(map(repr, unknown))}.")
    return MediaConfig(**dict(value))


def _resolve_media_config_context(config: Any):
    """Resolve a Python trainer's media base once without mutating caller config."""

    data = getattr(config, "data", None)
    media = getattr(data, "media", None)
    if not isinstance(media, MediaConfig):
        return config
    resolved = media.resolved()
    if resolved.base_dir == media.base_dir:
        return config
    result = copy(config)
    result.data = replace(data, media=resolved)
    bind_template_data = getattr(getattr(result, "rollout", None), "_bind_template_data", None)
    if callable(bind_template_data):
        bind_template_data(result.data)
    return result


class _RolloutTemplateCompatibility:
    """Keep the old typed rollout argument outside canonical serialization."""

    __slots__ = ("_template_options", "_template_data")

    def _get_template_options(self):
        owner = getattr(self, "_template_data", None)
        return owner.chat_template_kwargs if owner is not None else self._template_options

    def _set_template_options(self, value):
        _chat_template_options(value, {"tokenize", "add_generation_prompt"})
        owner = getattr(self, "_template_data", None)
        if owner is None:
            self._template_options = deepcopy(value)
        else:
            owner.chat_template_kwargs = deepcopy(value)

    def _bind_template_data(self, data):
        self._template_data = data


def _normalize_template_inputs(data, legacy, rollout=None):
    """Migrate old constructor paths before coercion, preserving caller inputs."""
    if data is not None and not isinstance(data, (Mapping, DatasetSourcesConfig)):
        raise TypeError("data must be a DatasetSourcesConfig or mapping.")
    data = dict(data) if isinstance(data, Mapping) else deepcopy(data) if data is not None else {}
    rollout = dict(rollout) if isinstance(rollout, Mapping) else deepcopy(rollout)
    for name in ("template_name", "chat_template_kwargs"):
        default = None if name == "template_name" else {}
        present = name in data if isinstance(data, Mapping) else getattr(data, name) != default
        value = data.get(name, default) if isinstance(data, Mapping) else getattr(data, name)
        candidates = []
        if name in legacy:
            candidates.append((name, legacy.pop(name)))
        if name == "chat_template_kwargs":
            if isinstance(rollout, Mapping) and name in rollout:
                candidates.append(("rollout." + name, rollout.pop(name)))
            elif isinstance(rollout, _RolloutTemplateCompatibility) and rollout.chat_template_kwargs:
                candidates.append(("rollout." + name, rollout.chat_template_kwargs))
        source = "data." + name
        for other_source, other_value in candidates:
            if present and value != other_value:
                raise ValueError(f"Conflicting {source} and {other_source}.")
            present, value, source = True, other_value, other_source
        if present:
            if isinstance(data, Mapping):
                data = dict(data)
                data[name] = deepcopy(value)
            else:
                setattr(data, name, deepcopy(value))
    return data, rollout


@dataclass(slots=True)
class DatasetSourcesConfig:
    """Describe train, validation and test sources shared by all algorithms."""

    train_dataset: list[DatasetConfig] | DatasetConfig | Mapping[str, Any] | str = field(default_factory=list)
    valid_dataset: list[DatasetConfig] | DatasetConfig | Mapping[str, Any] | str = field(default_factory=list)
    test_dataset: list[DatasetConfig] | DatasetConfig | Mapping[str, Any] | str = field(default_factory=list)
    dataset_info: list[str] | str = field(default_factory=list)
    dataset_plugins: list[str] | str = field(default_factory=list)
    default_hub: Literal["huggingface", "modelscope"] = "huggingface"
    split_dataset_ratio: float = 0.0
    dataset_seed: int = 42
    dataset_strict: bool = True
    dataset_columns: dict[str, str] = field(default_factory=dict)
    media: MediaConfig = field(default_factory=MediaConfig)
    template_name: str | None = None
    chat_template_kwargs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.media = _coerce_media_config(self.media)
        if self.template_name is not None and self.template_name != "qwen4_moe":
            raise ValueError("template_name must be 'qwen4_moe' or None.")
        _chat_template_options(self.chat_template_kwargs, {"tokenize", "add_generation_prompt"})
        self.chat_template_kwargs = deepcopy(self.chat_template_kwargs)
        self.train_dataset = _coerce_dataset_list(self.train_dataset, name="train_dataset")
        self.valid_dataset = _coerce_dataset_list(self.valid_dataset, name="valid_dataset")
        self.test_dataset = _coerce_dataset_list(self.test_dataset, name="test_dataset")
        if isinstance(self.dataset_info, str):
            self.dataset_info = [self.dataset_info]
        if not isinstance(self.dataset_info, list) or any(
            not isinstance(path, str) or not path.strip() for path in self.dataset_info
        ):
            raise ValueError("data.dataset_info must contain non-empty paths.")
        if isinstance(self.dataset_plugins, str):
            self.dataset_plugins = [self.dataset_plugins]
        if not isinstance(self.dataset_plugins, list) or any(
            not isinstance(path, str) or not path.strip() for path in self.dataset_plugins
        ):
            raise ValueError("data.dataset_plugins must contain non-empty paths.")
        if self.default_hub not in {"huggingface", "modelscope"}:
            raise ValueError("data.default_hub must be huggingface or modelscope.")
        if (
            isinstance(self.split_dataset_ratio, bool)
            or not isinstance(self.split_dataset_ratio, (int, float))
            or not 0 <= self.split_dataset_ratio < 1
        ):
            raise ValueError("data.split_dataset_ratio must be in [0, 1).")
        if self.valid_dataset and self.split_dataset_ratio:
            raise ValueError("data.valid_dataset and split_dataset_ratio cannot both be set.")
        _integer("data.dataset_seed", self.dataset_seed, minimum=0)
        if not isinstance(self.dataset_strict, bool):
            raise ValueError("data.dataset_strict must be boolean.")
        if not isinstance(self.dataset_columns, dict) or any(
            not isinstance(key, str) or not isinstance(value, str)
            for key, value in self.dataset_columns.items()
        ):
            raise ValueError("data.dataset_columns must map strings to strings.")


_DATASET_SOURCE_FIELD_NAMES = {item.name for item in fields(DatasetSourcesConfig)}


def _coerce_data_config(
    value: Any,
    module_type: type,
    *,
    train_dataset: Any = None,
    valid_dataset: Any = None,
) -> DatasetSourcesConfig:
    """Construct an algorithm data module and migrate legacy top-level sources."""

    if isinstance(value, module_type):
        data = deepcopy(value)
        values = None
    else:
        values = {} if value is None else dict(value) if isinstance(value, Mapping) else None
        if values is None:
            raise TypeError(f"{module_type.__name__} must be supplied as an instance or mapping.")
        data = None
    for legacy_name, legacy_value in (
        ("train_dataset", train_dataset),
        ("valid_dataset", valid_dataset),
    ):
        if legacy_value is None:
            continue
        existing = getattr(data, legacy_name) if data is not None else values.get(legacy_name)
        if existing:
            raise ValueError(
                f"data.{legacy_name} and deprecated top-level {legacy_name} cannot both be set."
            )
        warnings.warn(
            f"Top-level {legacy_name} is deprecated; use data.{legacy_name}.",
            DeprecationWarning,
            stacklevel=3,
        )
        if data is not None:
            setattr(data, legacy_name, _coerce_dataset_list(legacy_value, name=legacy_name))
        else:
            values[legacy_name] = [legacy_value]
    if data is None:
        data = module_type(**values)
    return data


@dataclass(slots=True)
class ReferenceConfig:
    """Describe an optional frozen reference-policy base model.

    Parameters:
        name (`str` or `None`, default `None`):
            PyTRIO base-model identifier used for fixed log-probability scoring.
            ``None`` means "reuse the trainable model's unmodified base model",
            which is the normal PPO and DPO default.

    A reference has no optimizer or LoRA rank because Triotune never updates it.
    """

    name: str | None = None

    def __post_init__(self) -> None:
        if self.name is not None:
            _non_empty_string("reference.name", self.name)


@dataclass(slots=True)
class TeacherConfig:
    """Describe the fixed teacher used by a single-teacher OPD experiment.

    Parameters:
        name (`str` or `None`, default `None`):
            Teacher base-model identifier. ``None`` preserves compatibility
            with callers that still pass ``teacher_model`` to ``OPDTrainer``;
            complete OPD YAML should provide a value.
        model_path (`str` or `None`, default `None`):
            Optional PyTRIO checkpoint URI loaded on top of ``name``. ``None``
            scores with the untouched teacher base model.

    Multi-teacher routing remains an explicit ``OPDTeacherSpec`` runtime API;
    this compact module covers the common one-teacher experiment contract.
    """

    name: str | None = None
    model_path: str | None = None

    def __post_init__(self) -> None:
        if self.name is not None:
            _non_empty_string("teacher.name", self.name)
        if self.model_path is not None:
            _non_empty_string("teacher.model_path", self.model_path)


@dataclass(slots=True)
class TrainingConfig:
    """Control dataset consumption and the trainer's update loop.

    Parameters:
        batch_size (`int`, default `1`):
            Number of algorithm-level examples consumed by one trainer update:
            prompts for PPO/OPD, preference pairs for DPO, and supervised
            sequences for SFT. It is not a device microbatch because PyTRIO
            owns remote execution.
        max_steps (`int` or `None`, default `None`):
            Maximum completed trainer updates. ``None`` consumes the supplied
            training iterable once unless ``epochs`` requests replay. When
            ``epochs`` is set, it determines when training ends and this field
            does not limit the run.
        epochs (`int` or `None`, default `None`):
            Number of complete passes over the training rows. ``None`` keeps
            the ``max_steps`` or single-pass behavior. Batch size counts
            algorithm-level rows, including prompts for PPO/OPD and preference
            pairs for DPO.
        seed (`int` or `None`, default `None`):
            Nonnegative seed forwarded to PyTRIO client creation and used as
            the base for per-request sampling seeds. ``None`` delegates seed
            selection to the service.
    """

    batch_size: int = 1
    max_steps: int | None = None
    seed: int | None = None
    epochs: int | None = None

    def __post_init__(self) -> None:
        _integer("batch_size", self.batch_size, minimum=1)
        if self.max_steps is not None:
            _integer("max_steps", self.max_steps, minimum=1)
        if self.epochs is not None:
            _integer("epochs", self.epochs, minimum=1)
        if self.seed is not None:
            _integer("seed", self.seed, minimum=0)


@dataclass(slots=True)
class SchedulerConfig:
    """Schedule one optimizer's LR by its real, one-based update index.

    ``constant`` keeps the base LR after optional warmup. ``linear`` and
    ``cosine`` decay to ``min_lr`` at ``total_steps``; omitted totals are
    inferred from the training plan. ``warmup_steps`` applies to all three
    schedules. Its first update uses base_lr / warmup_steps, bounded below by
    min_lr, and its final update reaches base_lr. A decay needs at least one
    update after warmup. Omitted min_lr uses 1% of the base LR for decay;
    explicit decay floors must be positive because PyTRIO rejects zero LR.
    The total counts optimizer submissions, not batches,
    generated episodes, or PPO rollout updates.
    """

    type: str = "constant"
    warmup_steps: int = 0
    total_steps: int | None = None
    min_lr: float | None = None

    def __post_init__(self) -> None:
        if self.type not in ("constant", "linear", "cosine"):
            raise ValueError("scheduler.type must be constant, linear or cosine.")
        _integer("scheduler.warmup_steps", self.warmup_steps, minimum=0)
        if self.total_steps is not None:
            _integer("scheduler.total_steps", self.total_steps, minimum=1)
            if self.type != "constant" and self.warmup_steps >= self.total_steps:
                raise ValueError("A decay scheduler requires warmup_steps < total_steps.")
        if self.min_lr is not None:
            _nonnegative("scheduler.min_lr", self.min_lr)
            if self.type != "constant":
                _positive("scheduler.min_lr", self.min_lr)


@dataclass(slots=True)
class OptimizerConfig:
    """Describe the AdamW parameters accepted by PyTRIO.

    Parameters:
        learning_rate (`float`, default `1e-5`):
            AdamW step size. The conservative default is shared by PPO/OPD;
            DPO and SFT top-level configs override it with task-specific values.
        beta1 (`float`, default `0.9`):
            Exponential decay for the first moment. Lower values react faster
            to changing gradients but produce noisier momentum.
        beta2 (`float`, default `0.95`):
            Exponential decay for the squared-gradient moment. ``0.95`` adapts
            faster than the conventional ``0.999`` in short fine-tuning runs.
        eps (`float`, default `1e-8`):
            Positive denominator stabilizer used by AdamW.
        weight_decay (`float`, default `0.0`):
            Decoupled parameter shrinkage. Zero disables weight decay, which is
            the safe default for small LoRA adapters.
        grad_clip_norm (`float`, default `0.0`):
            Global gradient-norm ceiling applied remotely. Zero disables
            clipping; a positive value limits unstable updates.

        scheduler (`SchedulerConfig`, default constant LR):
            Client-side LR policy. Triotune supplies the computed LR in each
            AdamParams request; PyTRIO retains ownership of optimizer state.

    Precision, sharding and distributed optimizer settings remain owned by
    PyTRIO and are intentionally absent from this client-side configuration.
    """

    learning_rate: float = 1e-5
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    weight_decay: float = 0.0
    grad_clip_norm: float = 0.0
    scheduler: SchedulerConfig | Mapping[str, Any] = field(default_factory=SchedulerConfig)

    def __post_init__(self) -> None:
        _positive("learning_rate", self.learning_rate)
        _positive("eps", self.eps)
        for name in ("beta1", "beta2"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not 0 <= value < 1
            ):
                raise ValueError(f"{name} must be finite and in [0, 1).")
        _nonnegative("weight_decay", self.weight_decay)
        _nonnegative("grad_clip_norm", self.grad_clip_norm)
        self.scheduler = _coerce_module(self.scheduler, SchedulerConfig)
        self.scheduler.__post_init__()
        if self.scheduler.min_lr is not None and self.scheduler.min_lr > self.learning_rate:
            raise ValueError("scheduler.min_lr cannot exceed optimizer.learning_rate.")

    def optimizer_params(self) -> dict[str, float]:
        """Return the SDK-neutral mapping consumed by the PyTRIO adapter."""

        return {
            "learning_rate": self.learning_rate,
            "beta1": self.beta1,
            "beta2": self.beta2,
            "eps": self.eps,
            "weight_decay": self.weight_decay,
            "grad_clip_norm": self.grad_clip_norm,
        }


@dataclass(slots=True)
class SamplerCheckpointConfig:
    """Playground exports, independent of training-state saves.

    Zero save_every exports only at successful training completion. A positive
    interval also exports every N completed updates. ttl_seconds=None delegates
    retention to PyTRIO; this is not the six-hour temporary rollout sampler.
    """

    enabled: bool = True
    save_every: int = 0
    ttl_seconds: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError("checkpoint.sampler.enabled must be a boolean.")
        _integer("checkpoint.sampler.save_every", self.save_every, minimum=0)
        if self.ttl_seconds is not None:
            _integer("checkpoint.sampler.ttl_seconds", self.ttl_seconds, minimum=1)


@dataclass(slots=True)
class ResourceMetadata:
    """Optional console labels for one PyTRIO resource."""

    display_name: str | None = None
    description: str | None = None

    def __post_init__(self) -> None:
        for key in ("display_name", "description"):
            value = getattr(self, key)
            if value is not None:
                _non_empty_string(f"pytrio.{key}", value)

    def metadata_kwargs(self) -> dict[str, str]:
        """Apply SDK character limits to literal text or an already rendered name."""
        self.__post_init__()
        return {
            key: value[:limit] for key, value, limit in (
                ("display_name", self.display_name, 200),
                ("description", self.description, 512),
            ) if value is not None
        }


def _validate_display_template(name: str, template: str) -> None:
    # Validate before formatting. Reject attribute/index access, conversions,
    # nested fields and unbounded widths, including on the numeric step.
    try:
        for _, key, spec, conversion in Formatter().parse(template):
            if key is None:
                continue
            if key not in {"algorithm", "step", "phase", "component"} or conversion:
                raise ValueError(f"unsupported placeholder {key!r}")
            if spec and (key != "step" or not re.fullmatch(r"[0-9]{0,3}d", spec)):
                raise ValueError(f"unsupported format {spec!r}")
    except ValueError as exc:
        raise ValueError(f"Invalid pytrio.{name}.display_name template: {exc}") from exc


@dataclass(slots=True)
class PyTRIOConfig:
    """Configure resources independently. Only saved weight names are templates."""

    service_session: ResourceMetadata = field(default_factory=ResourceMetadata)
    training_run: ResourceMetadata = field(default_factory=ResourceMetadata)
    train_checkpoint: ResourceMetadata = field(default_factory=ResourceMetadata)
    sampler_weights: ResourceMetadata = field(default_factory=ResourceMetadata)

    def __post_init__(self) -> None:
        configured = False
        for item in fields(self):
            resource = _coerce_module(deepcopy(getattr(self, item.name)), ResourceMetadata)
            resource.__post_init__()
            configured |= resource.display_name is not None or resource.description is not None
            setattr(self, item.name, resource)
            if item.name in {"train_checkpoint", "sampler_weights"} and resource.display_name:
                _validate_display_template(item.name, resource.display_name)
        if configured:
            _require_pytrio_0_2_12("pytrio resource metadata")

    @classmethod
    def for_sampling(cls, value) -> PyTRIOConfig:
        """Check the whole schema but only use the session on read-only commands."""
        if isinstance(value, cls):
            value = asdict(value)
        if not isinstance(value, Mapping):
            raise TypeError("pytrio must be a mapping or PyTRIOConfig.")
        resources = {item.name for item in fields(cls)}
        keys = {item.name for item in fields(ResourceMetadata)}
        for name, metadata in value.items():
            if name not in resources:
                raise ValueError(f"Unknown resource pytrio.{name}.")
            if metadata is None or isinstance(metadata, ResourceMetadata):
                continue
            if not isinstance(metadata, Mapping):
                raise TypeError(f"pytrio.{name} must be a mapping.")
            for key in metadata:
                if key not in keys:
                    raise ValueError(f"Unknown field pytrio.{name}.{key}.")
        return cls(service_session=value.get("service_session"))


@dataclass(slots=True)
class CheckpointConfig:
    """Configure periodic checkpoint creation.

    Parameters:
        save_every (`int`, default `0`):
            Interval measured in completed trainer updates. Zero disables
            periodic saves; trainers still create their documented final
            checkpoint so a successful run always exposes its result.
        state_dir (`str` or `None`, default `None`):
            Local directory for versioned JSON runtime manifests paired with
            the remote model/optimizer snapshots. Complete mode requires fixed,
            sized random-access training and evaluation datasets. SFT drains
            each submitted update; agent rollout prefetch is unsupported.
            With a versioned output.output_dir, nested paths follow the run
            directory and external paths receive the same version child.
        resume_from (`str` or `None`, default `None`):
            Path to a complete JSON manifest or a PyTRIO Train checkpoint URI.
            A manifest restores optimizer and local runtime state. A Train URI
            restores optimizer state and the step encoded in its URI, while the
            data cursor is estimated from step and batch_size. max_steps is the
            total target, not extra update count.
        weights_from (`str` or `None`, default `None`):
            PyTRIO sampler-weight URI used to initialize a new training client.
            This restores model weights only; optimizer, data and runtime state
            start from zero.
        display_name, description (`str` or `None`, default `None`):
            Legacy fallback fields for the service session and saved weights.
            Explicit pytrio resource fields take precedence. Requires PyTRIO 0.2.12.
    """

    save_every: int = 0
    # Complete local state is opt-in so existing streaming recipes keep their
    # remote-only save contract. A manifest is required to restore optimizer,
    # cursor, evaluation, random streams, and accounting as one transaction.
    state_dir: str | None = None
    resume_from: str | None = None
    weights_from: str | None = None
    sampler: SamplerCheckpointConfig = field(default_factory=SamplerCheckpointConfig)
    display_name: str | None = None
    description: str | None = None

    def __post_init__(self) -> None:
        self.sampler = _coerce_module(self.sampler, SamplerCheckpointConfig)
        self.sampler.__post_init__()
        _integer("save_every", self.save_every, minimum=0)
        for name in ("state_dir", "resume_from", "weights_from", "display_name", "description"):
            value = getattr(self, name)
            if value is not None:
                _non_empty_string(f"checkpoint.{name}", value)
        if self.resume_from is not None and self.weights_from is not None:
            raise ValueError(
                "checkpoint.resume_from and checkpoint.weights_from are mutually exclusive."
            )
        if self.weights_from is not None and (
            not self.weights_from.startswith("trio://")
            or not self.weights_from[7:].strip()
        ):
            raise ValueError("checkpoint.weights_from must be a non-empty trio:// URI.")
        if self.weights_from is not None:
            _validate_sampler_resume_version()
        if self.display_name is not None or self.description is not None:
            _require_pytrio_0_2_12("checkpoint.display_name or checkpoint.description")

    def metadata_kwargs(self) -> dict[str, str]:
        """Return only the metadata explicitly set for PyTRIO."""
        return ResourceMetadata(self.display_name, self.description).metadata_kwargs()


@dataclass(slots=True)
class EvaluationConfig:
    """Configure evaluation timing and bounded dataset consumption.

    Parameters:
        steps (`int`, default `0`):
            Run evaluation after every N completed updates. Zero disables the
            periodic trigger.
        before_train (`bool`, default `False`):
            Evaluate the initial policy before any optimizer update.
        after_train (`bool`, default `True`):
            Evaluate the final policy unless the same step was already
            evaluated. Individual algorithm configs may override this default
            when final evaluation would add expensive generation requests.
        batch_size (`int` or `None`, default `None`):
            Rows per evaluation batch. ``None`` reuses training batch size.
        max_batches (`int` or `None`, default `None`):
            Optional positive limit for one evaluation pass. ``None`` consumes
            the full validation iterable.

    Evaluation data is described by ``valid_dataset`` and materialized by the
    caller; this module controls only scheduling and bounded consumption.
    """

    steps: int = 0
    before_train: bool = False
    after_train: bool = True
    batch_size: int | None = None
    max_batches: int | None = None

    def __post_init__(self) -> None:
        _integer("evaluation.steps", self.steps, minimum=0)
        for name in ("before_train", "after_train"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"evaluation.{name} must be boolean.")
        for name in ("batch_size", "max_batches"):
            value = getattr(self, name)
            if value is not None:
                _integer(f"evaluation.{name}", value, minimum=1)


@dataclass(slots=True, init=False)
class ReportingConfig:
    """Configure metric aggregation and optional experiment reporting.

    Parameters:
        report_to (`"swanlab"`, `"tensorboard"`, `"wandb"`, or `None`, default `None`):
            Optional reporting backend. ``None`` keeps terminal progress and
            local JSONL history without starting an experiment backend.
        project (`str`, default `"trio-cookbook"`):
            Experiment project receiving the run. Algorithm configs provide more
            specific defaults where useful.
        workspace (`str` or `None`, default `None`):
            SwanLab workspace or W&B entity. ``None`` uses the account default.
        tags (`list[str]` or `None`, default `None`):
            Optional nonempty labels used to search and compare runs.
        run_name (`str` or `None`, default `None`):
            Explicit display name. ``None`` lets the trainer derive one from
            the model and algorithm.
        log_dir (`str` or `None`, default `None`):
            Optional local output directory. Trainers append a unique JSONL
            history containing step metrics, checkpoint URIs and final status.
            Enabled backends also store their local artifacts below this path.
        logging_steps (`int`, default `1`):
            Number of successful training updates accumulated before scalar and
            enabled histogram windows flush. Evaluation and final summaries are
            still published immediately.
        record_histograms (`bool`, default `False`):
            Whether algorithms may contribute local value distributions. SFT
            currently provides input-length and supervised-token histograms.
        logging_step (`int` or omitted):
            Deprecated constructor alias for ``logging_steps``.
    """

    report_to: Literal["swanlab", "tensorboard", "wandb"] | None = None
    project: str = "trio-cookbook"
    workspace: str | None = None
    tags: list[str] | None = None
    run_name: str | None = None
    log_dir: str | None = None
    logging_steps: int = 1
    record_histograms: bool = False

    def __init__(
        self,
        report_to: Literal["swanlab", "tensorboard", "wandb"] | None = None,
        project: str = "trio-cookbook",
        workspace: str | None = None,
        tags: list[str] | None = None,
        run_name: str | None = None,
        log_dir: str | None = None,
        logging_steps: Any = _MISSING,
        record_histograms: bool = False,
        *,
        logging_step: Any = _MISSING,
    ) -> None:
        """Construct reporting settings while accepting the legacy cadence name.

        The explicit sentinel distinguishes an omitted canonical value from an
        explicitly supplied default. This lets conflicting old and new keys
        fail deterministically instead of depending on mapping insertion order.
        """

        if logging_steps is not _MISSING and logging_step is not _MISSING:
            raise ValueError(
                "reporting.logging_step and reporting.logging_steps cannot both be set."
            )
        if logging_step is not _MISSING:
            warnings.warn(
                "reporting.logging_step is deprecated; use logging_steps.",
                DeprecationWarning,
                stacklevel=2,
            )
            logging_steps = logging_step
        self.report_to = report_to
        self.project = project
        self.workspace = workspace
        self.tags = tags
        self.run_name = run_name
        self.log_dir = log_dir
        self.logging_steps = 1 if logging_steps is _MISSING else logging_steps
        self.record_histograms = record_histograms
        self.__post_init__()

    @property
    def logging_step(self) -> int:
        """Return the canonical cadence through the deprecated attribute name."""

        warnings.warn(
            "reporting.logging_step is deprecated; use logging_steps.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.logging_steps

    @logging_step.setter
    def logging_step(self, value: int) -> None:
        """Route legacy assignments to the canonical cadence field."""

        warnings.warn(
            "reporting.logging_step is deprecated; use logging_steps.",
            DeprecationWarning,
            stacklevel=2,
        )
        self.logging_steps = value

    def __post_init__(self) -> None:
        if self.report_to not in (None, "swanlab", "tensorboard", "wandb"):
            raise ValueError(
                "report_to must be 'swanlab', 'tensorboard', 'wandb', or None."
            )
        _non_empty_string("project", self.project)
        for name in ("workspace", "run_name", "log_dir"):
            value = getattr(self, name)
            if value is not None:
                _non_empty_string(name, value)
        if self.tags is not None and (
            not isinstance(self.tags, list)
            or any(not isinstance(tag, str) or not tag.strip() for tag in self.tags)
        ):
            raise ValueError("tags must be a list of non-empty strings when provided.")
        _integer("logging_steps", self.logging_steps, minimum=1)
        if not isinstance(self.record_histograms, bool):
            raise ValueError("record_histograms must be boolean.")


@dataclass(slots=True)
class OutputConfig:
    """Control the local artifact directory for one training run.

    ``output_dir`` groups runs in ``v<index>-<timestamp>`` children by default.
    When it is omitted, run artifacts go under ``<cwd>/output`` or the path in
    ``TRIOTUNE_OUTPUT_DIR``. Set
    ``add_version=False`` to select an exact, empty run directory. Disabling
    output is intentionally represented only by ``enabled=False`` so a null
    path never has two conflicting meanings.
    """

    enabled: bool = True
    output_dir: str | None = None
    save_config: bool = True
    save_result: bool = True
    save_train_log: bool = True
    add_version: bool = True

    def __post_init__(self) -> None:
        for name in ("enabled", "save_config", "save_result", "save_train_log", "add_version"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"output.{name} must be boolean.")
        if self.output_dir is not None:
            _non_empty_string("output.output_dir", self.output_dir)


@dataclass(frozen=True, slots=True)
class NormConfig:
    """Select the populations used to center and scale PPO values.

    Parameters:
        mean_level (`"batch"`, `"group"` or `None`, default `"group"`):
            Population used to subtract a mean. Group statistics compare
            responses to the same prompt; ``None`` preserves the raw location.
        std_level (`"batch"`, `"group"` or `None`, default `"group"`):
            Population used for standard-deviation scaling. ``None`` performs
            centering without variance normalization.
        mean_leave1out (`bool`, default `False`):
            Exclude the current response from its group mean. This produces the
            leave-one-out baseline used by RLOO.
        std_unbiased (`bool`, default `True`):
            Use the sample standard deviation when at least two values exist.
        eps (`float`, default `1e-5`):
            Positive stabilizer added to the denominator after scaling.
    """

    mean_level: Literal["batch", "group"] | None = "group"
    std_level: Literal["batch", "group"] | None = "group"
    mean_leave1out: bool = False
    std_unbiased: bool = True
    eps: float = 1e-5

    def __post_init__(self) -> None:
        for name in ("mean_leave1out", "std_unbiased"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be boolean.")
        for level in (self.mean_level, self.std_level):
            if level not in (None, "batch", "group"):
                raise ValueError("Normalization levels must be batch, group or None.")
        _positive("normalization eps", self.eps)


# ---------------------------------------------------------------------------
# Common top-level composition and flat-API compatibility
# ---------------------------------------------------------------------------


@dataclass(init=False)
class BaseTrainerConfig:
    """Compose the experiment modules shared by every trainer.

    This class intentionally owns no algorithm fields. Derived configurations
    add reference, teacher, rollout, data, objective or execution modules by
    composition. ``model`` and dataset sources make each derived configuration
    capable of representing a complete YAML experiment, while their optional
    defaults preserve callers that inject those dependencies directly.

    Parameters:
        model (`ModelConfig` or `None`, default `None`):
            Trainable model identity and LoRA rank. Complete experiments set it;
            legacy trainer construction may continue to pass the model directly.
        train_dataset (`DatasetConfig` or `None`, default `None`):
            Raw training source description. The trainer receives a materialized
            iterable, so recipe code remains responsible for opening the source.
        valid_dataset (`DatasetConfig` or `None`, default `None`):
            Optional validation source. ``None`` disables dataset-backed
            evaluation independently of the evaluation schedule.
        training (`TrainingConfig`): Algorithm-level batch counting, epoch or
            global-step target and reproducibility controls. Epochs, when set,
            takes precedence over max_steps.
        optimizer (`OptimizerConfig`): AdamW parameters for the trainable model.
        pytrio (``PyTRIOConfig``): Per-resource display names and descriptions.
        checkpoint (`CheckpointConfig`): Periodic remote checkpoint cadence.
        evaluation (`EvaluationConfig`): Evaluation schedule and batch limits.
        reporting (`ReportingConfig`): Metric backend and experiment metadata.
        output (`OutputConfig`): Local run directory and lifecycle artifacts.

    Flat attribute routes are a migration aid and are not serialized by
    ``dataclasses.asdict``.
    """

    model: ModelConfig | None
    train_dataset: DatasetConfig | None
    valid_dataset: DatasetConfig | None
    training: TrainingConfig
    optimizer: OptimizerConfig
    checkpoint: CheckpointConfig
    pytrio: PyTRIOConfig
    evaluation: EvaluationConfig
    reporting: ReportingConfig
    output: OutputConfig

    _COMMON_ROUTES: ClassVar[dict[str, tuple[str, ...]]] = {
        "batch_size": ("training", "batch_size"),
        "max_steps": ("training", "max_steps"),
        "epochs": ("training", "epochs"),
        "seed": ("training", "seed"),
        "learning_rate": ("optimizer", "learning_rate"),
        "beta1": ("optimizer", "beta1"),
        "beta2": ("optimizer", "beta2"),
        "eps": ("optimizer", "eps"),
        "weight_decay": ("optimizer", "weight_decay"),
        "grad_clip_norm": ("optimizer", "grad_clip_norm"),
        "save_every": ("checkpoint", "save_every"),
        **{
            f"{resource.name}_{item.name}": ("pytrio", resource.name, item.name)
            for resource in fields(PyTRIOConfig)
            for item in fields(ResourceMetadata)
        },
        "eval_steps": ("evaluation", "steps"),
        "eval_before_train": ("evaluation", "before_train"),
        "eval_after_train": ("evaluation", "after_train"),
        "eval_batch_size": ("evaluation", "batch_size"),
        "eval_max_batches": ("evaluation", "max_batches"),
        "report_to": ("reporting", "report_to"),
        "project": ("reporting", "project"),
        "workspace": ("reporting", "workspace"),
        "tags": ("reporting", "tags"),
        "run_name": ("reporting", "run_name"),
        "log_dir": ("reporting", "log_dir"),
        "logging_steps": ("reporting", "logging_steps"),
        "logging_step": ("reporting", "logging_steps"),
        "record_histograms": ("reporting", "record_histograms"),
    }

    def __init__(
        self,
        *,
        model: ModelConfig | Mapping[str, Any] | None = None,
        train_dataset: DatasetConfig | Mapping[str, Any] | None = None,
        valid_dataset: DatasetConfig | Mapping[str, Any] | None = None,
        training: TrainingConfig | Mapping[str, Any] | None = None,
        optimizer: OptimizerConfig | Mapping[str, Any] | None = None,
        checkpoint: CheckpointConfig | Mapping[str, Any] | None = None,
        pytrio: PyTRIOConfig | Mapping[str, Any] | None = None,
        evaluation: EvaluationConfig | Mapping[str, Any] | None = None,
        reporting: ReportingConfig | Mapping[str, Any] | None = None,
        output: OutputConfig | Mapping[str, Any] | None = None,
        **legacy: Any,
    ) -> None:
        self._init_common(
            training,
            optimizer,
            checkpoint,
            evaluation,
            reporting,
            output,
            pytrio=pytrio,
            model=model,
            train_dataset=train_dataset,
            valid_dataset=valid_dataset,
        )
        self._apply_legacy(legacy)
        self.__post_init__()

    def _init_common(
        self,
        training: Any,
        optimizer: Any,
        checkpoint: Any,
        evaluation: Any,
        reporting: Any,
        output: Any,
        *,
        pytrio: Any = None,
        model: Any = None,
        train_dataset: Any = None,
        valid_dataset: Any = None,
        batch_size: int = 1,
        learning_rate: float = 1e-5,
        project: str = "trio-cookbook",
        eval_after_train: bool = True,
    ) -> None:
        """Construct common modules with algorithm-specific default overrides."""

        object.__setattr__(
            self,
            "model",
            None if model is None else _coerce_module(model, ModelConfig),
        )
        object.__setattr__(
            self,
            "train_dataset",
            None
            if train_dataset is None
            else _coerce_module(train_dataset, DatasetConfig),
        )
        object.__setattr__(
            self,
            "valid_dataset",
            None
            if valid_dataset is None
            else _coerce_module(valid_dataset, DatasetConfig),
        )
        object.__setattr__(
            self,
            "training",
            _coerce_module(training, TrainingConfig, defaults={"batch_size": batch_size}),
        )
        object.__setattr__(
            self,
            "optimizer",
            _coerce_optimizer(optimizer, learning_rate=learning_rate),
        )
        object.__setattr__(self, "pytrio", _coerce_module(deepcopy(pytrio), PyTRIOConfig))
        object.__setattr__(self, "checkpoint", _coerce_module(checkpoint, CheckpointConfig))
        object.__setattr__(
            self,
            "evaluation",
            _coerce_module(
                evaluation,
                EvaluationConfig,
                defaults={"after_train": eval_after_train},
            ),
        )
        object.__setattr__(
            self,
            "reporting",
            _coerce_module(reporting, ReportingConfig, defaults={"project": project}),
        )
        object.__setattr__(self, "output", _coerce_module(output, OutputConfig))

    @classmethod
    def _flat_routes(cls) -> dict[str, tuple[str, ...]]:
        return cls._COMMON_ROUTES

    def __getattr__(self, name: str) -> Any:
        route = type(self)._flat_routes().get(name)
        if route is None:
            raise AttributeError(name)
        value: Any = object.__getattribute__(self, route[0])
        for part in route[1:]:
            value = getattr(value, part)
        return value

    def __setattr__(self, name: str, value: Any) -> None:
        route = type(self)._flat_routes().get(name)
        if route is None or route[0] not in self.__dict__:
            object.__setattr__(self, name, value)
            return
        owner: Any = object.__getattribute__(self, route[0])
        for part in route[1:-1]:
            owner = getattr(owner, part)
        setattr(owner, route[-1], value)

    def _apply_legacy(self, values: Mapping[str, Any]) -> None:
        """Route former flat constructor keywords into their owning modules."""

        routes = type(self)._flat_routes()
        unknown = sorted(set(values).difference(routes))
        if unknown:
            joined = ", ".join(unknown)
            raise TypeError(f"Unexpected configuration field(s): {joined}.")
        if "logging_step" in values and "logging_steps" in values:
            raise ValueError(
                "logging_step and logging_steps cannot both be set."
            )
        if "logging_step" in values:
            if self.reporting.logging_steps != 1:
                raise ValueError(
                    "logging_step cannot override reporting.logging_steps."
                )
            warnings.warn(
                "logging_step is deprecated; use logging_steps.",
                DeprecationWarning,
                stacklevel=3,
            )
        for name, value in values.items():
            # The old flat API required callers to construct NormConfig
            # explicitly. Mapping coercion belongs to the new actor module and
            # YAML loaders, not to legacy scalar-field compatibility.
            if name in {"reward_norm", "adv_norm"} and isinstance(value, Mapping):
                raise ValueError(f"{name} must be a NormConfig or None.")
            setattr(self, name, value)

    def __post_init__(self) -> None:
        """Verify that every shared responsibility is represented by its module."""

        expected = {
            "training": TrainingConfig,
            "optimizer": OptimizerConfig,
            "checkpoint": CheckpointConfig,
            "pytrio": PyTRIOConfig,
            "evaluation": EvaluationConfig,
            "reporting": ReportingConfig,
            "output": OutputConfig,
        }
        for name, module_type in expected.items():
            module = getattr(self, name)
            if not isinstance(module, module_type):
                raise TypeError(f"{name} must be a {module_type.__name__}.")
            # Legacy flat keywords are routed after module construction. Run
            # validation again so compatibility never bypasses module invariants.
            module.__post_init__()
        optional = {
            "model": ModelConfig,
            "train_dataset": DatasetConfig,
            "valid_dataset": DatasetConfig,
        }
        for name, module_type in optional.items():
            module = getattr(self, name)
            if module is not None:
                if not isinstance(module, module_type):
                    raise TypeError(f"{name} must be a {module_type.__name__} or None.")
                module.__post_init__()
        if self.model is not None and self.model.name:
            data = getattr(self, "data", None)
            data_budget = getattr(data, "max_length", None)
            if data_budget is not None:
                validate_config_context_budget(
                    self.model.name, data_budget, name="data.max_length"
                )
            rollout = getattr(self, "rollout", None)
            for field_name in ("max_tokens", "max_length", "max_completion_length"):
                budget = getattr(rollout, field_name, None)
                if budget is not None:
                    validate_config_context_budget(
                        self.model.name, budget, name=f"rollout.{field_name}"
                    )

    def session_kwargs(self) -> dict[str, str]:
        """Resolve legacy defaults per field without mutating the source config."""
        return self.checkpoint.metadata_kwargs() | self.pytrio.service_session.metadata_kwargs()

    def optimizer_params(self) -> dict[str, float]:
        """Preserve the historical trainer-level optimizer adapter."""

        return self.optimizer.optimizer_params()


def _common_modules(settings: Mapping[str, Any]) -> dict[str, Any]:
    """Extract common modules from a modular YAML mapping.

    Older recipe files placed checkpoint and evaluation keys inside
    ``training``. They remain accepted, while new files should use dedicated
    ``checkpoint`` and ``evaluation`` sections.
    """

    training_source = settings.get("training")
    training = _module_values(
        TrainingConfig,
        training_source,
        {"steps": "max_steps", "total_train_steps": "max_steps"},
    )
    optimizer = _module_values(
        OptimizerConfig, settings.get("optimizer"), {"lr": "learning_rate"}
    )
    checkpoint = _module_values(CheckpointConfig, settings.get("checkpoint"))
    evaluation = _module_values(EvaluationConfig, settings.get("evaluation"))
    reporting_source = settings.get("reporting")
    if isinstance(reporting_source, Mapping) and {
        "logging_step",
        "logging_steps",
    }.issubset(reporting_source):
        raise ValueError(
            "reporting.logging_step and reporting.logging_steps cannot both be set."
        )
    reporting = _module_values(
        ReportingConfig,
        reporting_source,
        {"logging_step": "logging_steps"},
    )
    output = _module_values(OutputConfig, settings.get("output"))

    if isinstance(training_source, Mapping):
        checkpoint.update(_module_values(CheckpointConfig, training_source))
        evaluation.update(
            {
                target: training_source[source]
                for source, target in {
                    "eval_steps": "steps",
                    "eval_before_train": "before_train",
                    "eval_after_train": "after_train",
                    "eval_batch_size": "batch_size",
                    "eval_max_batches": "max_batches",
                }.items()
                if source in training_source
            }
        )

    for section in ("logging", "swanlab"):
        legacy_source = settings.get(section)
        if isinstance(legacy_source, Mapping) and {
            "logging_step",
            "logging_steps",
        }.issubset(legacy_source):
            raise ValueError(
                f"{section}.logging_step and {section}.logging_steps cannot both be set."
            )
        reporting.update(
            _module_values(
                ReportingConfig,
                legacy_source,
                {"name": "run_name", "logging_step": "logging_steps"},
            )
        )
    return {
        "model": settings.get("model"),
        "train_dataset": settings.get("train_dataset"),
        "valid_dataset": settings.get("valid_dataset"),
        "training": training,
        "optimizer": optimizer,
        "checkpoint": checkpoint,
        "pytrio": settings.get("pytrio"),
        "evaluation": evaluation,
        "reporting": reporting,
        "output": output,
    }


# ---------------------------------------------------------------------------
# PPO-family modules
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class PPORolloutConfig(_RolloutTemplateCompatibility):
    """Configure prompt rendering and on-policy completion sampling.

    Parameters:
        num_generations (`int`, default `4`):
            Responses sampled for every prompt. Multiple responses are needed
            by group-relative algorithms and improve PPO exploration at extra
            sampling cost.
        max_tokens (`int`, default `512`):
            Maximum completion tokens sent to ``SamplingParams``. This excludes
            prompt tokens.
        temperature (`float`, default `1.0`):
            Logit temperature used by sampling. The current PPO target-logprob
            contract requires exactly ``1.0``.
        top_p (`float`, default `1.0`):
            Nucleus probability mass. The current PPO contract requires ``1.0``
            because target-only logprobs cannot reconstruct truncated support.
        prompt_key (`str`, default `"messages"`):
            Raw dataset field containing text, token IDs or chat messages.
        chat_template_kwargs (`dict`, default `{}`):
            Model-specific options passed to tokenizer chat rendering. Core
            tokenization and generation-prefix controls remain trainer-owned.
        async_rollouts (`bool` or `None`, default `None`):
            Whether to overlap one fixed-snapshot rollout batch with an update.
            ``None`` inherits a saved mode during resume and otherwise means
            synchronous rollouts.
        rollout_prefetch_capacity (`int` or `None`, default `None`):
            Maximum future batches. The single-slot pipeline resolves this to
            one in either mode.
        max_policy_staleness (`int` or `None`, default `None`):
            Maximum rollout-update age. The effective value is one when
            asynchronous rollouts are enabled and zero otherwise.

    PyTRIO supplies the sampling service, so engine topology and serving
    backend settings do not belong in this request-level module.
    """

    num_generations: int = 4
    max_tokens: int = 512
    temperature: float = 1.0
    top_p: float = 1.0
    prompt_key: str = "messages"
    chat_template_kwargs: InitVar[dict[str, Any] | None] = None
    async_rollouts: bool | None = None
    rollout_prefetch_capacity: int | None = None
    max_policy_staleness: int | None = None

    def __post_init__(self, chat_template_kwargs=None) -> None:
        if chat_template_kwargs is not None:
            self._set_template_options(chat_template_kwargs)
        elif not hasattr(self, "_template_options"):
            self._set_template_options({})
        _integer("num_generations", self.num_generations, minimum=1)
        validate_samples_per_prompt(self.num_generations)
        _integer("max_tokens", self.max_tokens, minimum=1)
        _positive("temperature", self.temperature)
        _probability("top_p", self.top_p, include_zero=False)
        _non_empty_string("prompt_key", self.prompt_key)
        _chat_template_options(
            self.chat_template_kwargs, {"tokenize", "add_generation_prompt"}
        )
        self._validate_async_schedule()

    def _validate_async_schedule(self) -> None:
        """Validate the single-slot schedule, including after config edits."""

        if self.async_rollouts is not None and not isinstance(
            self.async_rollouts, bool
        ):
            raise ValueError("rollout.async_rollouts must be a bool or null.")
        if self.rollout_prefetch_capacity is not None:
            _integer(
                "rollout.rollout_prefetch_capacity",
                self.rollout_prefetch_capacity,
                minimum=1,
            )
        if self.max_policy_staleness is not None:
            _integer(
                "rollout.max_policy_staleness", self.max_policy_staleness, minimum=0
            )


# Installed after dataclass generation so the InitVar default remains None.
PPORolloutConfig.chat_template_kwargs = property(
    _RolloutTemplateCompatibility._get_template_options,
    _RolloutTemplateCompatibility._set_template_options,
)


@dataclass(slots=True)
class PPOActorConfig:
    """Configure reward processing, advantage estimation and policy updates.

    Parameters:
        reward_norm (`NormConfig` or `None`, default `None`):
            Optional normalization of scalar outcome rewards before assigning
            them to completion tokens. Standard PPO uses the critic baseline
            and leaves this disabled; GRPO commonly uses group normalization.
        adv_norm (`NormConfig` or `None`, default batch normalization):
            Optional normalization after GAE. Batch centering/scaling stabilizes
            policy updates without changing within-trajectory credit assignment.
        reward_bias (`float`, default `0.0`):
            Additive reward shift applied before scaling.
        reward_scaling (`float`, default `1.0`):
            Positive multiplier applied after ``reward_bias``.
        reward_clip (`float`, default `20.0`):
            Positive symmetric bound applied to shaped outcome rewards.
        discount (`float`, default `1.0`):
            GAE reward discount. One preserves undiscounted final-answer reward.
        gae_lambda (`float`, default `1.0`):
            GAE trace coefficient. One uses full Monte Carlo-style propagation.
        gae_timestep_unit (`"token"`, `"turn"` or `"trajectory"`, default `"token"`):
            Unit over which discount and lambda advance.
        kl_ctl (`float`, default `0.0`):
            Nonnegative coefficient for fixed-reference KL reward. Zero skips
            reference scoring entirely.
        kl_estimator (`"k1"`, `"k2"` or `"k3"`, default `"k1"`):
            Token-level estimator used to convert policy/reference log-ratio
            differences into a KL penalty.
        mask_no_eos_with_zero (`bool`, default `False`):
            Replace task reward with zero for length-truncated responses while
            retaining KL reward and critic bootstrap behavior.
        eps_clip (`float`, default `0.2`):
            Lower and default upper PPO ratio-clipping width.
        eps_clip_higher (`float` or `None`, default `None`):
            Optional asymmetric upper clipping width. ``None`` reuses
            ``eps_clip``.
        c_clip (`float` or `None`, default `None`):
            Optional dual-clip coefficient greater than one for negative
            advantages. ``None`` selects ordinary PPO clipping.
        loss_type (`"ppo"`, `"sapo"` or `"cispo"`, default `"ppo"`):
            Policy surrogate evaluated by the custom loss bridge.
        importance_sampling_level (`"token"` or `"sequence"`, default `"token"`):
            Granularity of the policy ratio. Sequence mode produces the GSPO
            geometric ratio.
        loss_aggregation (`str`, default `"token_mean"`):
            Reduction denominator: active tokens, sequences, prompt groups, or
            a configured constant.
        loss_aggregation_divisor (`float` or `None`, default `None`):
            Positive fixed denominator required only by constant aggregation.
        use_decoupled_loss (`bool`, default `False`):
            Separate rollout behavior logprobs from the proximal denominator.
        recompute_logprob (`bool`, default `False`):
            Re-score rollouts with the current actor before freezing PPO targets.
        rejection_lower (`float` or `None`, default `None`):
            Optional lower behavior/proximal-ratio rejection threshold.
        rejection_upper (`float` or `None`, default `None`):
            Optional upper behavior/proximal-ratio rejection threshold.
        sapo_tau_pos (`float`, default `1.0`):
            SAPO temperature for positive-advantage tokens.
        sapo_tau_neg (`float`, default `1.05`):
            SAPO temperature for non-positive-advantage tokens.
        ppo_n_minibatches (`int`, default `1`):
            Maximum shared actor/critic optimizer partitions per frozen rollout
            batch, capped by active comparison groups. Groups remain intact.
        update_epochs (`int`, default `1`):
            Passes over the same frozen actor targets.
        loss_backend (`"custom"` or `"native"`, default `"custom"`):
            Use Triotune's full loss implementation or PyTRIO's restricted
            built-in PPO loss.
        dynamic_sampling (`bool`, default `False`):
            Reject equal-reward prompt groups and sample replacements.
        max_empty_batches (`int`, default `32`):
            Consecutive uninformative refill limit before dynamic sampling fails.
        overlong_tokens (`int`, default `0`):
            Completion budget where the optional length penalty begins. Zero
            disables that penalty.
        overlong_penalty_factor (`float`, default `1.0`):
            Maximum positive scale of the overlong completion penalty.
        reference_kl_coef (`float`, default `0.0`):
            Coefficient for an independent low-variance K3 reference-KL actor
            objective. Unlike ``kl_ctl``, this term is differentiated directly
            from current-policy logprobs in every custom-loss minibatch and
            never enters rewards, advantages, or critic return targets.

    Adam parameters live in the top-level ``optimizer`` module and generation
    requests live in ``rollout`` so policy behavior is not mixed with runtime
    ownership.
    """

    reward_norm: NormConfig | None = None
    adv_norm: NormConfig | None = field(
        default_factory=lambda: NormConfig("batch", "batch")
    )
    reward_bias: float = 0.0
    reward_scaling: float = 1.0
    reward_clip: float = 20.0
    discount: float = 1.0
    gae_lambda: float = 1.0
    gae_timestep_unit: Literal["token", "turn"] = "token"
    kl_ctl: float = 0.0
    kl_estimator: Literal["k1", "k2", "k3"] = "k1"
    mask_no_eos_with_zero: bool = False
    eps_clip: float = 0.2
    eps_clip_higher: float | None = None
    c_clip: float | None = None
    loss_type: Literal["ppo", "sapo", "cispo"] = "ppo"
    importance_sampling_level: Literal["token", "sequence"] = "token"
    loss_aggregation: Literal[
        "token_mean", "seq_mean", "prompt_mean", "constant"
    ] = "token_mean"
    loss_aggregation_divisor: float | None = None
    use_decoupled_loss: bool = False
    recompute_logprob: bool = False
    rejection_lower: float | None = None
    rejection_upper: float | None = None
    sapo_tau_pos: float = 1.0
    sapo_tau_neg: float = 1.05
    ppo_n_minibatches: int = 1
    update_epochs: int = 1
    loss_backend: Literal["custom", "native"] = "custom"
    dynamic_sampling: bool = False
    max_empty_batches: int = 32
    overlong_tokens: int = 0
    overlong_penalty_factor: float = 1.0
    # Append opt-in objective fields so every established positional
    # constructor argument keeps its historical index.
    reference_kl_coef: float = 0.0

    def __post_init__(self) -> None:
        for name in ("reward_norm", "adv_norm"):
            value = getattr(self, name)
            if isinstance(value, Mapping):
                value = NormConfig(**dict(value))
                setattr(self, name, value)
            if value is not None and not isinstance(value, NormConfig):
                raise ValueError(f"{name} must be a NormConfig or None.")
        for name in (
            "mask_no_eos_with_zero",
            "use_decoupled_loss",
            "recompute_logprob",
            "dynamic_sampling",
        ):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be boolean.")
        for name in ("ppo_n_minibatches", "update_epochs", "max_empty_batches"):
            _integer(name, getattr(self, name), minimum=1)
        _integer("overlong_tokens", self.overlong_tokens, minimum=0)
        for name in (
            "reward_scaling",
            "reward_clip",
            "sapo_tau_pos",
            "sapo_tau_neg",
        ):
            _positive(name, getattr(self, name))
        for name in (
            "eps_clip",
            "kl_ctl",
            "overlong_penalty_factor",
            "reference_kl_coef",
        ):
            _nonnegative(name, getattr(self, name))
        for name in ("discount", "gae_lambda"):
            _probability(name, getattr(self, name), include_zero=True)
        if not math.isfinite(self.reward_bias) or self.eps_clip > 1:
            raise ValueError("reward_bias must be finite and eps_clip <= 1.")
        for name in ("eps_clip_higher", "rejection_lower", "rejection_upper"):
            value = getattr(self, name)
            if value is not None:
                _positive(name, value)
        if self.c_clip is not None and (
            not math.isfinite(self.c_clip) or self.c_clip <= 1
        ):
            raise ValueError("c_clip must be finite and > 1.")
        choices = {
            "gae_timestep_unit": ("token", "turn", "trajectory"),
            "kl_estimator": ("k1", "k2", "k3"),
            "loss_type": ("ppo", "sapo", "cispo"),
            "importance_sampling_level": ("token", "sequence"),
            "loss_aggregation": (
                "token_mean",
                "seq_mean",
                "prompt_mean",
                "constant",
            ),
            "loss_backend": ("custom", "native"),
        }
        for name, allowed in choices.items():
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} must be one of {allowed}.")
        if self.loss_aggregation == "constant":
            _positive("loss_aggregation_divisor", self.loss_aggregation_divisor)
        elif self.loss_aggregation_divisor is not None:
            raise ValueError(
                "loss_aggregation_divisor only applies to constant reduction."
            )
        if self.loss_type == "sapo" and self.use_decoupled_loss:
            raise ValueError("SAPO requires use_decoupled_loss=False.")
        if self.loss_type == "cispo" and (
            self.importance_sampling_level != "token"
            or self.eps_clip_higher is None
        ):
            raise ValueError("CISPO requires token ratios and eps_clip_higher.")
        if (
            self.rejection_lower is not None
            and self.rejection_upper is not None
            and self.rejection_lower > self.rejection_upper
        ):
            raise ValueError("rejection_lower must not exceed rejection_upper.")
        if (
            self.rejection_lower is not None or self.rejection_upper is not None
        ) and not self.use_decoupled_loss:
            raise ValueError("Behavior rejection requires use_decoupled_loss=True.")
        if self.kl_ctl and self.reference_kl_coef:
            raise ValueError(
                "Use either KL-as-reward (kl_ctl) or independent reference KL, not both."
            )
        if self.reference_kl_coef and self.loss_backend != "custom":
            raise ValueError("Independent reference KL requires loss_backend=custom.")
        if self.loss_backend == "native" and not self.native_compatible:
            raise ValueError(
                "Native PPO only supports token_mean, token ratios and ordinary "
                "clipping; use custom."
            )

    @property
    def native_compatible(self) -> bool:
        """Return whether PyTRIO's built-in PPO loss can represent this actor."""

        return (
            self.loss_type == "ppo"
            and self.importance_sampling_level == "token"
            and self.loss_aggregation == "token_mean"
            and self.c_clip is None
            and self.rejection_lower is None
            and self.rejection_upper is None
            and not self.use_decoupled_loss
            and not self.reference_kl_coef
        )


@dataclass(slots=True)
class PPOCriticConfig:
    """Configure the independent PyTRIO critic and its optimizer.

    Parameters:
        enabled (`bool`, default `True`):
            Create and train the critic. Standard PPO enables it; GRPO-family
            reward baselines usually disable it.
        lora_rank (`int` or `None`, default `None`):
            Critic adapter rank. ``None`` reuses the actor rank supplied to the
            trainer.
        optimizer (`OptimizerConfig`, default standard AdamW config):
            Complete independent optimizer settings. When omitted by
            ``PPOConfig``, they are copied from the actor optimizer.
        token_ids (`pair[int]` or `None`, default `None`):
            Positive/negative marker token IDs used for value readout. ``None``
            discovers the single-token encodings of ``"1"`` and ``"0"``.
        value_scale (`float`, default `1.0`):
            Positive multiplier on the marker logprob difference.
        value_bias (`float`, default `0.0`):
            Additive calibration term for every predicted value.
        eps_clip (`float`, default `0.2`):
            Symmetric clipping width for PPO-style value regression.
        n_minibatches (`int` or `None`, default `None`):
            Deprecated compatibility field. None follows actor.ppo_n_minibatches;
            an explicit value must equal it. Both components share partitions.
        update_epochs (`int`, default `1`):
            Passes over the same frozen return targets.

    The critic is a separate LoRA training client and estimates an unbounded
    scalar from the difference between two marker-token log probabilities.
    """

    enabled: bool = True
    lora_rank: int | None = None
    optimizer: OptimizerConfig | Mapping[str, Any] = field(
        default_factory=OptimizerConfig
    )
    token_ids: tuple[int, int] | list[int] | None = None
    value_scale: float = 1.0
    value_bias: float = 0.0
    eps_clip: float = 0.2
    n_minibatches: int | None = None
    update_epochs: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError("critic.enabled must be boolean.")
        if self.lora_rank is not None:
            _integer("critic.lora_rank", self.lora_rank, minimum=1)
        self.optimizer = _coerce_optimizer(self.optimizer)
        self.optimizer.__post_init__()
        if self.token_ids is not None and (
            not isinstance(self.token_ids, (tuple, list))
            or len(self.token_ids) != 2
            or any(
                isinstance(token, bool) or not isinstance(token, int) or token < 0
                for token in self.token_ids
            )
            or self.token_ids[0] == self.token_ids[1]
        ):
            raise ValueError(
                "critic.token_ids must contain two distinct nonnegative token IDs."
            )
        _positive("critic.value_scale", self.value_scale)
        if not math.isfinite(self.value_bias):
            raise ValueError("critic.value_bias must be finite.")
        _nonnegative("critic.eps_clip", self.eps_clip)
        if self.n_minibatches is not None:
            _integer("critic.n_minibatches", self.n_minibatches, minimum=1)
        _integer("critic.update_epochs", self.update_epochs, minimum=1)


@dataclass(init=False)
class PPOConfig(BaseTrainerConfig):
    """Compose a complete PPO-family experiment from functional modules.

    Parameters:
        model (`ModelConfig` or `None`): Trainable actor model and LoRA rank.
        train_dataset (`DatasetConfig` or `None`): Raw prompt training source.
        valid_dataset (`DatasetConfig` or `None`): Optional evaluation source.
        reference (`ReferenceConfig` or `None`): Frozen KL-scoring model. A
            missing reference reuses the actor's unmodified base model.
        training (`TrainingConfig`): Prompt batch size, step limit and seed.
        optimizer (`OptimizerConfig`): AdamW settings for the policy actor.
        pytrio (``PyTRIOConfig``): Per-resource display names and descriptions.
        checkpoint (`CheckpointConfig`): Periodic actor/critic save cadence.
        evaluation (`EvaluationConfig`): Reward-evaluation schedule. Evaluation
            does not change policy state; it samples the current actor on
            validation prompts and aggregates the configured task reward.
        reporting (`ReportingConfig`): Terminal and experiment metrics.
        output (`OutputConfig`): Local run directory and lifecycle artifacts.
        rollout (`PPORolloutConfig`): Prompt rendering and generation requests.
        actor (`PPOActorConfig`): Reward, GAE and clipped policy objective.
        critic (`PPOCriticConfig`): Independent value model and optimizer.
        algorithm_name (`str`): Stable preset identity used by local run artifacts.

    ``for_algorithm`` applies GRPO-family presets without changing the trainer
    class. ``from_modules`` is the preferred YAML boundary; direct construction
    is useful when a program already owns typed module instances.
    """

    rollout: PPORolloutConfig
    data: DatasetSourcesConfig
    actor: PPOActorConfig
    critic: PPOCriticConfig
    reference: ReferenceConfig | None
    algorithm_name: str

    _PPO_ROUTES: ClassVar[dict[str, tuple[str, ...]]] = {
        "num_generations": ("rollout", "num_generations"),
        "max_tokens": ("rollout", "max_tokens"),
        "temperature": ("rollout", "temperature"),
        "top_p": ("rollout", "top_p"),
        "prompt_key": ("rollout", "prompt_key"),
        "async_rollouts": ("rollout", "async_rollouts"),
        "rollout_prefetch_capacity": ("rollout", "rollout_prefetch_capacity"),
        "max_policy_staleness": ("rollout", "max_policy_staleness"),
        **{item.name: ("actor", item.name) for item in fields(PPOActorConfig)},
        "use_critic": ("critic", "enabled"),
        "critic_lora_rank": ("critic", "lora_rank"),
        "critic_learning_rate": ("critic", "optimizer", "learning_rate"),
        "critic_token_ids": ("critic", "token_ids"),
        "critic_value_scale": ("critic", "value_scale"),
        "critic_value_bias": ("critic", "value_bias"),
        "critic_eps_clip": ("critic", "eps_clip"),
        "critic_n_minibatches": ("critic", "n_minibatches"),
        "critic_update_epochs": ("critic", "update_epochs"),
        "chat_template_kwargs": ("data", "chat_template_kwargs"),
        "template_name": ("data", "template_name"),
    }

    def __init__(
        self,
        *,
        model=None,
        train_dataset=None,
        valid_dataset=None,
        reference=None,
        training=None,
        optimizer=None,
        checkpoint=None,
        pytrio=None,
        evaluation=None,
        reporting=None,
        output=None,
        data=None,
        rollout=None,
        actor=None,
        critic=None,
        algorithm_plan=None,
        algorithm_name="ppo-family",
        **legacy: Any,
    ) -> None:
        data, rollout = _normalize_template_inputs(data, legacy, rollout)
        data = _coerce_data_config(
            data,
            DatasetSourcesConfig,
            train_dataset=train_dataset,
            valid_dataset=valid_dataset,
        )
        configured_train = train_dataset or (data.train_dataset[0] if len(data.train_dataset) == 1 else None)
        configured_valid = valid_dataset or (data.valid_dataset[0] if len(data.valid_dataset) == 1 else None)
        self._init_common(
            training,
            optimizer,
            checkpoint,
            evaluation,
            reporting,
            output,
            pytrio=pytrio,
            model=model,
            train_dataset=configured_train,
            valid_dataset=configured_valid,
        )
        # Apply shared legacy overrides before constructing the critic. An
        # omitted critic optimizer inherits the final actor optimizer values,
        # including a legacy ``learning_rate=...`` override.
        common_legacy = {
            name: legacy.pop(name)
            for name in tuple(legacy)
            if name in self._COMMON_ROUTES
        }
        self._apply_legacy(common_legacy)
        object.__setattr__(self, "data", data)
        object.__setattr__(self, "rollout", _coerce_module(rollout, PPORolloutConfig))
        self.rollout._bind_template_data(self.data)
        object.__setattr__(self, "actor", _coerce_module(actor, PPOActorConfig))
        object.__setattr__(
            self,
            "reference",
            None
            if reference is None
            else _coerce_module(reference, ReferenceConfig),
        )
        critic_values = dict(critic) if isinstance(critic, Mapping) else critic
        if isinstance(critic_values, dict):
            critic_values.setdefault("optimizer", asdict(self.optimizer))
        elif critic_values is None:
            critic_values = {"optimizer": asdict(self.optimizer)}
        object.__setattr__(
            self, "critic", _coerce_module(critic_values, PPOCriticConfig)
        )
        # Runtime plugins are Python objects and intentionally stay outside
        # YAML serialization; the trainer consumes this optional plan directly.
        self.algorithm_plan = algorithm_plan
        _non_empty_string("algorithm_name", algorithm_name)
        normalized_algorithm = algorithm_name.strip().lower().replace("_", "-")
        if any(
            character not in "abcdefghijklmnopqrstuvwxyz0123456789-"
            for character in normalized_algorithm
        ):
            raise ValueError(
                "algorithm_name must contain lowercase letters, digits or hyphens."
            )
        self.algorithm_name = normalized_algorithm
        self._apply_legacy(legacy)
        self.__post_init__()

    # Checkpoints persist this algorithm contract separately from their JSON
    # schema version: matching numeric counts do not imply matching partitions.
    MINIBATCH_STRATEGY: ClassVar[str] = "shared-comparison-groups-v1"

    @classmethod
    def _flat_routes(cls) -> dict[str, tuple[str, ...]]:
        return {**cls._COMMON_ROUTES, **cls._PPO_ROUTES}

    def __post_init__(self) -> None:
        BaseTrainerConfig.__post_init__(self)
        if not isinstance(self.data, DatasetSourcesConfig):
            raise TypeError("data must be a DatasetSourcesConfig.")
        if not isinstance(self.rollout, PPORolloutConfig):
            raise TypeError("rollout must be a PPORolloutConfig.")
        if not isinstance(self.actor, PPOActorConfig):
            raise TypeError("actor must be a PPOActorConfig.")
        if not isinstance(self.critic, PPOCriticConfig):
            raise TypeError("critic must be a PPOCriticConfig.")
        if self.reference is not None and not isinstance(
            self.reference, ReferenceConfig
        ):
            raise TypeError("reference must be a ReferenceConfig or None.")
        self.data.__post_init__()
        self.rollout.__post_init__()
        self.actor.__post_init__()
        self.critic.__post_init__()
        self.validate_minibatches()
        if self.ppo_n_minibatches > self.batch_size:
            warnings.warn(
                f"actor.ppo_n_minibatches={self.ppo_n_minibatches} exceeds the "
                f"usual batch capacity {self.batch_size}; runtime minibatches "
                "will be capped by active comparison groups.",
                UserWarning,
                stacklevel=2,
            )
        if self.reference is not None:
            self.reference.__post_init__()
        if self.actor.overlong_tokens > self.rollout.max_tokens:
            raise ValueError("overlong_tokens must not exceed rollout.max_tokens.")
        if self.actor.dynamic_sampling and self.rollout.num_generations < 2:
            raise ValueError("Dynamic sampling requires at least two responses per prompt.")
        if self.rollout.temperature != 1.0 or self.rollout.top_p != 1.0:
            raise NotImplementedError(
                "Use temperature=1 and top_p=1: target-only training logprobs "
                "cannot reconstruct temperature/nucleus normalization."
            )

    def validate_minibatches(self) -> None:
        """Validate the shared count at configuration and execution boundaries.

        None follows the actor's current count. Preserve explicit legacy values
        so a later configuration mutation cannot silently change critic update
        frequency; equality is required whenever the configuration is checked.
        """
        _integer("actor.ppo_n_minibatches", self.ppo_n_minibatches, minimum=1)
        legacy = self.critic.n_minibatches
        if legacy is not None:
            _integer("critic.n_minibatches", legacy, minimum=1)
            if legacy != self.ppo_n_minibatches:
                raise ValueError(
                    "critic.n_minibatches must equal actor.ppo_n_minibatches: "
                    "actor and critic share comparison-group partitions. "
                    "Remove critic.n_minibatches or set it to null."
                )
            warnings.warn(
                "critic.n_minibatches is deprecated; remove it or set it to null "
                "to follow actor.ppo_n_minibatches.",
                DeprecationWarning,
                stacklevel=2,
            )

    @property
    def native_compatible(self) -> bool:
        return self.actor.native_compatible

    ALGORITHMS: ClassVar = {
        "ppo": dict,
        "grpo": dict,
        "drgrpo": lambda: {"reward_norm": NormConfig("group", None)},
        "liteppo": lambda: {"reward_norm": NormConfig("group", "batch")},
        "rloo": lambda: {"reward_norm": NormConfig("group", None, mean_leave1out=True)},
        "reinforce": lambda: {"reward_norm": None},
        "reinforce_baseline": lambda: {"reward_norm": NormConfig("group", None)},
        "gspo": lambda: {"importance_sampling_level": "sequence"},
        "sapo": lambda: {"loss_type": "sapo"},
        "cispo": lambda: {"loss_type": "cispo", "eps_clip": 1.0, "eps_clip_higher": 4.0},
        "dapo": lambda: {
            "dynamic_sampling": True, "eps_clip": 0.2, "eps_clip_higher": 0.28,
            "overlong_tokens": 128,
        },
    }

    @classmethod
    def for_algorithm(cls, name: str, **overrides: Any) -> PPOConfig:
        """Apply a PPO-family preset, then let explicit overrides win."""

        if name not in cls.ALGORITHMS:
            raise ValueError(f"Unknown PPO preset: {name!r}.")
        actor_defaults = {"reward_norm": None if name == "ppo" else NormConfig()}
        actor_defaults.update(cls.ALGORITHMS[name]())
        critic_defaults = {"enabled": name == "ppo"}

        actor = overrides.pop("actor", None)
        if isinstance(actor, Mapping):
            actor = {**actor_defaults, **dict(actor)}
        elif actor is None:
            actor = actor_defaults
        critic = overrides.pop("critic", None)
        if isinstance(critic, Mapping):
            critic = {**critic_defaults, **dict(critic)}
        elif critic is None:
            critic = critic_defaults
        algorithm_name = overrides.pop("algorithm_name", name)
        return cls(
            actor=actor,
            critic=critic,
            algorithm_name=algorithm_name,
            **overrides,
        )

    @classmethod
    def from_modules(
        cls, settings: Mapping[str, Any], **overrides: Any
    ) -> PPOConfig:
        """Build a PPO configuration from independent YAML module sections."""

        if not isinstance(settings, Mapping):
            raise TypeError("PPO settings must be a mapping.")
        algorithm = settings.get("algorithm", "grpo")
        if isinstance(algorithm, Mapping):
            algorithm = algorithm.get("name")
        if not isinstance(algorithm, str) or not algorithm.strip():
            raise ValueError("algorithm must be a non-empty string.")
        algorithm = algorithm.strip().lower()

        modules: dict[str, Any] = _common_modules(settings)
        modules["data"] = _module_values(DatasetSourcesConfig, settings.get("data"))
        rollout = _module_values(
            PPORolloutConfig,
            settings.get("rollout") or settings.get("gconfig"),
            {
                "group_size": "num_generations",
                "n_samples": "num_generations",
                "max_new_tokens": "max_tokens",
            },
        )
        actor_source = settings.get("actor")
        actor = _module_values(PPOActorConfig, actor_source)
        if isinstance(actor_source, Mapping) and isinstance(
            actor_source.get("optimizer"), Mapping
        ):
            modules["optimizer"].update(
                _module_values(
                    OptimizerConfig,
                    actor_source["optimizer"],
                    {"lr": "learning_rate"},
                )
            )
        critic_source = settings.get("critic")
        critic = _module_values(
            PPOCriticConfig,
            critic_source,
            {
                "learning_rate": "optimizer",
                "lr": "optimizer",
                "critic_learning_rate": "optimizer",
                "critic_lora_rank": "lora_rank",
                "critic_token_ids": "token_ids",
                "critic_value_scale": "value_scale",
                "critic_value_bias": "value_bias",
                "critic_eps_clip": "eps_clip",
                "critic_n_minibatches": "n_minibatches",
                "critic_update_epochs": "update_epochs",
            },
        )
        if isinstance(critic.get("optimizer"), (int, float)):
            critic["optimizer"] = {"learning_rate": critic["optimizer"]}
        if isinstance(critic_source, Mapping) and isinstance(
            critic_source.get("optimizer"), Mapping
        ):
            critic["optimizer"] = _module_values(
                OptimizerConfig,
                critic_source["optimizer"],
                {"lr": "learning_rate"},
            )

        legacy = settings.get(algorithm)
        if isinstance(legacy, Mapping):
            aliases = {
                "group_size": "num_generations",
                "max_new_tokens": "max_tokens",
                "lr": "learning_rate",
            }
            flat = {aliases.get(key, key): value for key, value in legacy.items()}
            overrides = {**flat, **overrides}
        for name in ("reward_norm", "adv_norm"):
            if isinstance(overrides.get(name), Mapping):
                overrides[name] = NormConfig(**dict(overrides[name]))
        modules.update(
            reference=_reference_values(settings.get("reference")),
            rollout=rollout,
            actor=actor,
            critic=critic,
        )
        modules.update(overrides)
        return cls.for_algorithm(algorithm, **modules)


# ---------------------------------------------------------------------------
# DPO modules
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class DPODataConfig(DatasetSourcesConfig):
    """Configure preference-pair validation and prompt rendering.

    Parameters:
        max_length (`int` or `None`, default `1024`):
            Maximum prompt-plus-completion token count. DPO rejects overlong
            pairs rather than truncating alternatives asymmetrically; ``None``
            removes the explicit limit.
        prompt_key (`str`, default `"messages"`):
            Dataset field shared by chosen and rejected completions.
        add_eos_token (`bool`, default `True`):
            Append EOS to each completion when absent so preference likelihood
            includes termination behavior.
        chat_template_kwargs (`dict`, default `{}`):
            Model-specific tokenizer template options excluding controls owned
            by preference preparation.
    """

    max_length: int | None = 1024
    prompt_key: str = "messages"
    add_eos_token: bool = True

    def __post_init__(self) -> None:
        DatasetSourcesConfig.__post_init__(self)
        if self.max_length is not None:
            _integer("max_length", self.max_length, minimum=2)
        _non_empty_string("prompt_key", self.prompt_key)
        if not isinstance(self.add_eos_token, bool):
            raise ValueError("add_eos_token must be boolean.")
        _chat_template_options(
            self.chat_template_kwargs, {"tokenize", "add_generation_prompt"}
        )


@dataclass(slots=True)
class DPOObjectiveConfig:
    """Configure the pairwise DPO objective.

    Parameters:
        beta (`float`, default `0.1`):
            Positive scale on the policy-versus-reference log-ratio margin.
            Larger values enforce stronger preference separation but can make
            gradients more sensitive to reference-score differences.
    """

    beta: float = 0.1

    def __post_init__(self) -> None:
        _positive("beta", self.beta)


@dataclass(init=False)
class DPOConfig(BaseTrainerConfig):
    """Compose DPO runtime, optimizer, data and objective modules.

    Parameters:
        model (`ModelConfig` or `None`): Trainable policy model and LoRA rank.
        train_dataset (`DatasetConfig` or `None`): Preference training source.
        valid_dataset (`DatasetConfig` or `None`): Optional preference evaluation source.
        reference (`ReferenceConfig` or `None`): Frozen model used to compute
            policy-versus-reference log-ratios. ``None`` reuses the policy base.
        training (`TrainingConfig`): Pair batch size, step limit and seed.
        optimizer (`OptimizerConfig`): AdamW settings for policy updates.
        pytrio (``PyTRIOConfig``): Per-resource display names and descriptions.
        checkpoint (`CheckpointConfig`): Periodic checkpoint cadence.
        evaluation (`EvaluationConfig`): Preference evaluation schedule.
        reporting (`ReportingConfig`): Metric backend and flush cadence.
        output (`OutputConfig`): Local run directory and lifecycle artifacts.
        data (`DPODataConfig`): Preference validation and prompt rendering.
        objective (`DPOObjectiveConfig`): Pairwise DPO loss coefficients.
    """

    data: DPODataConfig
    objective: DPOObjectiveConfig
    reference: ReferenceConfig | None

    _DPO_ROUTES: ClassVar[dict[str, tuple[str, ...]]] = {
        **{
            item.name: ("data", item.name)
            for item in fields(DPODataConfig)
            if item.name not in _DATASET_SOURCE_FIELD_NAMES
        },
        **{item.name: ("objective", item.name) for item in fields(DPOObjectiveConfig)},
        "chat_template_kwargs": ("data", "chat_template_kwargs"),
        "template_name": ("data", "template_name"),
    }

    def __init__(
        self, *, model=None, train_dataset=None, valid_dataset=None, reference=None,
        data=None, objective=None, training=None, optimizer=None, checkpoint=None,
        evaluation=None, reporting=None, output=None, pytrio=None, **legacy
    ):
        data, _ = _normalize_template_inputs(data, legacy)
        data = _coerce_data_config(
            data,
            DPODataConfig,
            train_dataset=train_dataset,
            valid_dataset=valid_dataset,
        )
        configured_train = train_dataset or (data.train_dataset[0] if len(data.train_dataset) == 1 else None)
        configured_valid = valid_dataset or (data.valid_dataset[0] if len(data.valid_dataset) == 1 else None)
        self._init_common(
            training, optimizer, checkpoint, evaluation, reporting, output,
            pytrio=pytrio,
            model=model, train_dataset=configured_train, valid_dataset=configured_valid,
            learning_rate=5e-6, project="trio-cookbook-dpo",
        )
        object.__setattr__(
            self,
            "reference",
            None
            if reference is None
            else _coerce_module(reference, ReferenceConfig),
        )
        object.__setattr__(self, "data", data)
        object.__setattr__(self, "objective", _coerce_module(objective, DPOObjectiveConfig))
        self._apply_legacy(legacy)
        self.__post_init__()

    @classmethod
    def _flat_routes(cls):
        return {**cls._COMMON_ROUTES, **cls._DPO_ROUTES}

    def __post_init__(self) -> None:
        BaseTrainerConfig.__post_init__(self)
        if not isinstance(self.data, DPODataConfig):
            raise TypeError("data must be a DPODataConfig.")
        if not isinstance(self.objective, DPOObjectiveConfig):
            raise TypeError("objective must be a DPOObjectiveConfig.")
        if self.reference is not None and not isinstance(
            self.reference, ReferenceConfig
        ):
            raise TypeError("reference must be a ReferenceConfig or None.")
        self.data.__post_init__()
        self.objective.__post_init__()
        if self.reference is not None:
            self.reference.__post_init__()

    @classmethod
    def from_modules(cls, settings: Mapping[str, Any], **overrides: Any):
        """Build DPO modules from YAML sections and legacy ``dpo`` keys."""

        modules = _common_modules(settings)
        legacy = settings.get("dpo")
        if isinstance(legacy, Mapping):
            overrides = {**legacy, **overrides}
        modules["data"] = _module_values(DPODataConfig, settings.get("data"))
        modules["objective"] = _module_values(
            DPOObjectiveConfig, settings.get("objective")
        )
        modules["reference"] = _reference_values(settings.get("reference"))
        modules.update(overrides)
        return cls(**modules)


# ---------------------------------------------------------------------------
# SFT modules
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class SFTDataConfig(DatasetSourcesConfig):
    """Configure SFT tokenization, truncation and supervision masks.

    Parameters:
        max_length (`int` or `None`, default `1024`):
            Maximum sequence tokens after right truncation. ``None`` preserves
            the complete sequence.
        dataset_text_field (`str`, default `"text"`):
            Plain-text fallback key when a row has no messages, token IDs, or
            prompt/completion pair.
        completion_only_loss (`bool` or `None`, default `None`):
            Mask prompt tokens in paired examples. ``None`` enables this
            automatically for prompt/completion rows only.
        assistant_only_loss (`bool`, default `False`):
            Train only assistant spans in conversations. Enabling it requires a
            chat template that returns an assistant-token mask.
        add_eos_token (`bool`, default `True`):
            Append EOS to raw non-conversational examples when absent.
        chat_template_kwargs (`dict`, default `{}`):
            Model-specific tokenizer template options excluding return-shape
            and masking arguments owned by SFT preparation.
        template_name (`str` or `None`, default `None`):
            Explicit shared conversation format; "qwen4_moe" requires the
            native Qwen4 Python tokenizer. None uses the tokenizer directly.
    """

    max_length: int | None = 1024
    dataset_text_field: str = "text"
    completion_only_loss: bool | None = None
    assistant_only_loss: bool = False
    add_eos_token: bool = True

    def __post_init__(self) -> None:
        DatasetSourcesConfig.__post_init__(self)
        if self.template_name is not None and self.template_name != "qwen4_moe":
            raise ValueError("template_name must be 'qwen4_moe' or None.")
        if self.max_length is not None:
            _integer("max_length", self.max_length, minimum=2)
        _non_empty_string("dataset_text_field", self.dataset_text_field)
        if self.completion_only_loss is not None and not isinstance(
            self.completion_only_loss, bool
        ):
            raise ValueError("completion_only_loss must be boolean or None.")
        for name in ("assistant_only_loss", "add_eos_token"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be boolean.")
        _chat_template_options(
            self.chat_template_kwargs,
            {
                "tokenize",
                "add_generation_prompt",
                "return_dict",
                "return_assistant_tokens_mask",
            },
        )


@dataclass(slots=True)
class SFTExecutionConfig:
    """Bound the number of asynchronous PyTRIO batches in flight.

    Parameters:
        max_in_flight (`int`, default `32`):
            Maximum submitted batches awaiting completion. A larger value can
            improve remote pipeline utilization but retains more batch state in
            local memory.
    """

    max_in_flight: int = 32

    def __post_init__(self) -> None:
        _integer("max_in_flight", self.max_in_flight, minimum=1)


@dataclass(init=False)
class SFTConfig(BaseTrainerConfig):
    """Compose SFT runtime, optimizer, data and async execution modules.

    Parameters:
        model (`ModelConfig` or `None`): Trainable language model and LoRA rank.
        train_dataset (`DatasetConfig` or `None`): Supervised training source.
        valid_dataset (`DatasetConfig` or `None`): Optional loss-evaluation source.
        training (`TrainingConfig`): Sequence batch size, step limit and seed.
        optimizer (`OptimizerConfig`): AdamW settings for language-model updates.
        pytrio (``PyTRIOConfig``): Per-resource display names and descriptions.
        checkpoint (`CheckpointConfig`): Periodic checkpoint cadence.
        evaluation (`EvaluationConfig`): Token-loss evaluation schedule.
        reporting (`ReportingConfig`): Metric backend and run metadata.
        output (`OutputConfig`): Local run directory and lifecycle artifacts.
        data (`SFTDataConfig`): Tokenization and supervision-mask policy.
        execution (`SFTExecutionConfig`): Asynchronous request backpressure.
    """

    data: SFTDataConfig
    execution: SFTExecutionConfig

    _SFT_ROUTES: ClassVar[dict[str, tuple[str, ...]]] = {
        **{
            item.name: ("data", item.name)
            for item in fields(SFTDataConfig)
            if item.name not in _DATASET_SOURCE_FIELD_NAMES
        },
        **{item.name: ("execution", item.name) for item in fields(SFTExecutionConfig)},
        "chat_template_kwargs": ("data", "chat_template_kwargs"),
        "template_name": ("data", "template_name"),
    }

    def __init__(
        self, *, model=None, train_dataset=None, valid_dataset=None, data=None,
        execution=None, training=None, optimizer=None, checkpoint=None,
        evaluation=None, reporting=None, output=None, pytrio=None, **legacy
    ):
        data, _ = _normalize_template_inputs(data, legacy)
        data = _coerce_data_config(
            data,
            SFTDataConfig,
            train_dataset=train_dataset,
            valid_dataset=valid_dataset,
        )
        configured_train = train_dataset or (data.train_dataset[0] if len(data.train_dataset) == 1 else None)
        configured_valid = valid_dataset or (data.valid_dataset[0] if len(data.valid_dataset) == 1 else None)
        self._init_common(
            training, optimizer, checkpoint, evaluation, reporting, output,
            pytrio=pytrio,
            model=model, train_dataset=configured_train, valid_dataset=configured_valid,
            learning_rate=2e-5, project="trio-cookbook-sft",
        )
        object.__setattr__(self, "data", data)
        object.__setattr__(self, "execution", _coerce_module(execution, SFTExecutionConfig))
        self._apply_legacy(legacy)
        self.__post_init__()

    @classmethod
    def _flat_routes(cls):
        return {**cls._COMMON_ROUTES, **cls._SFT_ROUTES}

    def __post_init__(self) -> None:
        BaseTrainerConfig.__post_init__(self)
        if not isinstance(self.data, SFTDataConfig):
            raise TypeError("data must be a SFTDataConfig.")
        if not isinstance(self.execution, SFTExecutionConfig):
            raise TypeError("execution must be a SFTExecutionConfig.")
        self.data.__post_init__()
        self.execution.__post_init__()

    @classmethod
    def from_modules(cls, settings: Mapping[str, Any], **overrides: Any):
        """Build SFT modules from YAML sections and legacy ``sft`` keys."""

        modules = _common_modules(settings)
        legacy = settings.get("sft")
        if isinstance(legacy, Mapping):
            overrides = {**legacy, **overrides}
        modules["data"] = _module_values(SFTDataConfig, settings.get("data"))
        modules["execution"] = _module_values(
            SFTExecutionConfig, settings.get("execution")
        )
        modules.update(overrides)
        return cls(**modules)


# ---------------------------------------------------------------------------
# OPD modules
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class OPDRolloutConfig(_RolloutTemplateCompatibility):
    """Configure student sampling, sequence limits and prompt rendering.

    Parameters:
        num_generations (`int`, default `1`):
            Student completions sampled for each prompt before teacher scoring.
        max_completion_length (`int`, default `512`):
            Maximum sampled completion tokens.
        max_length (`int` or `None`, default `2048`):
            Total prompt-plus-completion token budget. ``None`` removes the
            explicit total limit while keeping the completion limit.
        prompt_key (`str`, default `"messages"`):
            Dataset field containing the student generation prompt.
        add_generation_prompt (`bool`, default `True`):
            Ask the chat template to append the assistant prefix.
        chat_template_kwargs (`dict`, default `{}`):
            Model-specific prompt-rendering options excluding tokenizer and
            generation-prefix controls owned by OPD.
        stop (`list[str]` or `None`, default `None`):
            Optional nonempty stop strings passed to student sampling. ``None``
            relies on model EOS behavior.
    """

    num_generations: int = 1
    max_completion_length: int = 512
    max_length: int | None = 2048
    prompt_key: str = "messages"
    add_generation_prompt: bool = True
    chat_template_kwargs: InitVar[dict[str, Any] | None] = None
    stop: list[str] | None = None

    def __post_init__(self, chat_template_kwargs=None) -> None:
        if chat_template_kwargs is not None:
            self._set_template_options(chat_template_kwargs)
        elif not hasattr(self, "_template_options"):
            self._set_template_options({})
        _integer("num_generations", self.num_generations, minimum=1)
        validate_samples_per_prompt(self.num_generations)
        _integer("max_completion_length", self.max_completion_length, minimum=1)
        if self.max_length is not None:
            _integer("max_length", self.max_length, minimum=2)
        _non_empty_string("prompt_key", self.prompt_key)
        if not isinstance(self.add_generation_prompt, bool):
            raise ValueError("add_generation_prompt must be boolean.")
        _chat_template_options(
            self.chat_template_kwargs, {"tokenize", "add_generation_prompt"}
        )
        if self.stop is not None and (
            not isinstance(self.stop, list)
            or not self.stop
            or any(not isinstance(value, str) or not value for value in self.stop)
        ):
            raise ValueError("stop must be a non-empty list of non-empty strings or None.")


# Installed after dataclass generation so the InitVar default remains None.
OPDRolloutConfig.chat_template_kwargs = property(
    _RolloutTemplateCompatibility._get_template_options,
    _RolloutTemplateCompatibility._set_template_options,
)


@dataclass(slots=True)
class OPDExecutionConfig:
    """Bound concurrent student sampling and teacher-scoring requests.

    Parameters:
        max_concurrent_sampling (`int`, default `16`):
            Maximum simultaneous student rollout requests.
        max_concurrent_scoring (`int`, default `32`):
            Maximum simultaneous fixed-teacher logprob requests. This may be
            larger because scoring does not autoregressively decode.
    """

    max_concurrent_sampling: int = 16
    max_concurrent_scoring: int = 32

    def __post_init__(self) -> None:
        _integer("max_concurrent_sampling", self.max_concurrent_sampling, minimum=1)
        _integer("max_concurrent_scoring", self.max_concurrent_scoring, minimum=1)


@dataclass(slots=True)
class OPDObjectiveConfig:
    """Configure sampled reverse-KL targets and importance weighting.

    Parameters:
        kl_coef (`float`, default `1.0`):
            Positive multiplier on sampled teacher-minus-student logprob signal.
        discount_factor (`float`, default `0.0`):
            Future-token signal discount. Zero keeps immediate token targets;
            one propagates the full future sum.
        importance_ratio_cap (`float` or `None`, default `5.0`):
            One-sided upper cap on detached current/behavior importance ratios.
            ``None`` restores unbounded importance sampling.
    """

    kl_coef: float = 1.0
    discount_factor: float = 0.0
    importance_ratio_cap: float | None = 5.0

    def __post_init__(self) -> None:
        _positive("kl_coef", self.kl_coef)
        _probability("discount_factor", self.discount_factor, include_zero=True)
        if self.importance_ratio_cap is not None:
            _positive("importance_ratio_cap", self.importance_ratio_cap)


@dataclass(init=False)
class OPDConfig(BaseTrainerConfig):
    """Compose OPD runtime, rollout, concurrency and objective modules.

    Parameters:
        model (`ModelConfig` or `None`): Trainable student model and LoRA rank.
        train_dataset (`DatasetConfig` or `None`): Prompt training source.
        valid_dataset (`DatasetConfig` or `None`): Optional distillation evaluation source.
        teacher (`TeacherConfig` or `None`): Fixed single-teacher identity and
            optional checkpoint. Multi-teacher callers continue to inject specs.
        training (`TrainingConfig`): Prompt batch size, step limit and seed.
        optimizer (`OptimizerConfig`): Student AdamW settings.
        pytrio (``PyTRIOConfig``): Per-resource display names and descriptions.
        checkpoint (`CheckpointConfig`): Periodic student checkpoint cadence.
        evaluation (`EvaluationConfig`): Distillation evaluation schedule.
        reporting (`ReportingConfig`): Metric backend and aggregation cadence.
        output (`OutputConfig`): Local run directory and lifecycle artifacts.
        data (`DatasetSourcesConfig`): Train, validation and test source declarations.
        rollout (`OPDRolloutConfig`): Student generation and token budgets.
        execution (`OPDExecutionConfig`): Sampling/scoring concurrency limits.
        objective (`OPDObjectiveConfig`): Reverse-KL and importance weighting.

    Generation distribution parameters are intentionally fixed by the OPD
    trainer so sampled behavior log-probabilities remain aligned with its
    surrogate objective.
    """

    data: DatasetSourcesConfig
    rollout: OPDRolloutConfig
    execution: OPDExecutionConfig
    objective: OPDObjectiveConfig
    teacher: TeacherConfig | None

    _OPD_ROUTES: ClassVar[dict[str, tuple[str, ...]]] = {
        **{item.name: ("rollout", item.name) for item in fields(OPDRolloutConfig)},
        **{item.name: ("execution", item.name) for item in fields(OPDExecutionConfig)},
        **{item.name: ("objective", item.name) for item in fields(OPDObjectiveConfig)},
        "chat_template_kwargs": ("data", "chat_template_kwargs"),
        "template_name": ("data", "template_name"),
    }

    def __init__(
        self, *, model=None, train_dataset=None, valid_dataset=None, teacher=None,
        data=None, rollout=None, execution=None, objective=None, training=None, optimizer=None,
        checkpoint=None, evaluation=None, reporting=None, output=None, pytrio=None, **legacy
    ):
        data, rollout = _normalize_template_inputs(data, legacy, rollout)
        data = _coerce_data_config(
            data,
            DatasetSourcesConfig,
            train_dataset=train_dataset,
            valid_dataset=valid_dataset,
        )
        configured_train = train_dataset or (data.train_dataset[0] if len(data.train_dataset) == 1 else None)
        configured_valid = valid_dataset or (data.valid_dataset[0] if len(data.valid_dataset) == 1 else None)
        self._init_common(
            training, optimizer, checkpoint, evaluation, reporting, output,
            pytrio=pytrio,
            model=model, train_dataset=configured_train, valid_dataset=configured_valid,
            batch_size=4, project="trio-cookbook-opd",
        )
        object.__setattr__(
            self,
            "teacher",
            None if teacher is None else _coerce_module(teacher, TeacherConfig),
        )
        object.__setattr__(self, "data", data)
        object.__setattr__(self, "rollout", _coerce_module(rollout, OPDRolloutConfig))
        self.rollout._bind_template_data(self.data)
        object.__setattr__(self, "execution", _coerce_module(execution, OPDExecutionConfig))
        object.__setattr__(self, "objective", _coerce_module(objective, OPDObjectiveConfig))
        self._apply_legacy(legacy)
        self.__post_init__()

    @classmethod
    def _flat_routes(cls):
        return {**cls._COMMON_ROUTES, **cls._OPD_ROUTES}

    def __post_init__(self) -> None:
        BaseTrainerConfig.__post_init__(self)
        if not isinstance(self.data, DatasetSourcesConfig):
            raise TypeError("data must be a DatasetSourcesConfig.")
        if not isinstance(self.rollout, OPDRolloutConfig):
            raise TypeError("rollout must be an OPDRolloutConfig.")
        if not isinstance(self.execution, OPDExecutionConfig):
            raise TypeError("execution must be an OPDExecutionConfig.")
        if not isinstance(self.objective, OPDObjectiveConfig):
            raise TypeError("objective must be an OPDObjectiveConfig.")
        if self.teacher is not None and not isinstance(self.teacher, TeacherConfig):
            raise TypeError("teacher must be a TeacherConfig or None.")
        self.data.__post_init__()
        self.rollout.__post_init__()
        self.execution.__post_init__()
        self.objective.__post_init__()
        if self.teacher is not None:
            self.teacher.__post_init__()

    @classmethod
    def from_modules(cls, settings: Mapping[str, Any], **overrides: Any):
        """Build OPD modules from YAML sections and legacy ``opd`` keys."""

        modules = _common_modules(settings)
        legacy = settings.get("opd")
        if isinstance(legacy, Mapping):
            overrides = {**legacy, **overrides}
        modules["data"] = _module_values(DatasetSourcesConfig, settings.get("data"))
        modules["rollout"] = _module_values(OPDRolloutConfig, settings.get("rollout"))
        modules["execution"] = _module_values(
            OPDExecutionConfig, settings.get("execution")
        )
        modules["objective"] = _module_values(
            OPDObjectiveConfig, settings.get("objective")
        )
        modules["teacher"] = settings.get("teacher")
        modules.update(overrides)
        return cls(**modules)


# ---------------------------------------------------------------------------
# OPSD CLI configuration
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class OPSDRolloutConfig(OPDRolloutConfig):
    """Configure OPSD student sampling, including its distribution controls."""

    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1

    def __post_init__(self, chat_template_kwargs=None) -> None:
        OPDRolloutConfig.__post_init__(self, chat_template_kwargs)
        if not isinstance(self.temperature, (int, float)) or self.temperature <= 0:
            raise ValueError("rollout.temperature must be positive.")
        if not isinstance(self.top_p, (int, float)) or not 0 < self.top_p <= 1:
            raise ValueError("rollout.top_p must be in (0, 1].")
        if isinstance(self.top_k, bool) or not isinstance(self.top_k, int) or self.top_k < -1:
            raise ValueError("rollout.top_k must be an integer >= -1.")


@dataclass(slots=True)
class OPSDTeacherConfig(TeacherConfig):
    """Describe the fixed step-zero teacher used by OPSD.

    ``base_model`` reuses the student's base model. A checkpoint can be
    selected explicitly, while dynamic and EMA teachers remain opt-in and
    mutually exclusive with the fixed strategy.
    """

    weight_source: Literal["base_model", "checkpoint"] = "base_model"
    fixed: bool = True
    dynamic: bool = False
    ema_decay: float | None = None

    def __post_init__(self) -> None:
        TeacherConfig.__post_init__(self)
        if self.weight_source not in {"base_model", "checkpoint"}:
            raise ValueError("teacher.weight_source must be base_model or checkpoint.")
        if not isinstance(self.fixed, bool) or not isinstance(self.dynamic, bool):
            raise ValueError("teacher.fixed and teacher.dynamic must be boolean.")
        if self.fixed and self.dynamic:
            raise ValueError("A fixed OPSD teacher cannot be dynamic.")
        if self.ema_decay is not None:
            _probability("teacher.ema_decay", self.ema_decay)
            if self.fixed or not self.dynamic:
                raise ValueError("EMA teacher requires fixed=false and dynamic=true.")
        if self.weight_source == "checkpoint" and not self.model_path:
            raise ValueError("teacher.model_path is required for checkpoint weights.")
        if self.weight_source == "base_model" and self.name is not None:
            raise ValueError("teacher.name is unsupported when weight_source is base_model.")


@dataclass(slots=True)
class OPSDObjectiveConfig(OPDObjectiveConfig):
    """Configure the sampled-token OPSD policy objective."""

    loss_type: Literal["importance_sampling", "cispo"] = "importance_sampling"
    token_stabilization: float | None = None

    def __post_init__(self) -> None:
        OPDObjectiveConfig.__post_init__(self)
        if self.loss_type not in {"importance_sampling", "cispo"}:
            raise ValueError("objective.loss_type must be importance_sampling or cispo.")
        if self.token_stabilization is not None:
            _nonnegative("objective.token_stabilization", self.token_stabilization)


@dataclass(slots=True)
class OPSDConfig(OPDConfig):
    """Configure the sampled-token OPSD CLI training contract.

    OPSD shares prompt rollout and execution settings with OPD, but its
    teacher is the frozen step-zero copy of the student base model. The
    teacher prompt and thinking settings are kept explicit so CLI/YAML values
    are preserved for the trainer without creating an external teacher
    topology.
    """

    problem_key: str = "problem"
    solution_key: str = "solution"
    student_prompt_template: str = "{problem}"
    teacher_prompt_template: str = "{problem}\n{solution}"
    student_enable_thinking: bool = False
    teacher_enable_thinking: bool = False

    _OPSD_ROUTES: ClassVar[dict[str, tuple[str, ...]]] = {
        **OPDConfig._OPD_ROUTES,
        "problem_key": ("problem_key",),
        "solution_key": ("solution_key",),
        "student_prompt_template": ("student_prompt_template",),
        "teacher_prompt_template": ("teacher_prompt_template",),
        "student_enable_thinking": ("student_enable_thinking",),
        "teacher_enable_thinking": ("teacher_enable_thinking",),
        "loss_type": ("objective", "loss_type"),
        "temperature": ("rollout", "temperature"),
        "top_p": ("rollout", "top_p"),
        "top_k": ("rollout", "top_k"),
    }

    def __init__(self, *, problem_key="problem", solution_key="solution",
                 student_prompt_template="{problem}",
                 teacher_prompt_template="{problem}\n{solution}",
                 student_enable_thinking=False, teacher_enable_thinking=False,
                 teacher=None, **kwargs):
        # OPSD defaults to the same base model at step zero and does not
        # construct OPD's external teacher topology.
        reporting = kwargs.get("reporting")
        if reporting is None:
            kwargs["reporting"] = {"project": "trio-cookbook-opsd"}
        elif isinstance(reporting, Mapping) and "project" not in reporting:
            kwargs["reporting"] = {**reporting, "project": "trio-cookbook-opsd"}
        teacher = _coerce_module(teacher, OPSDTeacherConfig)
        rollout = kwargs.pop("rollout", None)
        objective = kwargs.pop("objective", None)
        OPDConfig.__init__(
            self,
            teacher=teacher,
            rollout=_coerce_module(rollout, OPSDRolloutConfig),
            objective=_coerce_module(objective, OPSDObjectiveConfig),
            **kwargs,
        )
        object.__setattr__(self, "problem_key", problem_key)
        object.__setattr__(self, "solution_key", solution_key)
        object.__setattr__(self, "student_prompt_template", student_prompt_template)
        object.__setattr__(self, "teacher_prompt_template", teacher_prompt_template)
        object.__setattr__(self, "student_enable_thinking", student_enable_thinking)
        object.__setattr__(self, "teacher_enable_thinking", teacher_enable_thinking)
        self.__post_init__()

    @classmethod
    def _flat_routes(cls):
        return {**cls._COMMON_ROUTES, **cls._OPSD_ROUTES}

    def __post_init__(self) -> None:
        OPDConfig.__post_init__(self)
        # OPDConfig validates itself during its constructor before the OPSD
        # fields are assigned by this subclass constructor.
        try:
            object.__getattribute__(self, "problem_key")
        except AttributeError:
            return
        for name in ("problem_key", "solution_key", "student_prompt_template", "teacher_prompt_template"):
            _non_empty_string(name, getattr(self, name))
        if not isinstance(self.student_enable_thinking, bool) or not isinstance(
            self.teacher_enable_thinking, bool
        ):
            raise ValueError("OPSD thinking options must be boolean.")
        if not isinstance(self.rollout, OPSDRolloutConfig):
            raise TypeError("rollout must be an OPSDRolloutConfig.")
        if not isinstance(self.objective, OPSDObjectiveConfig):
            raise TypeError("objective must be an OPSDObjectiveConfig.")
        if not isinstance(self.teacher, OPSDTeacherConfig):
            raise TypeError("teacher must be an OPSDTeacherConfig.")

    @classmethod
    def from_modules(cls, settings: Mapping[str, Any], **overrides: Any):
        """Build OPSD modules from YAML sections and legacy ``opsd`` keys."""

        modules = _common_modules(settings)
        legacy = settings.get("opsd")
        if isinstance(legacy, Mapping):
            overrides = {**legacy, **overrides}
        modules["data"] = _module_values(DatasetSourcesConfig, settings.get("data"))
        modules["rollout"] = _module_values(OPSDRolloutConfig, settings.get("rollout"))
        modules["execution"] = _module_values(OPDExecutionConfig, settings.get("execution"))
        modules["objective"] = _module_values(OPSDObjectiveConfig, settings.get("objective"))
        modules["teacher"] = settings.get("teacher")
        modules.update({key: settings[key] for key in cls._OPSD_ROUTES if key in settings})
        modules.update(overrides)
        return cls(**modules)


__all__ = [
    "BaseTrainerConfig",
    "CheckpointConfig",
    "PyTRIOConfig",
    "ResourceMetadata",
    "DPOConfig",
    "DPODataConfig",
    "DPOObjectiveConfig",
    "DatasetConfig",
    "DatasetSourcesConfig",
    "EvaluationConfig",
    "ModelConfig",
    "MediaConfig",
    "NormConfig",
    "OPDConfig",
    "OPSDConfig",
    "OPDExecutionConfig",
    "OPDObjectiveConfig",
    "OPDRolloutConfig",
    "OPSDObjectiveConfig",
    "OPSDRolloutConfig",
    "OPSDTeacherConfig",
    "OptimizerConfig",
    "OutputConfig",
    "PPOActorConfig",
    "PPOConfig",
    "PPOCriticConfig",
    "PPORolloutConfig",
    "ReferenceConfig",
    "ReportingConfig",
    "SFTConfig",
    "SFTDataConfig",
    "SFTExecutionConfig",
    "SchedulerConfig",
    "TeacherConfig",
    "TrainingConfig",
]
