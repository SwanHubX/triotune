"""Resolve standalone evaluation requests into validated policy runs."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from ...api.cli_args import _non_empty_string
from ...cli.rl import factory_spec
from ...dataset.registry import DatasetRegistry, load_dataset_registry
from .eval_benchmarks import BENCHMARK_NAMES, TEXT_BENCHMARKS
from .policy_config import PolicyConfig, effective_config, resolve_policy_fields


@dataclass
class EvaluationSettings:
    """Select the evaluator, reference key and optional extension settings."""

    _builtins = {"exact_match", "gsm8k"}

    evaluator: str = "exact_match"
    reference_key: str | None = None
    settings: dict = field(default_factory=dict)

    def __post_init__(self):
        _non_empty_string("evaluation.evaluator", self.evaluator)
        if self.reference_key is not None:
            _non_empty_string("evaluation.reference_key", self.reference_key)
        if not isinstance(self.settings, dict) or any(not isinstance(key, str) for key in self.settings):
            raise TypeError("evaluation.settings must be a mapping with string keys.")
        if self.evaluator not in self._builtins:
            factory_spec({"factory": self.evaluator, "settings": self.settings}, "evaluator")


@dataclass
class EvalConfig(PolicyConfig):
    """Evaluation configuration with one dataset and an optional text evaluator."""

    benchmark: str | None = None
    evaluation: EvaluationSettings | None = None
    output_dir: str = "output/eval"

    def __post_init__(self):
        super().__post_init__()
        if self.dataset is None:
            raise ValueError("Set dataset.source or --dataset for evaluation.")
        _non_empty_string("output_dir", self.output_dir)


class _ChoiceEvaluationSettings(EvaluationSettings):
    """Allow the built-in scorer for registered multiple-choice datasets."""

    _builtins = EvaluationSettings._builtins | {"multiple_choice"}


@dataclass(frozen=True)
class EvaluationItem:
    """One runnable evaluation and its effective configuration."""

    config: EvalConfig
    rendered: str
    registry: DatasetRegistry

    @property
    def name(self):
        return self.config.benchmark or "custom"


def render_evaluation(items):
    if len(items) == 1:
        return items[0].rendered
    return yaml.safe_dump(
        {"benchmark": [item.name for item in items],
         "output_dir": str(Path(items[0].config.output_dir).parent),
         "evaluations": {item.name: yaml.safe_load(item.rendered) for item in items}},
        sort_keys=False, allow_unicode=True,
    ).rstrip()


def _gsm8k_dataset(dataset):
    values = dict(dataset or {})
    allowed = {
        "source": ("gsm8k", "openai/gsm8k", "hf::gsm8k", "hf::openai/gsm8k"),
        "hub": ("huggingface",),
        "subset": ("main",),
        "split": ("test",),
        "format": ("auto", "response"),
    }
    if any(key in values and values[key] not in choices for key, choices in allowed.items()):
        raise ValueError("gsm8k requires Hugging Face openai/gsm8k, main subset and test split.")
    if values.get("columns"):
        raise ValueError("gsm8k provides its own column mapping.")
    return values | TEXT_BENCHMARKS["gsm8k"].dataset


def _resolve_item(settings, registry):
    if set(settings) & {"prompt", "output"}:
        raise ValueError("Use a dataset and --output-dir for eval.")
    benchmark = settings.get("benchmark")
    agent = settings.get("task_type", "text") == "agent"
    if benchmark in TEXT_BENCHMARKS:
        if agent:
            raise ValueError(f"{benchmark} is a text benchmark.")
        if "evaluation" in settings:
            raise ValueError(f"{benchmark} fixes the evaluator and reference extraction.")
        spec = TEXT_BENCHMARKS[benchmark]
        if benchmark == "gsm8k":
            settings["dataset"] = _gsm8k_dataset(settings.get("dataset"))
        else:
            dataset = settings.get("dataset", {})
            if not isinstance(dataset, dict) or set(dataset) - {"sample", "max_examples", "hub", "revision"}:
                raise ValueError("mmlu fixes the data source, subset, split, format and columns.")
            if dataset.get("hub", "huggingface") != "huggingface":
                raise ValueError("mmlu requires the Hugging Face data source.")
            settings["dataset"] = dataset | spec.dataset
        settings["evaluation"] = {
            "evaluator": spec.evaluator,
            "reference_key": spec.reference_key,
        }
    elif benchmark == "webshop":
        if not agent:
            raise ValueError("webshop requires --task-type agent.")
        dataset = settings.get("dataset")
        if not isinstance(dataset, dict) or dataset.get("split") != "eval":
            raise ValueError(
                "webshop requires task rows from the prepared official eval split."
            )
        if "evaluation" in settings:
            raise ValueError("webshop scores come from the workflow verifier.")
        if not settings.get("workflow"):
            raise ValueError("webshop requires a workflow with the pinned environment and verifier.")
    if agent and "evaluation" in settings:
        raise ValueError("Agent scoring comes from the workflow.")
    if not agent:
        evaluation_type = _ChoiceEvaluationSettings if benchmark == "mmlu" else EvaluationSettings
        settings["evaluation"] = evaluation_type(**settings.get("evaluation", {}))
    config = EvalConfig(**resolve_policy_fields(settings, require_split=True))
    spec = TEXT_BENCHMARKS.get(benchmark)
    metadata = (
        {"prompt_version": spec.prompt_version, "few_shot": 0}
        if spec is not None and spec.prompt_version is not None else {}
    )
    return EvaluationItem(config, effective_config(config, registry=registry, **metadata), registry)


def resolve_evaluation(settings):
    """Validate the entire request without loading data or opening a sampler."""
    requested = settings.get("benchmark")
    names = [requested] if isinstance(requested, str) or requested is None else requested
    if not isinstance(names, list) or not names or (
        requested is not None and any(not isinstance(name, str) or name not in BENCHMARK_NAMES for name in names)
    ):
        raise ValueError(f"benchmark must select from {', '.join(BENCHMARK_NAMES)}.")
    names = list(dict.fromkeys(names))
    if len(names) > 1:
        if "webshop" in names or settings.get("task_type", "text") != "text":
            raise ValueError("Multiple benchmarks require text tasks.")
        dataset = settings.get("dataset", {})
        if not isinstance(dataset, dict) or set(dataset) - {"sample", "max_examples", "hub"}:
            raise ValueError("Multiple benchmarks only accept dataset.sample and a common dataset.hub.")
    paths = settings.get("dataset_info", [])
    if not isinstance(paths, list) or any(not isinstance(path, str) or not path.strip() for path in paths):
        raise TypeError("dataset_info must be a list of non-empty strings.")
    registry = load_dataset_registry(paths, include_eval_only="mmlu" in names)
    if len(names) == 1:
        return (_resolve_item(deepcopy(settings) | {"benchmark": names[0]}, registry),)
    output_dir = settings.get("output_dir", EvalConfig.output_dir)
    _non_empty_string("output_dir", output_dir)
    root = Path(output_dir).expanduser()
    return tuple(
        _resolve_item(
            deepcopy(settings) | {"benchmark": name, "output_dir": str(root / name)},
            registry,
        )
        for name in names
    )
