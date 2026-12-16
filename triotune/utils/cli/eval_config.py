"""Resolve standalone evaluation requests into validated policy runs."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field, replace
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


class _BenchmarkEvaluationSettings(EvaluationSettings):
    """Allow additional scorers for registered text benchmarks."""

    _builtins = EvaluationSettings._builtins | {spec.evaluator for spec in TEXT_BENCHMARKS.values()}


@dataclass(frozen=True)
class EvaluationItem:
    """One runnable evaluation and its effective configuration."""

    config: EvalConfig
    rendered: str
    registry: DatasetRegistry
    continue_on_error: bool = False
    subsets: tuple[str, ...] = ()
    few_shot: int = 0

    @property
    def name(self):
        return self.config.benchmark or "custom"


def render_evaluation(items):
    if len(items) == 1:
        return items[0].rendered
    return yaml.safe_dump(
        {"benchmark": [item.name for item in items],
         "output_dir": str(Path(items[0].config.output_dir).expanduser().resolve().parent),
         **({"continue_on_error": True} if items[0].continue_on_error else {}),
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


def _resolve_item(settings, registry, args, continue_on_error):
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
        dataset = settings.get("dataset", {})
        if not isinstance(dataset, dict):
            raise TypeError("dataset must be a mapping.")
        dataset = dict(dataset)
        if "max_examples" in args:
            dataset.pop("max_examples", None)
            dataset["sample"] = args["max_examples"]
        for key in ("hub", "revision", "loader_options"):
            if key in args:
                dataset[key] = args[key]
        if benchmark == "gsm8k":
            settings["dataset"] = _gsm8k_dataset(dataset)
        else:
            allowed = {"sample", "max_examples", "hub", "revision"} | (args.keys() & {"loader_options"})
            if set(dataset) - allowed:
                raise ValueError(f"{benchmark} fixes the data source, subset, split, format and columns.")
            hub = spec.dataset["hub"]
            if dataset.get("hub", hub) != hub:
                raise ValueError(f"{benchmark} requires the {hub} data source.")
            if hub == "local" and "revision" in dataset:
                raise ValueError(f"{benchmark} uses a fixed asset revision.")
            settings["dataset"] = spec.dataset | dataset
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
        evaluation_type = _BenchmarkEvaluationSettings if benchmark in TEXT_BENCHMARKS else EvaluationSettings
        settings["evaluation"] = evaluation_type(**settings.get("evaluation", {}))
    config = EvalConfig(**resolve_policy_fields(settings, require_split=True))
    spec = TEXT_BENCHMARKS.get(benchmark)
    subsets = () if spec is None else tuple(args.get("subsets", spec.default_subsets))
    shots = args.get("few_shot", 0)
    if subsets:
        config = replace(config, dataset=replace(config.dataset, subset=subsets[0]))
    metadata = (
        {"prompt_version": (f"{benchmark}_few_shot_v1" if shots else spec.prompt_version), "few_shot": shots}
        if spec is not None and spec.prompt_version is not None else {}
    )
    if subsets:
        metadata["subsets"] = list(subsets)
    if benchmark == "tabmwp":
        from ...cli.config import render_config
        from .eval_assets import TABMWP_ASSET

        rendered = render_config(config, asset=TABMWP_ASSET, **metadata)
    else:
        rendered = effective_config(config, registry=registry, **metadata)
    return EvaluationItem(config, rendered, registry, continue_on_error, subsets, shots)


def resolve_evaluation(settings):
    """Validate the entire request without loading data or opening a sampler."""
    requested = settings.get("benchmark")
    names = [requested] if isinstance(requested, str) or requested is None else requested
    if not isinstance(names, list) or not names or (
        requested is not None and any(not isinstance(name, str) or name not in BENCHMARK_NAMES for name in names)
    ):
        raise ValueError(f"benchmark must select from {', '.join(BENCHMARK_NAMES)}.")
    names = list(dict.fromkeys(names))
    settings = dict(settings)
    continue_on_error = settings.pop("continue_on_error", False)
    if type(continue_on_error) is not bool:
        raise TypeError("continue_on_error must be true or false.")
    if continue_on_error and len(names) == 1:
        raise ValueError("continue_on_error requires multiple benchmarks.")
    arguments = settings.pop("benchmark_args", {})
    if not isinstance(arguments, Mapping):
        raise TypeError("benchmark_args must be a mapping.")
    for name, args in arguments.items():
        path = f"benchmark_args.{name}"
        if name not in names or name not in TEXT_BENCHMARKS:
            raise ValueError(f"{path} must name a selected text benchmark.")
        if not isinstance(args, Mapping):
            raise TypeError(f"{path} must be a mapping.")
        unknown = args.keys() - {"max_examples", "hub", "revision", "few_shot", "subsets", "loader_options"}
        if unknown:
            raise ValueError(f"{path} does not support {', '.join(sorted(map(str, unknown)))}.")
        if "max_examples" in args and (type(args["max_examples"]) is not int or args["max_examples"] < 1):
            raise ValueError(f"{path}.max_examples must be a positive integer.")
        spec = TEXT_BENCHMARKS[name]
        shots = args.get("few_shot", 0)
        if type(shots) is not int or shots < 0 or (shots and not spec.example_split):
            raise ValueError(f"{path}.few_shot must be 0 or a supported positive example count.")
        if "subsets" in args:
            subsets = args["subsets"]
            if (not isinstance(subsets, list) or not subsets
                    or any(not isinstance(subset, str) or subset not in spec.subsets for subset in subsets)
                    or len(set(subsets)) != len(subsets) or ("all" in subsets and len(subsets) > 1)):
                raise ValueError(f"{path}.subsets must select distinct supported subsets.")
        if "loader_options" in args:
            options = args["loader_options"]
            if (not isinstance(options, dict) or options.keys() - {"cache_dir"}
                    or ("cache_dir" in options and (not isinstance(options["cache_dir"], str)
                                                     or not options["cache_dir"].strip()))):
                raise ValueError(f"{path}.loader_options only accepts a non-empty cache_dir.")
        for key in ("hub", "revision"):
            if key in args:
                _non_empty_string(f"{path}.{key}", args[key])
    if len(names) > 1:
        if "webshop" in names or settings.get("task_type", "text") != "text":
            raise ValueError("Multiple benchmarks require text tasks.")
        dataset = settings.get("dataset", {})
        if not isinstance(dataset, dict) or set(dataset) - {"sample", "max_examples", "hub"}:
            raise ValueError("Multiple benchmarks only accept dataset.sample and a common dataset.hub.")
    paths = settings.get("dataset_info", [])
    if not isinstance(paths, list) or any(not isinstance(path, str) or not path.strip() for path in paths):
        raise TypeError("dataset_info must be a list of non-empty strings.")
    include_eval_sources = any(name in TEXT_BENCHMARKS and name != "gsm8k" for name in names)
    registry = load_dataset_registry(paths, include_eval_only=include_eval_sources)
    if len(names) == 1:
        name = names[0]
        return (_resolve_item(deepcopy(settings) | {"benchmark": name}, registry, arguments.get(name, {}), False),)
    output_dir = settings.get("output_dir", EvalConfig.output_dir)
    _non_empty_string("output_dir", output_dir)
    root = Path(output_dir).expanduser()
    return tuple(
        _resolve_item(
            deepcopy(settings) | {"benchmark": name, "output_dir": str(root / name)},
            registry, arguments.get(name, {}), continue_on_error,
        )
        for name in names
    )
