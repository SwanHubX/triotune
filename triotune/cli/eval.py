"""Score standalone text completions and Agent episodes."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field

import yaml

from ..api.cli_args import _non_empty_string
from ..utils.cli.policy_config import (
    PolicyConfig,
    add_common_arguments,
    effective_config,
    load_policy_settings,
    resolve_policy_fields,
)
from ..utils.cli.evaluators import build_evaluator
from .rl import factory_spec

_OPTIONS = {
    "benchmark": (str, ("benchmark",), "gsm8k (text) or webshop (Agent workflow)"),
    "evaluator": (str, ("evaluation", "evaluator"), "exact_match or module:callable (text only)"),
    "reference_key": (str, ("evaluation", "reference_key"), "Dataset answer field for text evaluation"),
    "evaluator_config": (yaml.safe_load, ("evaluation", "settings"), "Evaluator options as a YAML mapping"),
}


@dataclass
class EvaluationSettings:
    """Select the evaluator, reference key and optional extension settings."""

    evaluator: str = "exact_match"
    reference_key: str | None = None
    settings: dict = field(default_factory=dict)

    def __post_init__(self):
        _non_empty_string("evaluation.evaluator", self.evaluator)
        if self.reference_key is not None:
            _non_empty_string("evaluation.reference_key", self.reference_key)
        if not isinstance(self.settings, dict) or any(not isinstance(key, str) for key in self.settings):
            raise TypeError("evaluation.settings must be a mapping with string keys.")
        if self.evaluator not in {"exact_match", "gsm8k"}:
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


def add_parser(subparsers):
    """Register the scoring command and its evaluator options."""
    parser = subparsers.add_parser(
        "eval", help="Score dataset predictions or Agent episodes.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  triotune eval --base-model MODEL --benchmark gsm8k\n"
            "  triotune eval --base-model MODEL --task-type agent --benchmark webshop "
            "--workflow module:callable --dataset webshop.jsonl --dataset-split eval\n"
            "  triotune eval --base-model MODEL --dataset eval.jsonl "
            "--dataset-split test --reference-key answer"
        ),
    )
    add_common_arguments(parser)
    for name, (kind, _, help_text) in _OPTIONS.items():
        parser.add_argument("--" + name.replace("_", "-"), type=kind,
                            choices=("gsm8k", "webshop") if name == "benchmark" else None,
                            default=argparse.SUPPRESS, help=help_text)
    parser.set_defaults(command_handler=run)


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
    return values | {"source": "hf::gsm8k", "hub": "huggingface",
                     "subset": "main", "split": "test", "format": "response"}


def run(namespace):
    """Run a scoring command or print its effective configuration."""
    settings = load_policy_settings(namespace, options=_OPTIONS)
    if set(settings) & {"prompt", "output"}:
        raise ValueError("Use a dataset and --output-dir for eval.")
    benchmark = settings.get("benchmark")
    agent = settings.get("task_type", "text") == "agent"
    if benchmark == "gsm8k":
        if agent:
            raise ValueError("gsm8k is a text benchmark.")
        if "evaluation" in settings:
            raise ValueError("gsm8k fixes the evaluator and reference extraction.")
        settings["dataset"] = _gsm8k_dataset(settings.get("dataset"))
        settings["evaluation"] = {
            "evaluator": "gsm8k",
            "reference_key": "response",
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
    elif benchmark is not None:
        raise ValueError(f"Unsupported benchmark {benchmark!r}.")
    if agent and "evaluation" in settings:
        raise ValueError("Agent scoring comes from the workflow.")
    if not agent:
        settings["evaluation"] = EvaluationSettings(**settings.get("evaluation", {}))
    config = EvalConfig(**resolve_policy_fields(settings, require_split=True))
    rendered = effective_config(config)
    if namespace.print_config:
        print(rendered)
        return 0
    from ..utils.cli.policy_run import run_policy_command

    evaluator_settings = config.evaluation
    evaluator_factory = None
    if evaluator_settings is not None:
        def evaluator_factory(rows, _output):
            return build_evaluator(
                evaluator_settings.evaluator,
                rows,
                settings={
                    **evaluator_settings.settings,
                    **(
                        {"reference_key": evaluator_settings.reference_key}
                        if evaluator_settings.reference_key is not None
                        else {}
                    ),
                },
            )
    return run_policy_command(
        config,
        rendered,
        evaluate=True,
        evaluator_factory=None if agent else evaluator_factory,
    )
