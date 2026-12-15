"""Score standalone text completions and Agent episodes."""

from __future__ import annotations

import argparse

import yaml

from .config import _boolean
from ..utils.cli.eval_benchmarks import BENCHMARK_NAMES
from ..utils.cli.eval_config import EvalConfig as EvalConfig, EvaluationSettings as EvaluationSettings
from ..utils.cli.eval_config import render_evaluation, resolve_evaluation
from ..utils.cli.policy_config import add_common_arguments, load_policy_settings

_OPTIONS = {
    "benchmark": (str, ("benchmark",), "Text benchmarks or the standalone Agent benchmark webshop"),
    "benchmark_args": (yaml.safe_load, ("benchmark_args",), "Per-benchmark settings as a YAML mapping"),
    "continue_on_error": (_boolean, ("continue_on_error",), "Continue after a benchmark data or scoring error (true/false)"),
    "evaluator": (str, ("evaluation", "evaluator"), "exact_match or module:callable (text only)"),
    "reference_key": (str, ("evaluation", "reference_key"), "Dataset answer field for text evaluation"),
    "evaluator_config": (yaml.safe_load, ("evaluation", "settings"), "Evaluator options as a YAML mapping"),
}

def add_parser(subparsers):
    """Register the scoring command and its evaluator options."""
    parser = subparsers.add_parser(
        "eval", help="Score dataset predictions or Agent episodes.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  triotune eval --base-model MODEL --benchmark gsm8k mmlu\n"
            "  triotune eval --base-model MODEL --task-type agent --benchmark webshop "
            "--workflow module:callable --dataset webshop.jsonl --dataset-split eval\n"
            "  triotune eval --base-model MODEL --dataset eval.jsonl "
            "--dataset-split test --reference-key answer"
        ),
    )
    add_common_arguments(parser)
    for name, (kind, _, help_text) in _OPTIONS.items():
        options = {}
        if name == "benchmark":
            options.update(nargs="+", action="extend", choices=BENCHMARK_NAMES)
        parser.add_argument("--" + name.replace("_", "-"), type=kind,
                            default=argparse.SUPPRESS, help=help_text, **options)
    parser.set_defaults(command_handler=run)


def run(namespace):
    """Print a resolved plan or execute it using the public evaluation runtime."""
    settings = load_policy_settings(namespace, options=_OPTIONS, file_mapping_routes=(
        ("benchmark_args", "loader_options", "cache_dir"),
    ))
    items = resolve_evaluation(settings)
    if namespace.print_config:
        print(render_evaluation(items))
        return 0
    from ..utils.evaluation import _evaluate

    return int(_evaluate(items).status != "completed")
