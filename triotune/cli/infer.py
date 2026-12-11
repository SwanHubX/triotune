"""Generate standalone text completions and unscored Agent episodes."""

from __future__ import annotations

import argparse
from dataclasses import dataclass

from ..api.cli_args import _non_empty_string
from ..utils.cli.policy_config import (
    PolicyConfig,
    add_common_arguments,
    effective_config,
    load_policy_settings,
    resolve_policy_fields,
)

_OPTIONS = {
    "prompt": (str, ("prompt",), "Single text prompt; mutually exclusive with --dataset"),
    "output": (str, ("output",), "Predictions JSONL file or '-' for stdout (default)"),
}


@dataclass
class InferConfig(PolicyConfig):
    """Input and output choices specific to an unscored generation run."""

    prompt: str | None = None
    output: str | None = None

    def __post_init__(self):
        super().__post_init__()
        if self.output is not None:
            _non_empty_string("output", self.output)
        if self.output is not None and self.output_dir is not None:
            raise ValueError("--output and --output-dir are mutually exclusive.")
        if self.output is None and self.output_dir is None:
            self.output = "-"
        if self.prompt is not None:
            _non_empty_string("prompt", self.prompt)
            if self.task_type == "agent":
                raise ValueError("Agent inference takes tasks from a dataset.")
        if (self.prompt is None) == (self.dataset is None):
            raise ValueError("Specify exactly one input via --dataset or --prompt.")


def add_parser(subparsers):
    """Register the inference command and its mutually exclusive inputs."""
    parser = subparsers.add_parser(
        "infer", help="Generate text or run unscored Agent episodes.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  triotune infer --base-model MODEL --prompt 'Hello'\n"
            "  triotune infer --base-model MODEL --dataset prompts.jsonl "
            "--dataset-split test --output-dir output/run"
        ),
    )
    inputs = parser.add_mutually_exclusive_group()
    outputs = parser.add_mutually_exclusive_group()
    add_common_arguments(parser, dataset_options=inputs, output_options=outputs)
    for name, owner in (("prompt", inputs), ("output", outputs)):
        owner.add_argument(f"--{name}", default=argparse.SUPPRESS, help=_OPTIONS[name][2])
    parser.set_defaults(command_handler=run)


def run(namespace):
    """Run inference or print the effective inference configuration."""
    settings = load_policy_settings(namespace, options=_OPTIONS, file_routes=(("output",),))
    if set(settings) & {"benchmark", "evaluation"}:
        raise ValueError("Scoring options are only supported by eval.")
    config = InferConfig(**resolve_policy_fields(settings))
    rendered = effective_config(config)
    if namespace.print_config:
        print(rendered)
        return 0
    from ..utils.cli.policy_run import run_policy_command

    return run_policy_command(config, rendered, prompt=config.prompt, output=config.output)
