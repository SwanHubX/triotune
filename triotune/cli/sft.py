"""Command-line orchestration for PyTRIO-backed SFT.

This module translates user-facing options into ``SFTConfig``, materializes
replayable datasets, and invokes ``SFTTrainer``. It does not submit PyTRIO
requests, manage future objects, or implement checkpoint ordering.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from ..dataset.sources import load_dataset_bundle, load_dataset_source
from ..trainer import SFTTrainer
from ..trainer.sft.state import SFTState
from .config import (
    PYTRIO_OPTION_ROUTES, _boolean, build_sft_config, pytrio_option_help, render_config,
    report_training_paths,
)
from .config import _positive_int

# ---------------------------------------------------------------------------
# Parser construction
# ---------------------------------------------------------------------------


def _report_target(value: str) -> str | None:
    """Parse one explicit reporting backend or the disabled CLI spelling."""

    normalized = value.strip().lower()
    if normalized == "none":
        return None
    if normalized in {"swanlab", "tensorboard", "wandb"}:
        return normalized
    raise argparse.ArgumentTypeError(
        "report target must be 'swanlab', 'tensorboard', 'wandb', or 'none'"
    )


def _json_mapping(value: str) -> dict[str, str]:
    """Parse a CLI JSON object used for global dataset column mappings."""

    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as error:
        raise argparse.ArgumentTypeError("dataset columns must be valid JSON") from error
    if not isinstance(parsed, dict) or any(
        not isinstance(key, str) or not isinstance(item, str)
        for key, item in parsed.items()
    ):
        raise argparse.ArgumentTypeError("dataset columns must map strings to strings")
    return parsed


def add_sft_parser(subparsers: Any) -> argparse.ArgumentParser:
    """Register the SFT subcommand and its intentionally explicit options."""

    parser = subparsers.add_parser(
        "sft",
        help="Run supervised fine-tuning.",
        description="Run supervised fine-tuning with SFTTrainer.",
    )
    parser.add_argument("--config", type=Path, default=argparse.SUPPRESS)
    parser.add_argument("--base-model", default=argparse.SUPPRESS)
    parser.add_argument("--lora-rank", type=int, default=argparse.SUPPRESS)
    parser.add_argument(
        "--trust-remote-code", type=_boolean, metavar="{true,false}",
        default=argparse.SUPPRESS,
        help="Allow or reject execution of custom tokenizer code (default: SDK behavior).",
    )
    parser.add_argument(
        "--train-dataset",
        action="append",
        default=argparse.SUPPRESS,
        help="Training source; repeat for local, Hugging Face or ms:: ModelScope datasets.",
    )
    parser.add_argument(
        "--dataset",
        default=argparse.SUPPRESS,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--dataset-split", default=argparse.SUPPRESS, help=argparse.SUPPRESS
    )
    parser.add_argument(
        "--dataset-max-examples",
        type=int,
        default=argparse.SUPPRESS,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--dataset-shuffle",
        type=_boolean,
        metavar="{true,false}",
        default=argparse.SUPPRESS,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--eval-dataset", default=argparse.SUPPRESS, help=argparse.SUPPRESS
    )
    parser.add_argument("--valid-dataset", action="append", default=argparse.SUPPRESS)
    parser.add_argument("--test-dataset", action="append", default=argparse.SUPPRESS)
    parser.add_argument(
        "--train-dataset-split",
        default=argparse.SUPPRESS,
        help="Logical Hub split for all CLI training sources; does not create validation data.",
    )
    parser.add_argument(
        "--valid-dataset-split",
        default=argparse.SUPPRESS,
        help="Logical Hub split for all CLI validation sources.",
    )
    parser.add_argument(
        "--train-shuffle",
        dest="train_dataset_shuffle",
        type=_boolean,
        metavar="{true,false}",
        default=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--valid-shuffle",
        dest="valid_dataset_shuffle",
        type=_boolean,
        metavar="{true,false}",
        default=argparse.SUPPRESS,
    )
    parser.add_argument("--dataset-info", action="append", default=argparse.SUPPRESS)
    parser.add_argument("--dataset-plugin", action="append", default=argparse.SUPPRESS)
    parser.add_argument(
        "--default-hub",
        choices=("huggingface", "modelscope"),
        default=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--split-dataset-ratio",
        type=float,
        default=argparse.SUPPRESS,
        help="Fraction split from training data when no valid dataset is supplied.",
    )
    parser.add_argument("--dataset-seed", type=int, default=argparse.SUPPRESS)
    parser.add_argument(
        "--dataset-strict",
        type=_boolean,
        metavar="{true,false}",
        default=argparse.SUPPRESS,
    )
    parser.add_argument("--dataset-columns", type=_json_mapping, default=argparse.SUPPRESS)
    parser.add_argument(
        "--eval-dataset-split",
        default=argparse.SUPPRESS,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--eval-max-examples",
        type=int,
        default=argparse.SUPPRESS,
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--batch-size", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--max-steps", type=int, default=argparse.SUPPRESS)
    parser.add_argument(
        "--epochs",
        type=_positive_int,
        default=argparse.SUPPRESS,
        help="Complete training data passes. Takes precedence over --max-steps.",
    )
    parser.add_argument("--seed", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--learning-rate", type=float, default=argparse.SUPPRESS)
    parser.add_argument("--adam-beta1", type=float, default=argparse.SUPPRESS)
    parser.add_argument("--adam-beta2", type=float, default=argparse.SUPPRESS)
    parser.add_argument("--adam-eps", type=float, default=argparse.SUPPRESS)
    parser.add_argument("--weight-decay", type=float, default=argparse.SUPPRESS)
    parser.add_argument("--grad-clip-norm", type=float, default=argparse.SUPPRESS)
    parser.add_argument(
        "--lr-scheduler",
        dest="lr_scheduler",
        choices=("constant", "linear", "cosine"),
        default=argparse.SUPPRESS,
    )
    parser.add_argument("--warmup-steps", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--max-length", type=int, default=argparse.SUPPRESS)
    parser.add_argument(
        "--completion-only-loss",
        type=_boolean,
        metavar="{true,false}",
        default=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--assistant-only-loss",
        type=_boolean,
        metavar="{true,false}",
        default=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--add-eos-token",
        type=_boolean,
        metavar="{true,false}",
        default=argparse.SUPPRESS,
    )
    parser.add_argument("--max-in-flight", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--eval-steps", type=int, default=argparse.SUPPRESS)
    parser.add_argument(
        "--eval-before-train",
        type=_boolean,
        metavar="{true,false}",
        default=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--eval-after-train",
        type=_boolean,
        metavar="{true,false}",
        default=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=argparse.SUPPRESS,
        help="Rows per validation request; defaults to training batch size.",
    )
    parser.add_argument(
        "--eval-max-batches",
        type=int,
        default=argparse.SUPPRESS,
        help="Maximum validation batches per pass; omitted means the full validation set.",
    )
    parser.add_argument("--save-steps", type=int, default=argparse.SUPPRESS)
    parser.add_argument(
        "--sampler-enabled",
        type=_boolean,
        metavar="{true,false}",
        default=argparse.SUPPRESS,
        help="Enable or disable persistent sampler weight exports.",
    )
    parser.add_argument(
        "--sampler-save-steps",
        type=int,
        default=argparse.SUPPRESS,
        help="Export sampler weights every N updates and at successful completion. "
        "Use 0 to export only at completion when sampler exports are enabled.",
    )
    for name in PYTRIO_OPTION_ROUTES:
        parser.add_argument(
            "--" + name.replace("_", "-"), type=str, default=argparse.SUPPRESS,
            metavar="TEXT", help=pytrio_option_help(name),
        )
    parser.add_argument("--state-dir", default=argparse.SUPPRESS)
    parser.add_argument("--resume-from", default=argparse.SUPPRESS)
    parser.add_argument("--weights-from", default=argparse.SUPPRESS)
    parser.add_argument(
        "--display-name", default=argparse.SUPPRESS, metavar="TEXT",
        help="Display name for the PyTRIO session and saved checkpoints.",
    )
    parser.add_argument(
        "--description", default=argparse.SUPPRESS, metavar="TEXT",
        help="Description for the PyTRIO session and saved checkpoints.",
    )
    parser.add_argument(
        "--report-to",
        type=_report_target,
        metavar="{swanlab,tensorboard,wandb,none}",
        default=argparse.SUPPRESS,
    )
    parser.add_argument("--run-name", default=argparse.SUPPRESS)
    parser.add_argument("--log-dir", default=argparse.SUPPRESS)
    parser.add_argument("--logging-steps", type=int, default=argparse.SUPPRESS)
    parser.add_argument(
        "--record-histograms",
        type=_boolean,
        metavar="{true,false}",
        default=argparse.SUPPRESS,
    )
    parser.add_argument("--stop-after-step", type=int)
    parser.add_argument("--print-config", action="store_true")
    parser.add_argument("--output-format", choices=("text", "json"), default="text")
    parser.add_argument(
        "--result-path",
        type=Path,
        help="Write the final SFTState as JSON without redirecting stdout.",
    )
    parser.add_argument(
        "--output-dir",
        default=argparse.SUPPRESS,
        help="Group run artifacts in versioned children of this directory (output.add_version: false selects an exact empty directory).",
    )
    parser.add_argument("--debug", action="store_true", default=argparse.SUPPRESS)
    parser.set_defaults(command_handler=run)
    return parser


# ---------------------------------------------------------------------------
# Result output and training entry point
# ---------------------------------------------------------------------------


def render_result(state: SFTState, output_format: str) -> None:
    """Print the final public trainer state without inspecting PyTRIO objects."""

    if output_format == "json":
        print(json.dumps(asdict(state), sort_keys=True))
        return
    print(f"Completed {state.global_step} updates; checkpoint: {state.checkpoint_path}")


def save_result(state: SFTState, path: Path) -> Path:
    """Write the complete public trainer state to one explicit JSON path.

    The CLI owns this presentation artifact; trainer checkpoints and metric
    history keep their existing storage contracts. Creating only the selected
    parent directory avoids introducing a second, ambiguous output directory.
    """

    target = path.expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(asdict(state), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return target


def run(namespace: argparse.Namespace) -> int:
    """Build one SFT run and keep the CLI's single asyncio boundary.

    Returns zero after printing an effective config or completing training.
    Dataset and trainer errors propagate to the root CLI for consistent exit
    codes. ``SFTTrainer`` alone owns pending PyTRIO futures and their cleanup.
    """

    config = build_sft_config(namespace)
    if namespace.print_config:
        print(render_config(config))
        return 0
    report_training_paths(namespace, config)
    if not config.data.train_dataset:
        raise ValueError("A training dataset is required; set data.train_dataset or --train-dataset.")
    if (
        config.evaluation.steps > 0 or config.evaluation.before_train
    ) and not config.data.valid_dataset and not config.data.split_dataset_ratio:
        raise ValueError(
            "Periodic or pre-training evaluation requires data.valid_dataset or split_dataset_ratio."
        )

    legacy_cli = hasattr(namespace, "dataset") and not hasattr(namespace, "train_dataset")
    if legacy_cli:
        train_dataset = load_dataset_source(
            config.train_dataset,
            default_seed=config.training.seed,
        )
        eval_dataset = load_dataset_source(
            config.valid_dataset,
            default_seed=config.training.seed,
        )
    else:
        bundle = load_dataset_bundle(config.data, seed=config.training.seed)
        train_dataset, eval_dataset = bundle.train, bundle.validation
        for path in bundle.registry_files:
            print(f"[INFO:triotune] dataset_registry: loaded (path={path})", file=sys.stderr)
        for role, items in bundle.provenance.items():
            for item in items:
                print(
                    f"[INFO:triotune] {role}_dataset: ready "
                    f"(provider={item.provider}, id={item.dataset_id}, split={item.split}, "
                    f"rows={item.rows if item.rows is not None else 'unknown'}, format={item.format})",
                    file=sys.stderr,
                )

    # Trainer construction intentionally remains synchronous: it owns PyTRIO
    # client and tokenizer initialization, while train() owns CLI asyncio tasks.
    trainer = SFTTrainer(
        args=config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
    )
    result_path = getattr(namespace, "result_path", None)
    result_setter = getattr(trainer, "set_result_path", None)
    if result_path is not None and callable(result_setter):
        result_setter(result_path)

    # SFTTrainer owns all pending PyTRIO futures. Await only its public train
    # coroutine so evaluation and checkpoint barriers remain ordered.
    state = asyncio.run(
        trainer.train(stop_after_step=getattr(namespace, "stop_after_step", None))
    )
    if result_path is not None:
        artifacts = getattr(trainer, "_artifacts", None)
        artifact_result = (
            artifacts.paths.result
            if artifacts is not None and artifacts.paths is not None
            else None
        )
        saved_path = (
            artifact_result
            if artifact_result is not None and artifact_result.exists()
            else save_result(state, result_path)
        )
        print(f"[INFO:triotune] result: {saved_path}", file=sys.stderr)
    render_result(state, namespace.output_format)
    return 0
