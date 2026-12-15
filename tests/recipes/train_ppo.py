"""Run a small, observable PPO training job on the official GSM8K splits.

The recipe intentionally lives under ``tests``: it is a remote smoke/benchmark
job, not a unit test and not part of TrioTune's public framework surface.
"""

from __future__ import annotations

import argparse
import asyncio
from copy import deepcopy
import json
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from datasets import load_dataset

from triotune import PPOConfig, PPOTrainer
from triotune.utils.config import load_yaml_config


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "tests/configs/ppo_gsm8k.yaml"
ANSWER_MARKER = re.compile(r"####\s*(.+)")
BOXED_ANSWER = re.compile(r"\\boxed\{([^{}]+)\}")
QUESTION_SUFFIX = "\nGive the final numerical answer inside \\boxed{}."
RESULT_METRICS = (
    "time/train_runtime",
    "time/train_steps_per_second",
    "time/eval",
    "time/rollout",
    "time/step",
    "usage/train_tokens_total",
    "usage/actor_train_tokens_total",
    "usage/critic_train_tokens_total",
    "usage/sample_input_tokens_total",
    "usage/sample_output_tokens_total",
    "usage/eval_sample_input_tokens_total",
    "usage/eval_sample_output_tokens_total",
    "eval/success_rate",
)


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


def normalize_answer(value: str) -> str:
    return value.replace(",", "").replace("$", "").strip().rstrip(".")


def extract_reference_answer(value: str) -> str:
    match = ANSWER_MARKER.search(value)
    if match is None:
        raise ValueError("GSM8K answer is missing the '####' final-answer marker.")
    return normalize_answer(match.group(1))


def prepare_row(row: Mapping[str, Any]) -> dict[str, Any]:
    question, answer = row.get("question"), row.get("answer")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("GSM8K question must be a non-empty string.")
    if not isinstance(answer, str):
        raise ValueError("GSM8K answer must be a string.")
    return {
        "messages": [{"role": "user", "content": question + QUESTION_SUFFIX}],
        "answer": extract_reference_answer(answer),
        "question": question,
    }


def gsm8k_reward(
    *, row: dict[str, Any], completion: str, completion_ids: list[int]
) -> float:
    """Return binary exact-match reward, which is also evaluation accuracy."""

    del completion_ids
    matches = BOXED_ANSWER.findall(completion)
    prediction = normalize_answer(matches[-1]) if matches else None
    return float(prediction == normalize_answer(row["answer"]))


def load_rows(
    *,
    name: str,
    subset: str | None,
    split: str,
    samples: int,
    cache_dir: Path,
) -> list[dict[str, Any]]:
    selected_split = f"{split}[:{samples}]"
    dataset = load_dataset(
        name,
        subset,
        split=selected_split,
        cache_dir=str(cache_dir),
    )
    rows = [prepare_row(row) for row in dataset]
    if not rows:
        raise ValueError(f"GSM8K split {selected_split!r} returned no rows.")
    return rows


def load_settings(path: Path) -> dict[str, Any]:
    settings = load_yaml_config(path)
    dataset = settings.get("dataset")
    if not isinstance(dataset, dict):
        raise ValueError("The PPO smoke config requires a dataset mapping.")
    required = (
        "name",
        "train_split",
        "validation_split",
        "train_samples",
        "validation_samples",
        "cache_dir",
    )
    missing = [name for name in required if name not in dataset]
    if missing:
        raise ValueError(f"Missing dataset setting(s): {', '.join(missing)}")
    return settings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the 20-step GSM8K PPO smoke/benchmark job."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--steps", type=positive_int, help="Override training.max_steps."
    )
    parser.add_argument(
        "--epochs", type=positive_int, help="Override training.epochs."
    )
    parser.add_argument("--batch-size", type=positive_int)
    parser.add_argument("--train-samples", type=positive_int)
    parser.add_argument("--validation-samples", type=positive_int)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--project", help="Override the SwanLab project.")
    parser.add_argument("--run-name", help="Override the SwanLab run name.")
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Download and validate both dataset splits without starting PyTRIO.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    cli = build_parser().parse_args(argv)
    config_path = cli.config.expanduser().resolve()
    settings = deepcopy(load_settings(config_path))
    dataset = settings.pop("dataset")

    if cli.steps is not None:
        settings.setdefault("training", {})["max_steps"] = cli.steps
    if cli.epochs is not None:
        settings.setdefault("training", {})["epochs"] = cli.epochs
    if cli.batch_size is not None:
        settings.setdefault("training", {})["batch_size"] = cli.batch_size
    if cli.project is not None:
        settings.setdefault("reporting", {})["project"] = cli.project
    if cli.run_name is not None:
        settings.setdefault("reporting", {})["run_name"] = cli.run_name

    train_samples = cli.train_samples or dataset["train_samples"]
    validation_samples = cli.validation_samples or dataset["validation_samples"]
    cache_dir = (cli.cache_dir or Path(dataset["cache_dir"])).expanduser()
    if not cache_dir.is_absolute():
        cache_dir = ROOT / cache_dir

    common = {
        "name": dataset["name"],
        "subset": dataset.get("subset"),
        "cache_dir": cache_dir.resolve(),
    }
    train_rows = load_rows(
        **common,
        split=dataset["train_split"],
        samples=train_samples,
    )
    validation_rows = load_rows(
        **common,
        split=dataset["validation_split"],
        samples=validation_samples,
    )
    print(
        f"Prepared {len(train_rows)} train and {len(validation_rows)} validation "
        f"rows from {dataset['name']}."
    )
    if cli.prepare_only:
        return

    config = PPOConfig.from_modules(settings)
    trainer = PPOTrainer(
        args=config,
        train_dataset=train_rows,
        eval_dataset=validation_rows,
        reward_fn=gsm8k_reward,
    )
    state = asyncio.run(trainer.train())
    summary = {
        name: state.metrics[name]
        for name in RESULT_METRICS
        if name in state.metrics
    }
    print("PPO_SMOKE_RESULT=" + json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
