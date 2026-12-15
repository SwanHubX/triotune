"""Train GSM8K with GRPO and a group-relative reward baseline.

Run from the repository root:

    uv run python examples/grpo/gsm8k_grpo.py --config examples/grpo/gsm8k_grpo_args.yaml
"""

from __future__ import annotations

import argparse
import asyncio
import re
from pathlib import Path
from typing import Any

from triotune.dataset import load_dataset_bundle
from triotune.trainer import PPOConfig, PPOTrainer
from triotune.utils.config import load_yaml_config

ROOT = Path(__file__).resolve().parents[2]
BOXED_ANSWER = re.compile(r"\\boxed\{([^{}]+)\}")


def normalize_answer(answer: str) -> str:
    return answer.replace(",", "").replace("$", "").strip().rstrip(".")


def gsm8k_reward(
    *, row: dict[str, Any], completion: str, completion_ids: list[int]
) -> float:
    """Give reward 1 when the final boxed answer matches the reference."""

    del completion_ids
    matches = BOXED_ANSWER.findall(completion)
    prediction = normalize_answer(matches[-1]) if matches else None
    return float(prediction == normalize_answer(row["answer"]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train GSM8K with GRPO")
    parser.add_argument("--config", type=Path, required=True, help="Path to the GRPO experiment YAML file.")
    args = parser.parse_args()

    settings = load_yaml_config(args.config)
    settings.setdefault("algorithm_name", "grpo")
    config = PPOConfig(**settings)
    bundle = load_dataset_bundle(config.data, seed=config.training.seed)
    if bundle.train is None:
        raise ValueError("data.train_dataset is required.")

    trainer = PPOTrainer(
        args=config,
        train_dataset=bundle.train,
        eval_dataset=bundle.validation,
        reward_fn=gsm8k_reward,
    )
    asyncio.run(trainer.train())


if __name__ == "__main__":
    main()
