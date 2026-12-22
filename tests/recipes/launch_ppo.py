"""Run local PPO/GRPO smoke data with an inline reward, without factory imports."""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict
from pathlib import Path
import re

import yaml

from triotune import PPOConfig, PPOTrainer
from triotune.cli.config import load_sft_settings
from triotune.dataset import load_dataset_bundle


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs/launch_ppo.yaml"
BOXED = re.compile(r"\\boxed\{([^{}]+)\}")


def exact_match_reward(*, row, completion: str, completion_ids: list[int]) -> float:
    """Reward the last boxed answer only when it matches the reference."""
    del completion_ids
    matches = BOXED.findall(completion)
    return float(bool(matches) and matches[-1].strip() == str(row["answer"]).strip())


def boolean(value: str) -> bool:
    if value.lower() not in {"true", "false"}:
        raise argparse.ArgumentTypeError("value must be true or false")
    return value.lower() == "true"


# Keep the smoke command's overrides; config validation remains with PPOConfig.
OPTIONS = {
    "max_steps": (int, "training", "max_steps"),
    "batch_size": (int, "training", "batch_size"),
    "num_generations": (int, "rollout", "num_generations"),
    "max_tokens": (int, "rollout", "max_tokens"),
    "eval_steps": (int, "evaluation", "steps"),
    "eval_after_train": (boolean, "evaluation", "after_train"),
    "save_steps": (int, "checkpoint", "save_every"),
    "report_to": (str, "reporting", "report_to"),
    "output_dir": (str, "output", "output_dir"),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--algorithm", choices=("ppo", "grpo"), default="ppo")
    parser.add_argument("--train-dataset")
    parser.add_argument("--valid-dataset")
    for name, (kind, _, _) in OPTIONS.items():
        parser.add_argument("--" + name.replace("_", "-"), type=kind)
    parser.add_argument("--sampler-enabled", type=boolean)
    parser.add_argument("--sampler-save-steps", type=int)
    parser.add_argument("--print-config", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    return parser


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    settings = load_sft_settings(args.config.expanduser().resolve())
    data = settings.setdefault("data", {})
    if args.train_dataset is not None:
        data["train_dataset"] = [args.train_dataset]
    if args.valid_dataset is not None:
        data["valid_dataset"] = [args.valid_dataset]
    for name, (_, section, key) in OPTIONS.items():
        value = getattr(args, name)
        if value is not None:
            if name == "report_to" and value == "none":
                value = None
            settings.setdefault(section, {})[key] = value
    for name, key in (("sampler_enabled", "enabled"), ("sampler_save_steps", "save_every")):
        value = getattr(args, name)
        if value is not None:
            settings.setdefault("checkpoint", {}).setdefault("sampler", {})[key] = value
    config = PPOConfig.for_algorithm(args.algorithm, **settings)
    if args.print_config:
        print(yaml.safe_dump(asdict(config), sort_keys=False))
        return

    bundle = load_dataset_bundle(config.data, seed=config.training.seed)
    if bundle.train is None or not len(bundle.train):
        raise ValueError("The PPO smoke requires a non-empty training dataset.")
    for name, rows in (("train", bundle.train), ("validation", bundle.validation)):
        if rows is None:
            continue
        for index, row in enumerate(rows):
            if not str(row.get("answer", "")).strip():
                raise ValueError(f"{name} row {index} requires a non-empty answer.")
        print(f"Prepared {len(rows)} {name} rows.")
    if args.prepare_only:
        return

    trainer = PPOTrainer(
        args=config,
        train_dataset=bundle.train,
        eval_dataset=bundle.validation,
        reward_fn=exact_match_reward,
    )
    asyncio.run(trainer.train())


if __name__ == "__main__":
    main()
