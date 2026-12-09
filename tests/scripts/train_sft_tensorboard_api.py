"""Run named SFT experiments through the public Python API.

From the repository root:

    uv run --extra tensorboard python tests/scripts/train_sft_tensorboard_api.py
    uv run --extra tensorboard tensorboard --logdir output/tensorboard-sft-api

The script deliberately disables general run artifacts so TensorBoard writes
each experiment directly below ``--log-dir`` as ``<run_name>/``.
"""

from __future__ import annotations

import argparse
import asyncio
from copy import deepcopy
from pathlib import Path
from typing import Any

from triotune.dataset.sources import load_dataset_source
from triotune.trainer import SFTConfig, SFTTrainer
from triotune.utils.config import load_yaml_config


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "tests/configs/sft_tensorboard_cli.yaml"


def positive_int(value: str) -> int:
    """Parse a positive optimizer-step count."""

    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("step counts must be positive")
    return number


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--steps", type=positive_int, nargs="+", default=[10, 20, 30]
    )
    parser.add_argument("--run-name", default="sft-api-tensorboard")
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=ROOT / "output/tensorboard-sft-api",
    )
    return parser.parse_args(argv)


def experiment_config(
    settings: dict[str, Any],
    *,
    steps: int,
    run_name: str,
    log_dir: Path,
) -> SFTConfig:
    """Return one independently named TensorBoard experiment configuration."""

    values = deepcopy(settings)
    values.setdefault("training", {})["max_steps"] = steps
    values.setdefault("reporting", {}).update(
        report_to="tensorboard",
        run_name=run_name,
        log_dir=str(log_dir),
    )
    values["output"] = {"enabled": False}
    return SFTConfig(**values)


async def run(args: argparse.Namespace) -> None:
    config_path = args.config.expanduser().resolve()
    settings = load_yaml_config(config_path)
    source = settings.get("train_dataset")
    if not isinstance(source, dict) or not isinstance(source.get("path"), str):
        raise ValueError("config must define train_dataset.path")
    dataset_path = Path(source["path"]).expanduser()
    if not dataset_path.is_absolute():
        source["path"] = str((config_path.parent / dataset_path).resolve())

    log_dir = args.log_dir.expanduser().resolve()
    for steps in args.steps:
        run_name = f"{args.run_name}-{steps}-step"
        config = experiment_config(
            settings,
            steps=steps,
            run_name=run_name,
            log_dir=log_dir,
        )
        train_dataset = load_dataset_source(
            config.train_dataset,
            default_seed=config.training.seed,
        )
        trainer = SFTTrainer(args=config, train_dataset=train_dataset)
        state = await trainer.train()
        if state.global_step != steps:
            raise RuntimeError(
                f"Expected {steps} updates, completed {state.global_step}."
            )
        print(
            f"run_name={run_name} steps={state.global_step} "
            f"checkpoint={state.checkpoint_path}"
        )

    print(f"TensorBoard logs: {log_dir}")
    print(f"Open them with: uv run --extra tensorboard tensorboard --logdir {log_dir}")


if __name__ == "__main__":
    asyncio.run(run(parse_args()))
