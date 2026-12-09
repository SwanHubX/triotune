"""Supervise GSM8K solutions with prompt/completion-masked SFT."""

import argparse
import asyncio
from pathlib import Path

from datasets import load_dataset

from triotune.dataset import load_dataset_bundle
from triotune.trainer import DatasetConfig, SFTConfig, SFTTrainer
from triotune.utils.config import load_yaml_config

ROOT = Path(__file__).resolve().parents[2]


def load_data(
    source: DatasetConfig | None,
    seed: int | None,
    *,
    base_dir: Path | None = None,
):
    """Compatibility loader retained for older tutorial configurations."""

    if source is None:
        return None
    if source.source is None:
        raise ValueError("A dataset path is required.")
    path = Path(source.source).expanduser()
    root = ROOT if base_dir is None else base_dir
    path = path if path.is_absolute() else root / path
    dataset = load_dataset(
        "json", data_files={source.split: str(path.resolve())}, split=source.split,
        **source.loader_options,
    )
    if source.shuffle:
        dataset = dataset.shuffle(seed=source.seed if source.seed is not None else seed)
    if source.sample is not None:
        dataset = dataset.select(range(min(source.sample, len(dataset))))
    if not len(dataset):
        raise ValueError(f"Dataset {path} must contain at least one row.")
    return dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to the experiment YAML file.",
    )
    config_path = parser.parse_args().config.expanduser().resolve()
    settings = load_yaml_config(config_path)
    legacy_sources = "train_dataset" in settings
    config = SFTConfig(**settings)
    if legacy_sources:
        if config.train_dataset is None:
            raise ValueError("train_dataset is required.")
        train_dataset = load_data(config.train_dataset, config.training.seed, base_dir=config_path.parent)
        eval_dataset = load_data(config.valid_dataset, config.training.seed, base_dir=config_path.parent)
    else:
        bundle = load_dataset_bundle(config.data, seed=config.training.seed)
        if bundle.train is None:
            raise ValueError("data.train_dataset is required.")
        train_dataset, eval_dataset = bundle.train, bundle.validation
    trainer = SFTTrainer(
        args=config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
    )
    state = asyncio.run(trainer.train())
    print(f"Completed {state.global_step} updates; checkpoint: {state.checkpoint_path}")


if __name__ == "__main__":
    main()
