"""Run image SFT with in-memory rows through the existing SFTTrainer."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from generate_data import make_rows

from triotune.cli.config import load_sft_settings
from triotune.trainer import SFTConfig, SFTTrainer


def load_config(path: Path) -> SFTConfig:
    # Reuse CLI YAML path rules for datasets and output artifacts.
    return SFTConfig(**load_sft_settings(path.expanduser().resolve()))


async def train(config: SFTConfig, data_dir: Path | None = None) -> None:
    # In-memory relative image paths need an explicit base, unlike JSONL rows.
    if data_dir is not None:
        config.data.media.base_dir = str(data_dir.expanduser().resolve())
    rows = make_rows()
    trainer = SFTTrainer(args=config, train_dataset=rows, eval_dataset=rows[:1])
    try:
        state = await trainer.train()
        print(f"Completed {state.global_step} updates")
        print(f"Train checkpoint: {state.checkpoint_path or 'not saved'}")
        print(f"Sampler weights: {state.sampler_checkpoint_path or 'not exported'}")
    finally:
        await trainer.close()


def main() -> None:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=root / "sft.yaml")
    parser.add_argument(
        "--data-dir", type=Path,
        help="Override data.media.base_dir for in-memory image paths.",
    )
    options = parser.parse_args()
    asyncio.run(train(load_config(options.config), options.data_dir))


if __name__ == "__main__":
    main()
