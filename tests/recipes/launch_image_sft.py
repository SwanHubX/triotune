"""Generate tiny local images and optionally train the documented image SFT."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from PIL import Image

from triotune.cli.config import load_sft_settings
from triotune.trainer import SFTConfig, SFTTrainer


def make_rows() -> list[dict]:
    return [{
        "prompt": [{"role": "user", "content": [
            {"type": "image", "image": "./images/red.png"},
            {"type": "text", "text": "What color is the first image?"},
            {"type": "image_url", "image_url": {"url": "./images/blue.png"}},
            {"type": "text", "text": "What color is the second image?"},
        ]}],
        "completion": [{
            "role": "assistant", "content": "The first is red; the second is blue."
        }],
    }]


def generate_data(directory: Path) -> None:
    image_dir = directory / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    for color in ("red", "blue"):
        with Image.new("RGB", (56, 56), color) as image:
            image.save(image_dir / f"{color}.png")
    row = make_rows()[0]
    for split in ("train", "valid"):
        (directory / f"{split}.jsonl").write_text(
            json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8"
        )


async def train(config: SFTConfig) -> None:
    rows = make_rows()
    trainer = SFTTrainer(args=config, train_dataset=rows, eval_dataset=rows)
    try:
        state = await trainer.train()
        print(f"Completed {state.global_step} updates")
        print(f"Train checkpoint: {state.checkpoint_path or 'not saved'}")
        print(f"Sampler weights: {state.sampler_checkpoint_path or 'not exported'}")
    finally:
        await trainer.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--prepare-only", action="store_true",
        help="Generate local PNG and JSONL fixtures without starting training.",
    )
    args = parser.parse_args()
    settings = load_sft_settings(args.config.expanduser().resolve())
    config = SFTConfig(**settings)
    data_dir = Path(config.data.media.base_dir).expanduser().resolve()
    generate_data(data_dir)
    if args.prepare_only:
        print(f"Generated local image SFT data in {data_dir}")
        return
    asyncio.run(train(config))


if __name__ == "__main__":
    main()
