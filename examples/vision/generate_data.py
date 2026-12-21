"""Generate tiny local images and prompt/completion JSONL for image SFT."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def make_rows():
    """Return fresh rows with image paths relative to the data root."""
    return [
        {
            "prompt": [{"role": "user", "content": [
                {"type": "image", "image": f"./images/{color}.png"},
                {"type": "text", "text": "图片是什么颜色？"},
            ]}],
            "completion": [{"role": "assistant", "content": answer}],
        }
        for color, answer in (("red", "红色。"), ("blue", "蓝色。"))
    ]


def generate_data(directory: Path) -> None:
    """Write small fixtures without a model or remote service."""
    from PIL import Image

    image_dir = directory / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    for color in ("red", "blue"):
        with Image.new("RGB", (56, 56), color) as image:
            image.save(image_dir / f"{color}.png")
    rows = make_rows()
    # Reuse one row to exercise evaluation, not to measure model quality.
    for name, split in (("train", rows), ("valid", rows[:1])):
        (directory / f"{name}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in split),
            encoding="utf-8",
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path(__file__).resolve().parent / "generated",
    )
    directory = parser.parse_args().output_dir.expanduser().resolve()
    generate_data(directory)
    print(f"Generated images and train/valid JSONL in {directory}")


if __name__ == "__main__":
    main()
