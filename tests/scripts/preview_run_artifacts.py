"""Preview real Trainer progress and run artifacts without remote services.

Run from the repository root:

    uv run python tests/scripts/preview_run_artifacts.py

The script injects a small in-memory PyTRIO-compatible client into the real
SFTTrainer. It exercises the normal Trainer lifecycle, metric writer, terminal
reporter, checkpoint URI indexing, and artifact finalization without network
access or model downloads.
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from triotune.api import ModelConfig, SFTConfig
from triotune.trainer import SFTTrainer


class PreviewTokenizer:
    """Provide only the deterministic text-token interface used by SFT."""

    eos_token_id = 255

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [ord(character) for character in text]


class PreviewFuture:
    """Model the second awaitable stage returned by asynchronous PyTRIO calls."""

    def __init__(self, value: object) -> None:
        self.value = value

    async def resolve(self) -> object:
        await asyncio.sleep(0.08)
        return self.value

    def __await__(self):
        return self.resolve().__await__()


class PreviewTrainingClient:
    """Return stable remote-like metrics and URI-only checkpoints."""

    def get_tokenizer(self) -> PreviewTokenizer:
        return PreviewTokenizer()

    def forward_backward(
        self,
        datums: list[object],
        **kwargs: object,
    ) -> object:
        del datums, kwargs
        return SimpleNamespace(
            metrics={
                "loss_mean": 0.4281,
                "token_count": 12,
                "token_accuracy": 0.875,
            }
        )

    def forward(self, datums: list[object], **kwargs: object) -> object:
        del kwargs
        token_count = sum(
            target != -100
            for datum in datums
            for target in datum.loss_fn_inputs["target_tokens"].data
        )
        return SimpleNamespace(
            metrics={
                "loss_mean": 0.25,
                "loss_sum": 0.25 * token_count,
                "token_count": token_count,
            }
        )

    def optim_step(self, params: object) -> object:
        del params
        return SimpleNamespace(metrics={"grad_norm": 0.125})

    def save_state(self, *, name: str) -> object:
        # The preview deliberately returns only the same kind of remote URI
        # that a real PyTRIO save would expose. No weight file is created.
        return SimpleNamespace(path=f"trio://preview/{name}")

    async def forward_backward_async(
        self,
        datums: list[object],
        **kwargs: object,
    ) -> PreviewFuture:
        return PreviewFuture(self.forward_backward(datums, **kwargs))

    async def forward_async(
        self,
        datums: list[object],
        **kwargs: object,
    ) -> PreviewFuture:
        return PreviewFuture(self.forward(datums, **kwargs))

    async def optim_step_async(self, params: object) -> PreviewFuture:
        return PreviewFuture(self.optim_step(params))

    async def save_state_async(self, *, name: str) -> PreviewFuture:
        return PreviewFuture(self.save_state(name=name))


class PreviewService:
    """Create the single local client requested by SFTTrainer."""

    def __init__(self) -> None:
        self.client = PreviewTrainingClient()

    def create_lora_training_client(self, **kwargs: object) -> PreviewTrainingClient:
        del kwargs
        return self.client


def parser() -> argparse.ArgumentParser:
    """Build output options matching the public CLI distinction."""

    result = argparse.ArgumentParser(
        description="Preview Trainer output and inspect finalized run artifacts."
    )
    paths = result.add_mutually_exclusive_group()
    paths.add_argument(
        "--output-dir",
        type=Path,
        help="Use one exact absent or empty run directory.",
    )
    paths.add_argument(
        "--output-parent",
        type=Path,
        default=Path("output/local-artifact-preview"),
        help="Create a versioned run directory below this experiment parent.",
    )
    return result


async def run(arguments: argparse.Namespace) -> Path:
    """Execute three real Trainer steps without adding presentation output."""

    output = (
        {"output_dir": str(arguments.output_dir), "add_version": False}
        if arguments.output_dir is not None
        else {"output_dir": str(arguments.output_parent)}
    )
    config = SFTConfig(
        model=ModelConfig("preview/local-model", 8),
        training={
            "batch_size": 1,
            "max_steps": 3,
            "seed": 42,
        },
        checkpoint={"save_every": 2},
        evaluation={
            "steps": 2,
            "before_train": True,
            "after_train": True,
        },
        execution={"max_in_flight": 1},
        output=output,
    )
    train_rows = [
        {"text": "first local preview row"},
        {"text": "second local preview row"},
        {"text": "third local preview row"},
    ]
    eval_rows = [{"text": "local validation row"}]
    service = PreviewService()

    with patch(
        "triotune.trainer.sft_trainer.trio.ServiceClient",
        return_value=service,
    ):
        trainer = SFTTrainer(
            args=config,
            train_dataset=train_rows,
            eval_dataset=eval_rows,
        )
        state = await trainer.train()

    paths = trainer._artifacts.paths
    assert paths is not None
    assert state.checkpoint_path == "trio://preview/sft-trainer-step-00000003"
    return paths.run_dir


if __name__ == "__main__":
    asyncio.run(run(parser().parse_args()))
