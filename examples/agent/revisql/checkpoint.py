"""Application-owned best-checkpoint selection during training."""

from __future__ import annotations

import json
from pathlib import Path

from triotune.agentrl import AgentTrainingLoop


class BestCheckpointAgentTrainingLoop(AgentTrainingLoop):
    """Save the policy whenever validation execution accuracy improves.

    Triotune keeps generic checkpoint cadence independent of task metrics. This
    small application subclass implements the article's selection rule without
    adding Text-to-SQL policy to the reusable trainer package.
    """

    def __init__(self, *args, best_manifest: str | Path, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.best_manifest = Path(best_manifest)
        self.best_accuracy = float("-inf")
        self.best_checkpoint: str | None = None
        self.best_step: int | None = None

    async def evaluate(self, dataset=None) -> dict[str, float]:
        metrics = await super().evaluate(dataset)
        accuracy = float(metrics["eval/agent/success_rate"])
        if accuracy > self.best_accuracy:
            trainer = self.trainer
            # Periodic and final checkpointing may already have saved these
            # exact weights. Reuse that URI instead of submitting the same
            # deterministic checkpoint name twice for one global step.
            if trainer._checkpoint.saved_step == trainer.state.global_step:
                checkpoint = trainer.state.checkpoint_path
                if checkpoint is None:
                    raise RuntimeError(
                        "The current checkpoint step has no actor checkpoint path."
                    )
            else:
                checkpoint = await trainer.save_checkpoint()
            self.best_accuracy = accuracy
            self.best_checkpoint = checkpoint
            self.best_step = trainer.state.global_step
            self.best_manifest.parent.mkdir(parents=True, exist_ok=True)
            self.best_manifest.write_text(
                json.dumps(
                    {
                        "checkpoint": checkpoint,
                        "global_step": self.best_step,
                        "validation_accuracy": accuracy,
                    },
                    indent=2,
                    allow_nan=False,
                )
                + "\n",
                encoding="utf-8",
            )
        return metrics
