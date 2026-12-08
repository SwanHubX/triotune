"""Preview compact TrioTune progress bars without contacting PyTRIO.

Run from the repository root:

    uv run python tests/scripts/preview_terminal_progress.py
"""

import time

from tqdm import tqdm

from triotune.utils.terminal import (
    DPO_TRAIN_FIELDS,
    OPD_TRAIN_FIELDS,
    PPO_TRAIN_FIELDS,
    SFT_EVAL_FIELDS,
    SFT_TRAIN_FIELDS,
    write_progress_metrics,
    write_step_progress,
)


def preview(description, unit, fields, rows, *, write_each_step=True):
    """Render synthetic train steps or one final evaluation metric line."""

    last_metrics = None
    with tqdm(
        total=len(rows),
        desc=description,
        unit=unit,
        dynamic_ncols=True,
        leave=not write_each_step,
    ) as progress:
        for metrics in rows:
            progress.update(1)
            if write_each_step:
                write_step_progress(progress, metrics, fields)
            last_metrics = metrics
            time.sleep(0.08)
    if not write_each_step and last_metrics is not None:
        write_progress_metrics(progress, last_metrics, fields)


def scaled_rows(base, *, steps=5):
    """Create visibly changing values while preserving metric namespaces."""

    return [
        {
            name: value * (1 + index / 20) if "total" not in name else value * (index + 1)
            for name, value in base.items()
        }
        for index in range(steps)
    ]


if __name__ == "__main__":
    preview(
        "SFT train",
        "step",
        SFT_TRAIN_FIELDS,
        scaled_rows({
            "train/loss": 1.10,
            "train/token_accuracy": 0.64,
            "train/learning_rate": 8.5e-5,
            "grad_norm": 0.87,
            "usage/train_tokens_total": 4096,
        }),
    )
    preview(
        "SFT eval",
        "batch",
        SFT_EVAL_FIELDS,
        scaled_rows({"eval/loss": 1.02, "eval/perplexity": 2.77}),
        write_each_step=False,
    )
    preview(
        "DPO train",
        "step",
        DPO_TRAIN_FIELDS,
        scaled_rows({
            "train/loss": 0.43,
            "reward/accuracy": 0.75,
            "reward/margin": 0.38,
            "optim/lr": 5e-6,
            "optim/grad_norm": 0.69,
            "usage/train_tokens_total": 4096,
        }),
    )
    preview(
        "PPO train",
        "step",
        PPO_TRAIN_FIELDS,
        scaled_rows({
            "reward/mean": 0.68,
            "train/loss": 0.03,
            "policy/update_approx_kl": 0.006,
            "train/learning_rate": 1e-6,
            "train/grad_norm": 0.42,
            "usage/train_tokens_total": 8192,
        }),
    )
    preview(
        "OPD train",
        "step",
        OPD_TRAIN_FIELDS,
        scaled_rows({
            "train/loss": 0.08,
            "distill/reverse_kl_sampled": 0.14,
            "optim/lr": 1e-6,
            "optim/grad_norm": 0.45,
            "usage/train_tokens_total": 6144,
        }),
    )
