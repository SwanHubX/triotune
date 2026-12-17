"""Compact, algorithm-aware metric output beside terminal progress bars.

This module deliberately formats metrics only. Trainers remain responsible for
computing values with the correct statistical weights, deciding when a global
step has completed, and persisting the complete metric set through MetricsAPI.
Keeping those responsibilities separate prevents a terminal-only alias or
rounding rule from changing backend metrics, JSONL history, or checkpoint state.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from numbers import Real
from typing import TypeAlias


# ---------------------------------------------------------------------------
# Progress field contracts
# ---------------------------------------------------------------------------

MetricNames: TypeAlias = str | tuple[str, ...]
ProgressField: TypeAlias = tuple[str, MetricNames, str]


SFT_TRAIN_FIELDS: tuple[ProgressField, ...] = (
    ("epoch", "train/epoch", ".3f"),
    ("loss", "train/loss", ".4f"),
    ("token_acc", "train/token_accuracy", ".4f"),
    ("lr", "train/learning_rate", ".2e"),
    ("grad_norm", ("train/grad_norm", "optim/grad_norm", "grad_norm"), ".4f"),
    ("step_tokens", ("usage/train_tokens", "train/tokens"), ".0f"),
    ("train_tokens_total", "usage/train_tokens_total", ".0f"),
)
SFT_EVAL_FIELDS: tuple[ProgressField, ...] = (
    ("loss", "eval/loss", ".4f"),
    ("ppl", "eval/perplexity", ".4f"),
)

DPO_TRAIN_FIELDS: tuple[ProgressField, ...] = (
    ("epoch", "train/epoch", ".3f"),
    ("loss", "train/loss", ".4f"),
    ("accuracy", "reward/accuracy", ".4f"),
    ("margin", "reward/margin", ".4f"),
    ("lr", ("train/learning_rate", "optim/lr"), ".2e"),
    ("grad_norm", ("train/grad_norm", "optim/grad_norm", "grad_norm"), ".4f"),
    ("step_tokens", ("usage/train_tokens", "data/tokens"), ".0f"),
    ("train_tokens_total", "usage/train_tokens_total", ".0f"),
)
DPO_EVAL_FIELDS: tuple[ProgressField, ...] = (
    ("loss", "eval/loss", ".4f"),
    ("accuracy", "eval/reward_accuracy", ".4f"),
    ("margin", "eval/reward_margin", ".4f"),
)

PPO_TRAIN_FIELDS: tuple[ProgressField, ...] = (
    ("epoch", "train/epoch", ".3f"),
    ("reward", "reward/mean", ".4f"),
    ("loss", "train/loss", ".4f"),
    (
        "kl",
        ("policy/reference_kl_sampled", "policy/update_approx_kl"),
        ".4f",
    ),
    ("lr", "train/learning_rate", ".2e"),
    ("grad_norm", ("train/grad_norm", "optim/grad_norm"), ".4f"),
    ("step_tokens", ("usage/train_tokens", "train/action_tokens"), ".0f"),
    ("train_tokens_total", "usage/train_tokens_total", ".0f"),
)
PPO_EVAL_FIELDS: tuple[ProgressField, ...] = (
    ("reward", "eval/reward_mean", ".4f"),
    ("success", "eval/success_rate", ".4f"),
)

OPD_TRAIN_FIELDS: tuple[ProgressField, ...] = (
    ("epoch", "train/epoch", ".3f"),
    ("loss", "train/loss", ".4f"),
    ("reverse_kl", "distill/reverse_kl_sampled", ".4f"),
    ("lr", ("train/learning_rate", "optim/lr"), ".2e"),
    ("grad_norm", ("train/grad_norm", "optim/grad_norm"), ".4f"),
    ("step_tokens", ("usage/train_tokens", "data/input_tokens"), ".0f"),
    ("train_tokens_total", "usage/train_tokens_total", ".0f"),
)
OPD_EVAL_FIELDS: tuple[ProgressField, ...] = (
    ("reverse_kl", "eval/reverse_kl_sampled", ".4f"),
)

AGENT_PPO_TRAIN_FIELDS: tuple[ProgressField, ...] = (
    ("epoch", "train/epoch", ".3f"),
    ("reward", ("agent/reward_mean", "reward/mean"), ".4f"),
    ("success", "agent/success_rate", ".4f"),
    ("loss", "train/loss", ".4f"),
    (
        "kl",
        ("policy/reference_kl_sampled", "policy/update_approx_kl"),
        ".4f",
    ),
    ("step_tokens", ("usage/train_tokens", "train/action_tokens"), ".0f"),
    ("train_tokens_total", "usage/train_tokens_total", ".0f"),
)
AGENT_EVAL_FIELDS: tuple[ProgressField, ...] = (
    ("reward", "eval/agent/reward_mean", ".4f"),
    ("success", "eval/agent/success_rate", ".4f"),
)
AGENT_OPD_TRAIN_FIELDS: tuple[ProgressField, ...] = (
    ("epoch", "train/epoch", ".3f"),
    ("loss", "train/loss", ".4f"),
    ("reverse_kl", "distill/reverse_kl_sampled", ".4f"),
    ("step_tokens", ("usage/train_tokens", "agent/opd_action_tokens"), ".0f"),
    ("train_tokens_total", "usage/train_tokens_total", ".0f"),
)


# ---------------------------------------------------------------------------
# Stable selection and formatting
# ---------------------------------------------------------------------------

def format_progress_metrics(
    metrics: Mapping[str, object],
    fields: Sequence[ProgressField],
) -> dict[str, str]:
    """Return finite, available metrics in the profile's declared order.

    A field may declare fallback metric names for backend compatibility. The
    first finite real value wins. Missing values are omitted instead of being
    rendered as zero, because zero would falsely claim that a measurement was
    produced. Boolean values are rejected even though ``bool`` subclasses
    ``int`` in Python.
    """

    formatted: dict[str, str] = {}
    for label, raw_names, format_spec in fields:
        names = (raw_names,) if isinstance(raw_names, str) else raw_names
        for name in names:
            value = metrics.get(name)
            if (
                isinstance(value, Real)
                and not isinstance(value, bool)
                and math.isfinite(float(value))
            ):
                formatted[label] = format(float(value), format_spec)
                break
    return formatted


def progress_metric_line(metrics: Mapping[str, str]) -> str:
    """Render one Python-style metric mapping without quoting numeric text."""

    return "{" + ", ".join(
        f"{label!r}: {value}" for label, value in metrics.items()
    ) + "}"


def write_progress_metrics(
    progress: object,
    metrics: Mapping[str, object],
    fields: Sequence[ProgressField],
) -> dict[str, str]:
    """Write compact metrics without extending the progress bar's own line.

    ``tqdm.write`` temporarily clears and then restores active progress bars,
    so ordinary terminal wrapping is safe even on narrow displays. Callers
    update the counter separately at their algorithm-specific success boundary.
    Returning the mapping keeps selection and precision directly testable.
    """

    formatted = format_progress_metrics(metrics, fields)
    writer = getattr(progress, "write", None)
    if formatted and callable(writer):
        output = getattr(progress, "fp", None)
        if output is None:
            writer(progress_metric_line(formatted))
        else:
            # Keep metric lines on the progress stream (normally stderr), so
            # machine-readable CLI results on stdout remain valid JSON.
            writer(progress_metric_line(formatted), file=output)
    return formatted


def write_step_progress(
    progress: object,
    metrics: Mapping[str, object],
    fields: Sequence[ProgressField],
    *,
    log_callback: Callable[..., None] | None = None,
) -> dict[str, str]:
    """Persist one completed-step progress snapshot and its metric line.

    Unlike ``tqdm.write``, this intentionally retains the current progress bar
    in terminal history. The caller must advance the counter first and create
    the training bar with ``leave=False`` so closing it does not append a
    duplicate final snapshot. A normal newline after the metric mapping lets a
    narrow terminal wrap the mapping without corrupting later progress rows.
    """

    formatted = format_progress_metrics(metrics, fields)
    if log_callback is not None:
        # The reporter owns the log profile. Passing the original mapping lets
        # the same callback serve direct ``step()`` calls and progress bars
        # without algorithm loops formatting a second textual representation.
        log_callback(
            step=int(getattr(progress, "n", 0)),
            total=getattr(progress, "total", None),
            metrics=metrics,
        )
    if not formatted:
        return formatted
    refresher = getattr(progress, "refresh", None)
    output = getattr(progress, "fp", None)
    if not callable(refresher) or output is None:
        return write_progress_metrics(progress, metrics, fields)
    refresher()
    output.write("\n")
    output.write(progress_metric_line(formatted) + "\n")
    flush = getattr(output, "flush", None)
    if callable(flush):
        flush()
    return formatted
