"""OPD-specific causal alignment and PyTRIO Datum construction."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

from ...utils.datums import completion_datum
from .contracts import validate_logprobs, validate_tokens


# ---------------------------------------------------------------------------
# Next-token alignment
# ---------------------------------------------------------------------------


def build_opd_datum(
    prompt: Sequence[int] | Any,
    completion: Sequence[int],
    student: Sequence[float],
    advantages: Sequence[float],
    *,
    model_input_factory: Callable[[Sequence[int]], Any] | None = None,
    datum_factory: Callable[..., Any] | None = None,
) -> Any:
    """Mask prompt positions and align one sampled completion for policy loss.

    The returned datum is already next-token shifted and therefore must be used
    with ``auto_shift=False``.  Prompt targets use ``-100`` so they contribute
    neither gradients nor active-token normalization.
    """

    from ...dataset.model_input import PreparedInput

    if not isinstance(prompt, PreparedInput) and not hasattr(prompt, "chunks"):
        prompt = validate_tokens(prompt, source="Prompt")
    completion_tokens = validate_tokens(completion, source="Completion")
    student_logprobs = validate_logprobs(student, source="Student completion")
    advantage_values = [float(value) for value in advantages]
    # Completion tokens, behavior logprobs, and detached advantages describe
    # the same sampled actions and must therefore have identical lengths.
    if (
        len(completion_tokens) != len(student_logprobs)
        or len(completion_tokens) != len(advantage_values)
    ):
        raise ValueError("Completion tokens, logprobs and advantages must align.")
    if any(not math.isfinite(value) for value in advantage_values):
        raise ValueError("Distillation advantages must be finite.")

    return completion_datum(
        prompt, completion_tokens,
        logprobs=student_logprobs, advantages=advantage_values,
        model_input_factory=model_input_factory,
        datum_factory=datum_factory,
    )


__all__ = ["build_opd_datum"]


# ---------------------------------------------------------------------------
# OPSD policy Datum adapter
# ---------------------------------------------------------------------------


def build_opsd_datum(
    prompt: Sequence[int] | Any,
    completion: Sequence[int],
    behavior_logprobs: Sequence[float],
    advantages: Sequence[float],
    *,
    model_input_factory: Callable[[Sequence[int]], Any] | None = None,
    datum_factory: Callable[..., Any] | None = None,
) -> Any:
    """Build a prompt-masked Datum for the sampled-token OPSD objective."""
    return build_opd_datum(
        prompt,
        completion,
        behavior_logprobs,
        advantages,
        model_input_factory=model_input_factory,
        datum_factory=datum_factory,
    )


__all__.append("build_opsd_datum")
