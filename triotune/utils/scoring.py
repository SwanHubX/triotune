"""Score a fixed completion with a PyTRIO sampling client.

Sampling and scoring are different operations. Sampling chooses new tokens,
whereas ``compute_logprobs`` evaluates tokens that have already been chosen.
Several algorithms need the latter operation:

* DPO sums reference-policy token logprobs into one sequence score.
* OPD compares student and teacher logprobs token by token.
* PPO can use token logprobs from a reference or proximal policy for KL
  rewards, clipping, and policy-drift diagnostics.

PyTRIO scores the complete ``prompt + completion`` sequence, but these
algorithms consume only completion positions. This module centralizes that
boundary::

    prompt tokens + completion tokens
                    |
                    v
             PyTRIO ModelInput
                    |
                    v
            compute_logprobs()
                    |
                    v
       full-sequence scores -> completion-only scores

The module deliberately does not sum scores, calculate KL penalties, or build
advantages. Those transformations have algorithm-specific meanings and stay
in their respective trainer modules.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from numbers import Integral, Real
from typing import Any

from ..api.client_api import call, call_async
from ..dataset.model_input import PreparedInput
from .datums import materialize_model_input


def _tokens(values: Sequence[int], *, source: str) -> list[int]:
    """Copy and validate one model-token sequence.

    Args:
        values: Token IDs supplied by an algorithm-specific caller.
        source: Human-readable input name used in validation errors.

    Returns:
        A defensive list of ordinary Python integers.

    Raises:
        TypeError: If ``values`` is not a token sequence.
        ValueError: If the sequence is empty or contains an invalid token ID.
    """

    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise TypeError(f"{source} tokens must be a sequence.")
    tokens = list(values)
    if not tokens or any(
        not isinstance(token, Integral) or isinstance(token, bool) or token < 0
        for token in tokens
    ):
        raise ValueError(
            f"{source} tokens must contain nonnegative integer token IDs."
        )
    return [int(token) for token in tokens]


def _prompt(values: Any) -> PreparedInput | list[int]:
    """Validate a prompt while keeping image chunks and expanded positions."""

    if hasattr(values, "chunks"):
        values = PreparedInput(values)
    if isinstance(values, PreparedInput):
        if not len(values):
            raise ValueError("Prompt must contain at least one model position.")
        return values
    return _tokens(values, source="Prompt")


def _scoring_input(
    prompt_tokens: Any,
    completion_tokens: Sequence[int],
    model_input_factory: Callable[[Sequence[int]], Any] | None,
) -> tuple[Any, PreparedInput | list[int], int]:
    """Build the exact full scoring context shared by sync and async calls."""

    prompt = _prompt(prompt_tokens)
    completion = _tokens(completion_tokens, source="Completion")
    full = (
        prompt.append_text(completion)
        if isinstance(prompt, PreparedInput) else prompt + completion
    )
    return (
        materialize_model_input(full, model_input_factory=model_input_factory),
        prompt,
        len(completion),
    )


def completion_logprobs(
    values: Sequence[float | None],
    *,
    prompt: PreparedInput | Sequence[int] | Any | None = None,
    prompt_length: int | None = None,
    completion_length: int,
    source: str = "Scored",
) -> list[float]:
    """Extract finite completion scores from a full-sequence SDK response.

    PyTRIO returns one score per expanded input position and may use ``None``
    for the first and image positions. Their indices and validity are retained
    before selecting completion positions. Every completion text position must
    contain a finite, nonpositive logprob; missing scores are never zero-filled
    or dropped. This contract is distinct from shifted training forward output.

    Args:
        values: Full-sequence scores returned by ``compute_logprobs``.
        prompt: PreparedInput, SDK ModelInput, or raw prompt tokens. Its expanded
            length determines the completion boundary. Pass this or prompt_length.
        prompt_length: Legacy explicit expanded prompt length. For image inputs,
            prefer passing prompt to avoid guessing offsets from text tokens.
        completion_length: Number of completion tokens following the prompt.
        source: Policy/model label used in validation errors.

    Returns:
        Completion-only token logprobs in their original order.

    Raises:
        TypeError: If ``values`` is not a sequence.
        ValueError: If lengths do not align or a completion score is missing,
            non-finite, or positive.
    """

    if prompt is not None:
        if prompt_length is not None:
            raise TypeError("pass either prompt or prompt_length, not both.")
        prompt_length = len(_prompt(prompt))
    elif prompt_length is None:
        raise TypeError("prompt or prompt_length is required.")

    # Lengths define the only valid boundary between prompt and completion.
    # Validate them before slicing so malformed callers cannot silently shift
    # scores onto the wrong target tokens.
    for name, length, minimum in (
        ("prompt_length", prompt_length, 1),
        ("completion_length", completion_length, 1),
    ):
        if (
            not isinstance(length, Integral)
            or isinstance(length, bool)
            or length < minimum
        ):
            raise ValueError(f"{name} must be an integer >= {minimum}.")
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError(f"{source} logprobs must be a sequence.")

    # Copy the SDK result before checking it. Callers may pass a mutable list,
    # but scoring must be deterministic for the duration of this operation.
    scores = list(values)
    expected = int(prompt_length) + int(completion_length)
    if len(scores) != expected:
        raise ValueError(
            f"{source} logprobs must align with the full prompt plus completion."
        )

    # Keep validity at each original position. In particular, neither filling
    # None with zero nor removing it before slicing preserves this contract.
    valid = [
        isinstance(value, Real)
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and float(value) <= 0
        for value in scores
    ]
    start = int(prompt_length)
    for position in range(start, expected):
        if valid[position]:
            continue
        raise ValueError(
            f"{source} completion must contain finite, nonpositive logprobs; "
            f"missing or invalid score at expanded position {position} "
            f"(completion token {position - start})."
        )
    return [float(value) for value in scores[start:]]


def score_completion(
    client: Any,
    prompt_tokens: PreparedInput | Sequence[int] | Any,
    completion_tokens: Sequence[int],
    *,
    model_input_factory: Callable[[Sequence[int]], Any] | None = None,
    source: str = "Scored",
) -> list[float]:
    """Synchronously score one fixed completion without sampling new tokens.

    Args:
        client: Sampling client exposing ``compute_logprobs``.
        prompt_tokens: PreparedInput, SDK ModelInput, or conditioning token IDs.
        completion_tokens: Existing completion token IDs to evaluate.
        model_input_factory: Optional constructor for raw token sequences only.
            Prepared/SDK prompts preserve image chunks without using the factory.
        source: Policy/model label used in response-validation errors.

    Returns:
        One logprob for each completion token.
    """

    model_input, prompt, completion_length = _scoring_input(
        prompt_tokens, completion_tokens, model_input_factory,
    )
    values = call(client, "compute_logprobs", model_input)

    # Remove prompt positions while preserving one-to-one alignment between
    # the returned scores and ``completion_tokens``.
    return completion_logprobs(
        values,
        prompt=prompt,
        completion_length=completion_length,
        source=source,
    )


async def score_completion_async(
    client: Any,
    prompt_tokens: PreparedInput | Sequence[int] | Any,
    completion_tokens: Sequence[int],
    *,
    model_input_factory: Callable[[Sequence[int]], Any] | None = None,
    source: str = "Scored",
) -> list[float]:
    """Asynchronously score one fixed completion without blocking the loop.

    This is the asynchronous counterpart of :func:`score_completion`; input
    validation and output alignment are intentionally identical.

    Args:
        client: Sampling client exposing ``compute_logprobs_async`` or a
            compatible synchronous fallback.
        prompt_tokens: PreparedInput, SDK ModelInput, or conditioning token IDs.
        completion_tokens: Existing completion token IDs to evaluate.
        model_input_factory: Optional constructor for raw token sequences only.
        source: Policy/model label used in response-validation errors.

    Returns:
        One logprob for each completion token.
    """

    model_input, prompt, completion_length = _scoring_input(
        prompt_tokens, completion_tokens, model_input_factory,
    )
    values = await call_async(client, "compute_logprobs", model_input)

    # Apply the shared alignment checks after resolving the remote response.
    return completion_logprobs(
        values,
        prompt=prompt,
        completion_length=completion_length,
        source=source,
    )


__all__ = [
    "completion_logprobs",
    "score_completion",
    "score_completion_async",
]
