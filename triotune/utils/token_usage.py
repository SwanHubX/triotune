"""Token accounting at the PyTRIO request boundary.

The helpers in this module deliberately count tokens rather than estimating
money.  PyTRIO exposes sampling input/output usage, but its public model
catalog and response types do not expose prices or cached-input usage.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from numbers import Integral
from typing import Any


def _nonnegative_int(value: Any, *, name: str) -> int:
    if not isinstance(value, Integral) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer.")
    return int(value)


def _model_input_length(datum: Any) -> int:
    model_input = getattr(datum, "model_input", None)
    return _input_length(model_input)


def _input_length(model_input: Any) -> int:
    from ..dataset.model_input import PreparedInput

    if isinstance(model_input, PreparedInput):
        return len(model_input)
    if hasattr(model_input, "chunks"):
        return len(PreparedInput(model_input))
    length = getattr(model_input, "length", None)
    if length is None:
        try:
            length = len(model_input)
        except TypeError as error:
            raise TypeError("Training datums must expose model_input.length.") from error
    return _nonnegative_int(length, name="model_input.length")


def compute_train_tokens(datums: Iterable[Any]) -> int:
    """Count all submitted model positions, including expanded image positions."""

    return sum(_model_input_length(datum) for datum in datums)


def compute_target_tokens(datums: Iterable[Any]) -> int:
    """Count effective text targets, excluding ignored or zero-weight targets.

    Preference/advantage fields have the same aligned target mask; image and
    conditioning positions never become text targets. This is separate from
    compute usage, which includes all input positions and repeated forwards.
    """

    from ..api.loss_api import (
        _finite_sequence,
        _token_sequence,
        _validate_target_masks,
    )

    count = 0
    for datum in datums:
        fields = datum.loss_fn_inputs
        targets = _token_sequence(
            fields["target_tokens"], field_name="target_tokens", allow_ignore=True,
        )
        if len(targets) != _model_input_length(datum):
            raise ValueError("target_tokens must align with expanded model positions.")
        weights = fields.get("weights")
        if weights is not None:
            weights = _finite_sequence(weights, field_name="weights", nonnegative=True)
            if len(weights) != len(targets):
                raise ValueError("weights must align with target_tokens.")
        _validate_target_masks(datum.model_input, targets, weights=weights)
        count += sum(
            target != -100 and (weights is None or weights[index] > 0)
            for index, target in enumerate(targets)
        )
    return count


@dataclass(frozen=True, slots=True)
class SampleTokens:
    """Input and generated token usage for one sampling request."""

    input_tokens: int
    output_tokens: int


def _field(value: Any, name: str) -> Any:
    if isinstance(value, dict):
        return value.get(name)
    return getattr(value, name, None)


def compute_sample_tokens(
    response: Any,
    *,
    prompt_tokens: int | None = None,
    prompt: Any = None,
) -> SampleTokens:
    """Read sampling usage, with expanded-input and generated-text fallbacks.

    PyTRIO 0.2.9 returns ``input_tokens`` and ``output_tokens`` directly.  The
    fallback keeps injected clients and older compatible response shapes
    measurable without inspecting a model name or maintaining a price table.
    Positive output usage takes precedence. Missing or zero output usage falls
    back to generated text token IDs when available, including SDK responses
    with default-zero usage. Zero without sequence details remains valid.
    """

    if prompt is not None:
        if prompt_tokens is not None:
            raise TypeError("pass either prompt or prompt_tokens, not both.")
        prompt_tokens = _input_length(prompt)
    fallback_input = (
        None
        if prompt_tokens is None
        else _nonnegative_int(prompt_tokens, name="prompt_tokens")
    )
    raw_input = _field(response, "input_tokens")
    if raw_input is None or (raw_input == 0 and fallback_input):
        if fallback_input is None:
            raise ValueError(
                "Sampling response has no input_tokens; prompt_tokens is required."
            )
        input_tokens = fallback_input
    else:
        input_tokens = _nonnegative_int(raw_input, name="response.input_tokens")

    raw_output = _field(response, "output_tokens")
    output_tokens = (
        None if raw_output is None
        else _nonnegative_int(raw_output, name="response.output_tokens")
    )
    if output_tokens is None or output_tokens == 0:
        sequences = _field(response, "sequences")
        if sequences is None:
            sequences = _field(response, "samples")
        if sequences is None:
            if output_tokens is None:
                raise ValueError("Sampling response has no output token information.")
        else:
            output_tokens = 0
            for sequence in sequences:
                tokens = _field(sequence, "tokens")
                if tokens is None:
                    tokens = _field(sequence, "completion_tokens")
                if tokens is None:
                    raise ValueError("Sampling sequence has no token IDs.")
                output_tokens += len(tokens)

    return SampleTokens(input_tokens, output_tokens)


SampleUsageCallback = Callable[[SampleTokens], None]


__all__ = [
    "SampleTokens",
    "SampleUsageCallback",
    "compute_sample_tokens",
    "compute_train_tokens",
    "compute_target_tokens",
]
