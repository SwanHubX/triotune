"""Materialize algorithm-prepared data as PyTRIO SDK objects.

This module is the final conversion boundary between local trainer data and
PyTRIO requests. It creates two SDK objects:

* ``ModelInput`` contains the token sequence consumed by the model.
* ``Datum`` combines that model input with aligned ``loss_fn_inputs``.

Algorithms remain responsible for labels, rewards, and advantages. The shared
causal/completion builders handle the next-token shift and neutral padding of
condition positions, including expanded image positions.

The optional factories serve two purposes: tests can inject lightweight fake
objects, and compatibility callers can provide constructors from a different
SDK version without changing trainer code.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any


def _default_model_input(tokens: Sequence[int]) -> Any:
    """Create the installed PyTRIO ``ModelInput`` from integer tokens.

    PyTRIO is imported inside the function so modules that only inspect local
    contracts do not need to initialize the SDK at import time.
    """

    import pytrio as trio

    return trio.ModelInput.from_ints(list(tokens))


def materialize_model_input(
    tokens: Sequence[int] | Any,
    *,
    model_input_factory: Callable[[Sequence[int]], Any] | None = None,
) -> Any:
    """Materialize prepared input, SDK input, or raw integer token IDs.

    ``PreparedInput`` is unwrapped and SDK inputs pass through unchanged,
    including their exact image chunks. Neither path calls ``from_ints`` or
    ``to_ints``, even when a factory is supplied. Raw integer sequences use the
    factory when supplied, otherwise the installed PyTRIO SDK constructor.

    Keeping this operation in one place gives training datums and
    inference-only scoring the same conversion semantics.

    Args:
        tokens: ``PreparedInput``, an SDK ``ModelInput``, or raw token IDs.
        model_input_factory: Optional constructor for raw token IDs, used
            instead of PyTRIO ``ModelInput.from_ints``.

    Returns:
        A materialized model-input object, or the original object when it does
        not require conversion.
    """

    from ..dataset.model_input import PreparedInput

    if isinstance(tokens, PreparedInput):
        tokens = tokens.model_input
    if hasattr(tokens, "chunks"):
        return tokens

    # Factories only convert raw inputs; chunk-based inputs above are complete.
    if model_input_factory is not None:
        return model_input_factory(tokens)

    # Plain token containers use the default PyTRIO representation. Other
    # objects are assumed to already satisfy the SDK model-input contract.
    if isinstance(tokens, Sequence) and not isinstance(tokens, (str, bytes, bytearray)):
        return _default_model_input(tokens)
    return tokens


def _default_datum(model_input: Any, loss_fn_inputs: Mapping[str, Any]) -> Any:
    """Create the installed PyTRIO ``Datum`` with copied loss inputs."""

    import pytrio as trio

    return trio.Datum(model_input=model_input, loss_fn_inputs=dict(loss_fn_inputs))


def materialize_datum(
    model_input: Sequence[int] | Any,
    loss_fn_inputs: Mapping[str, Any],
    *,
    model_input_factory: Callable[[Sequence[int]], Any] | None = None,
    datum_factory: Callable[..., Any] | None = None,
) -> Any:
    """Materialize one aligned PyTRIO Datum through optional factories.

    ``model_input`` may be a ``PreparedInput`` or an SDK ``ModelInput``; its
    chunks are preserved. When a token sequence is supplied, PyTRIO conversion
    or the explicit model-input factory is used. Factories
    keep this helper usable with fake clients and avoid importing PyTRIO in
    modules that only inspect the contract.

    Args:
        model_input: Prepared input, raw model token IDs, or an SDK model input.
        loss_fn_inputs: Already aligned fields consumed by the selected loss,
            such as ``target_tokens``, ``logprobs``, or ``advantages``.
        model_input_factory: Optional constructor for the model-input object.
        datum_factory: Optional constructor for the final datum object.

    Returns:
        A PyTRIO-compatible datum containing the materialized model input and a
        defensive copy of ``loss_fn_inputs``.
    """

    # Normalize the model-facing half first. This keeps SDK construction out of
    # algorithm modules and gives scoring and training identical input objects.
    model_input = materialize_model_input(
        model_input,
        model_input_factory=model_input_factory,
    )

    # Never retain the caller's mapping directly: later caller mutations must
    # not change a datum that has already been prepared for a remote request.
    values = dict(loss_fn_inputs)
    if datum_factory is not None:
        return datum_factory(model_input=model_input, loss_fn_inputs=values)
    return _default_datum(model_input, values)


def causal_datum(
    input_ids: Sequence[int] | Any,
    target_tokens: Sequence[int],
    *,
    model_input_factory: Callable[[Sequence[int]], Any] | None = None,
    datum_factory: Callable[..., Any] | None = None,
) -> Any:
    """Build the standard one-token-shifted causal-language-model Datum.

    The caller supplies a complete token sequence and targets that are already
    aligned to next-token prediction. For example::

        input_ids     = [token_0, token_1, token_2]
        model_input   = [token_0, token_1]
        target_tokens = [label_1, label_2]

    This helper removes only the final input token. It does not shift targets,
    create prompt masks, or add algorithm-specific auxiliary fields.

    Args:
        input_ids: Complete causal sequence (raw IDs, PreparedInput, or SDK
            ModelInput), including the final text target. Image chunks are
            preserved. The final expanded position must be text, including
            when a final image would occupy only one position.
        target_tokens: Pre-aligned next-token labels. Its length must equal
            ``len(input_ids) - 1``; ``-100`` may be used by callers as an
            ignored label where the selected loss supports it.
        model_input_factory: Optional constructor for the model-input object.
        datum_factory: Optional constructor for the final datum object.

    Returns:
        A datum whose model input and targets have identical expanded lengths.

    Raises:
        ValueError: If the sequence cannot form a causal pair or target lengths
            do not match the one-token shift.
    """

    from ..api.loss_api import SupervisedLossInput

    # Copy targets and raw token containers while preserving exact SDK chunks.
    targets = list(target_tokens)
    model_input, length = _causal_model_input(input_ids)
    if length < 2:
        raise ValueError("input_ids must contain at least two tokens.")
    if len(targets) != length - 1:
        raise ValueError("target_tokens must align with input_ids[:-1].")

    # Causal language modeling predicts every target from the token immediately
    # before it, so the final token is a label but never a model-input position.
    return SupervisedLossInput(model_input, targets).to_datum(
        model_input_factory=model_input_factory,
        datum_factory=datum_factory,
    )


def _causal_model_input(input_ids: Any) -> tuple[Any, int]:
    """Drop the final text position without flattening mixed input chunks."""

    from ..dataset.model_input import PreparedInput

    if hasattr(input_ids, "chunks"):
        input_ids = PreparedInput(input_ids)
    if isinstance(input_ids, PreparedInput):
        length = len(input_ids)
        if any(end == length for _, end in input_ids.image_spans):
            raise ValueError("Causal input must end with a final text position; cannot remove an image.")
        return input_ids.prefix(max(0, length - 1)).model_input, length
    tokens = list(input_ids)
    return tokens[:-1], len(tokens)


def completion_datum(
    prompt: Sequence[int] | Any,
    completion: Sequence[int],
    *,
    completion_mask: Sequence[bool] | None = None,
    weights: Sequence[float] | None = None,
    logprobs: Sequence[float] | None = None,
    advantages: Sequence[float] | None = None,
    model_input_factory: Callable[[Sequence[int]], Any] | None = None,
    datum_factory: Callable[..., Any] | None = None,
) -> Any:
    """Build a completion-only causal Datum for text or mixed image/text prompts.

    ``prompt`` accepts raw IDs, PreparedInput, or SDK ModelInput; ``completion``
    contains nonempty text token IDs. Fields and the optional boolean mask are
    completion-sized. The builder prepends ``expanded_prompt_length - 1``
    ignored targets and zero auxiliary values, so the last prompt position
    predicts the first completion token even when the prompt ends in an image.

    Supply either optional supervised ``weights`` or both policy ``logprobs``
    and ``advantages``. Masked completion fields are set to zero after numeric
    validation. An all-false mask is supported. Use ``auto_shift=False`` when
    submitting the returned Datum to PyTRIO.
    """

    from ..api.loss_api import (
        PolicyLossInput,
        SupervisedLossInput,
        _finite_sequence,
        _token_sequence,
    )
    from ..dataset.model_input import PreparedInput

    tokens = _token_sequence(completion, field_name="completion", allow_ignore=False)
    if hasattr(prompt, "chunks"):
        prompt = PreparedInput(prompt)
    if isinstance(prompt, PreparedInput):
        if not len(prompt):
            raise ValueError("prompt must contain at least one model position.")
        full_input = prompt.append_text(tokens)
    else:
        prompt = _token_sequence(prompt, field_name="prompt", allow_ignore=False)
        full_input = prompt + tokens
    model_input, length = _causal_model_input(full_input)
    padding = length - len(tokens) - 1
    mask = [True] * len(tokens) if completion_mask is None else list(completion_mask)
    if len(mask) != len(tokens) or any(type(active) is not bool for active in mask):
        raise ValueError("completion_mask must contain one boolean per completion token.")
    targets = [-100] * padding + [
        token if active else -100 for token, active in zip(tokens, mask, strict=True)
    ]

    def aligned(values: Any, name: str) -> list[float]:
        values = _finite_sequence(values, field_name=name, nonnegative=name == "weights")
        if len(values) != len(tokens):
            raise ValueError(f"{name} must align with completion tokens.")
        return [0.0] * padding + [
            value if active else 0.0 for value, active in zip(values, mask, strict=True)
        ]

    if (logprobs is None) != (advantages is None):
        raise ValueError("Policy completion requires both logprobs and advantages.")
    if logprobs is not None:
        if weights is not None:
            raise ValueError("Policy completion does not support supervised weights.")
        loss_input = PolicyLossInput(
            model_input, targets,
            logprobs=aligned(logprobs, "logprobs"),
            advantages=aligned(advantages, "advantages"),
        )
    else:
        loss_input = SupervisedLossInput(
            model_input, targets,
            weights=None if weights is None else aligned(weights, "weights"),
        )
    return loss_input.to_datum(
        model_input_factory=model_input_factory, datum_factory=datum_factory,
    )
