"""Validate next-token-aligned training outputs, separately from sampling.

Training forward/custom loss returns one value per Datum target. Ignored
targets may have unavailable scores; select valid text targets before numeric
conversion or arithmetic. Sampling's full-input first-position offset does
not apply here.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from numbers import Real
from typing import Any


def training_logprobs(values: Any, targets: Sequence[int], *, source: str) -> list[float]:
    """Return aligned finite scores, using neutral zeros at ignored targets.

    Zeros are created only after the target mask excludes ignored positions.
    None/NaN at an active text target is an error, never a missing zero score.
    """

    if hasattr(values, "tolist"):
        values = values.tolist()
    elif hasattr(values, "data"):
        values = values.data
    if (
        not isinstance(values, Sequence) or isinstance(values, (str, bytes))
        or len(values) != len(targets)
    ):
        raise ValueError(
            f"{source} logprobs are not aligned with training targets; "
            "causally aligned positions are required."
        )
    result = []
    for index, (value, target) in enumerate(zip(values, targets, strict=True)):
        if target == -100:
            result.append(0.0)
            continue
        if (
            not isinstance(value, Real) or isinstance(value, bool)
            or not math.isfinite(float(value))
        ):
            raise ValueError(f"{source} text target {index} requires a finite logprob.")
        result.append(float(value))
    return result


def masked_training_logprobs(values: Any, targets: Sequence[int], *, source: str) -> Any:
    """Validate SDK custom-loss tensors and exclude ignored values pre-math.

    Masked fill retains a zero gradient for ignored positions, including rows
    with no active targets, without evaluating NaN multiplied by zero.
    """

    import torch

    if not isinstance(values, torch.Tensor) or values.ndim != 1 or values.numel() != len(targets):
        raise ValueError(
            f"{source} logprobs are not aligned with training targets; "
            "causally aligned positions are required."
        )
    active = torch.tensor([token != -100 for token in targets], device=values.device, dtype=torch.bool)
    if not torch.isfinite(values[active]).all():
        raise ValueError(f"{source} active text targets require finite logprobs.")
    return values.masked_fill(~active, 0.0)
