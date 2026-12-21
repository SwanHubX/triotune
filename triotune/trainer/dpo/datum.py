"""DPO-specific causal alignment and PyTRIO Datum construction."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ...utils.datums import completion_datum


def build_dpo_datum(prompt: Sequence[int] | Any, completion: Sequence[int]) -> Any:
    """Mask prompt targets and align one preference completion causally."""

    return completion_datum(prompt, completion)


__all__ = ["build_dpo_datum"]
