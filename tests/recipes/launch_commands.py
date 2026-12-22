"""Small factories used by the documented remote CLI smoke commands."""

from __future__ import annotations

import re

from examples.agent.calculator.agent import calculator_workflow

_BOXED = re.compile(r"\\boxed\{([^{}]+)\}")


def exact_match_reward(*, row, completion: str, completion_ids: list[int]) -> float:
    """Score a final boxed integer against the fixture row's answer."""
    del completion_ids
    matches = _BOXED.findall(completion)
    return float(bool(matches) and matches[-1].strip() == str(row["answer"]).strip())


def make_exact_match_reward():
    """Return the reward callable expected by ``triotune rl train --reward``."""
    return exact_match_reward


__all__ = ["calculator_workflow", "exact_match_reward", "make_exact_match_reward"]
