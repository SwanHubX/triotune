"""BIRD-compatible execution-result grading for rewards and evaluation."""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

try:
    from ..environment import QueryResult
except ImportError:  # Direct training script imports reward as a top-level package.
    from environment import QueryResult


def _nonempty_rows(rows: tuple[tuple[Any, ...], ...]) -> list[tuple[Any, ...]]:
    return [
        row
        for row in rows
        if any(value is not None and str(value).strip() for value in row)
    ]


def _normalized_row(row: tuple[Any, ...]) -> tuple[str, ...]:
    # The public ReViSQL grader ignores output-column order within each row.
    return tuple(sorted(str(value) for value in row))


def results_match(
    expected: QueryResult, actual: QueryResult, grading_method: str
) -> bool:
    """Apply the public BIRD/ReViSQL set, multiset, list, or subset semantics."""

    if not expected.ok or not actual.ok:
        return False
    left, right = _nonempty_rows(expected.rows), _nonempty_rows(actual.rows)
    if not left or not right:
        return not left and not right
    if len(left[0]) != len(right[0]):
        return False
    if len(left) == len(right) == 1 and len(left[0]) == len(right[0]) == 1:
        try:
            reference, candidate = float(left[0][0]), float(right[0][0])
            if math.isclose(reference, candidate, rel_tol=1e-2, abs_tol=1e-9):
                return True
        except (TypeError, ValueError):
            pass

    normalized_left = [_normalized_row(row) for row in left]
    normalized_right = [_normalized_row(row) for row in right]
    if "multiset" in grading_method:
        return Counter(normalized_left) == Counter(normalized_right)
    if "subset" in grading_method:
        try:
            _, operator, count_text = grading_method.split(",")
            required = int(count_text)
        except (TypeError, ValueError):
            return False
        unique_right = set(normalized_right)
        correct_size = (
            len(unique_right) == required
            if operator == "="
            else len(unique_right) >= required
        )
        return (
            operator in {"=", ">="}
            and correct_size
            and unique_right.issubset(set(normalized_left))
        )
    if "list" in grading_method:
        return normalized_left == normalized_right
    if "set" in grading_method:
        return set(normalized_left) == set(normalized_right)
    raise ValueError(f"Unsupported grading method: {grading_method}")
