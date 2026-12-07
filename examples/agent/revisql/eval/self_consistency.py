"""Execution-result self-consistency used by ReViSQL SC-N evaluation."""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Any

from ..environment import DatabaseCatalog, QueryResult
from ..reward.grading import results_match


def _result_fingerprint(result: QueryResult) -> tuple[Any, ...] | None:
    """Return a stable identity for grouping successfully executed queries."""

    if not result.ok:
        return None
    return tuple(tuple(str(value) for value in row) for row in result.rows)


def self_consistency_accuracy(
    rows: list[dict[str, Any]],
    episodes,
    catalog: DatabaseCatalog,
    *,
    seed: int = 42,
) -> dict[str, float]:
    """Vote by execution result and score one seeded candidate per largest group."""

    by_task: dict[str, list[Any]] = defaultdict(list)
    for episode in episodes:
        if episode.task_id is not None:
            by_task[episode.task_id].append(episode)
    rng = random.Random(seed)
    correct = evaluated = no_valid_execution = 0
    for row in rows:
        groups: dict[tuple[Any, ...], list[str]] = defaultdict(list)
        for episode in by_task.get(row["task_id"], []):
            sql = (episode.final_text or "").strip()
            if not sql:
                continue
            result = catalog.execute(row["task_id"], sql)
            fingerprint = _result_fingerprint(result)
            if fingerprint is not None:
                groups[fingerprint].append(sql)
        evaluated += 1
        if not groups:
            no_valid_execution += 1
            continue
        largest = max(len(candidates) for candidates in groups.values())
        tied = [
            candidates for candidates in groups.values() if len(candidates) == largest
        ]
        chosen_sql = rng.choice(rng.choice(tied))
        chosen = catalog.execute(row["task_id"], chosen_sql)
        expected = catalog.execute(row["task_id"], row["gold_sql"])
        correct += int(results_match(expected, chosen, row["grading_method"]))
    return {
        "sc/evaluated_tasks": float(evaluated),
        "sc/accuracy": correct / evaluated if evaluated else 0.0,
        "sc/no_valid_execution_rate": (
            no_valid_execution / evaluated if evaluated else 0.0
        ),
    }
