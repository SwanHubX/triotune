"""Load immutable ReViSQL parquet artifacts into AgentRL task rows."""

from __future__ import annotations

import random
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

SYSTEM_PROMPT = """You are a data science expert solving a Text-to-SQL task.

Use the database schema, external knowledge, and question in the user message.
You may inspect the read-only SQLite database with the execute_sql tool. Return
JSON only and use exactly one of these action forms:

Tool action:
{"analysis":"reasoning and evidence requirements","tool_calls":[{"name":"execute_sql","arguments":{"query":"SELECT ..."}}]}

Final action:
{"analysis":"final evidence verification","final":"SELECT ..."}

Rules:
- Generate one read-only SQLite query that returns exactly the requested data.
- Use every non-empty external-knowledge item.
- External-knowledge items are separated by semicolons. In the first or second
  turn, include one line per item in analysis using this exact prefix:
  Requirement of external knowledge N (raw item):
- In the final turn, include one line per item in analysis using this prefix:
  Verification of external knowledge N (raw item):
- Use execute_sql to inspect values or validate a draft. Tool output may be
  truncated, so never infer that omitted rows do not exist.
- Do not request a tool and submit a final query in the same action.
- Do not include Markdown fences around JSON or SQL.
"""


def build_messages(source_prompt: list[dict[str, str]]) -> list[dict[str, str]]:
    """Replace the artifact system prompt while preserving its task payload.

    ReViSQL parquet rows already contain a user message with the DDL, external
    knowledge, and natural-language question. Keeping that message avoids a
    second schema reconstruction path and makes the public artifact authoritative.
    """

    if not isinstance(source_prompt, list) or len(source_prompt) < 2:
        raise ValueError("A ReViSQL prompt must contain system and user messages.")
    user_messages = [
        {"role": item["role"], "content": item["content"]}
        for item in source_prompt
        if item.get("role") != "system"
    ]
    if not user_messages or user_messages[0]["role"] != "user":
        raise ValueError("A ReViSQL prompt must contain a user task message.")
    return [{"role": "system", "content": SYSTEM_PROMPT}, *user_messages]


def _as_dict(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"{name} must be an object.")
    return value


def load_rows(
    path: str | Path,
    database_root: str | Path,
    *,
    splits: Iterable[str] | None = None,
    shuffle_seed: int | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Return replayable AgentRL rows and resolve every database eagerly.

    Eager path validation prevents a long remote rollout from failing because
    one local database is absent. The absolute database path is trusted runner
    metadata: it is never rendered into the conversation or accepted from the
    model as a tool argument.
    """

    source = Path(path).expanduser().resolve()
    db_root = Path(database_root).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Dataset does not exist: {source}")
    if not db_root.is_dir():
        raise FileNotFoundError(f"Database root does not exist: {db_root}")
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("limit must be a positive integer or None.")

    selected_splits = None if splits is None else frozenset(splits)
    records = pq.read_table(source).to_pylist()
    rows: list[dict[str, Any]] = []
    seen_task_ids: set[str] = set()
    for record in records:
        split = str(record.get("data_source", "unknown"))
        if selected_splits is not None and split not in selected_splits:
            continue
        question_id = str(record["question_id"])
        db_id = str(record["db_id"])
        task_id = f"{split}:{question_id}"
        if task_id in seen_task_ids:
            raise ValueError(f"Duplicate task_id in {source}: {task_id}")
        seen_task_ids.add(task_id)

        reward_spec = _as_dict(record["reward_spec"], "reward_spec")
        gold_sql = reward_spec.get("ground_truth")
        if not isinstance(gold_sql, str) or not gold_sql.strip():
            raise ValueError(f"Task {task_id} has no gold SQL.")
        # Arcwise evaluation rows explicitly store ``method: null``. Treat a
        # missing, null, or empty method as the public grader's set default.
        grading_method = (
            reward_spec.get("method") or reward_spec.get("grading_method") or "set"
        )
        if not isinstance(grading_method, str) or not grading_method:
            raise ValueError(f"Task {task_id} has an invalid grading method.")

        database = db_root / db_id / f"{db_id}.sqlite"
        if not database.is_file():
            raise FileNotFoundError(
                f"Task {task_id} needs database {database}, but it is missing."
            )
        rows.append(
            {
                "task_id": task_id,
                "messages": build_messages(record["prompt"]),
                "question_id": question_id,
                "data_source": split,
                "db_id": db_id,
                "database_path": str(database.resolve()),
                "gold_sql": gold_sql.strip(),
                "grading_method": grading_method,
                "external_knowledge": str(record.get("external_knowledge") or ""),
            }
        )

    if shuffle_seed is not None:
        random.Random(shuffle_seed).shuffle(rows)
    if limit is not None:
        rows = rows[:limit]
    if not rows:
        requested = "all splits" if selected_splits is None else sorted(selected_splits)
        raise ValueError(f"No rows from {source} matched {requested}.")
    return rows


def task_index(rows: Iterable[dict[str, Any]]) -> dict[str, Path]:
    """Build the trusted task-to-database map consumed by the SQL tool."""

    result: dict[str, Path] = {}
    for row in rows:
        task_id = str(row["task_id"])
        path = Path(row["database_path"]).resolve()
        previous = result.setdefault(task_id, path)
        if previous != path:
            raise ValueError(f"Task {task_id} maps to multiple databases.")
    return result
