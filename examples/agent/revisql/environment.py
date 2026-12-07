"""Read-only SQLite execution, result grading, and AgentRL environment wiring."""

from __future__ import annotations

import json
import math
import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from triotune.agentrl import (
    ActionParseError,
    AgentAction,
    AgentConfig,
    AgentRolloutWorkflow,
    EpisodeRunner,
    FunctionTool,
    FunctionToolExecutor,
    JsonlEpisodeLogger,
    JsonObservationFormatter,
    PrefixCache,
    TokenAppendRenderer,
    ToolCall,
    current_execution_context,
)
from triotune.agentrl.rollout.trajectory import EpisodeTrajectoryBuilder

_READ_ONLY_PREFIX = re.compile(
    r"^\s*(SELECT|WITH|EXPLAIN\s+QUERY\s+PLAN)\b", re.IGNORECASE
)


@dataclass(frozen=True, slots=True)
class QueryResult:
    """A complete internal result or a bounded, model-visible observation."""

    rows: tuple[tuple[Any, ...], ...] = ()
    columns: tuple[str, ...] = ()
    error: str | None = None
    timed_out: bool = False

    @property
    def ok(self) -> bool:
        return self.error is None


class DatabaseCatalog:
    """Resolve trusted task identities to immutable SQLite files.

    Each call opens a fresh read-only connection. This is safe for concurrent
    AgentRL episodes and prevents a candidate query from mutating state seen by
    another candidate in the same reward group.
    """

    def __init__(
        self,
        task_databases: dict[str, Path],
        *,
        timeout_seconds: float = 30.0,
        observation_rows: int = 50,
        observation_cell_chars: int = 200,
    ) -> None:
        if not task_databases:
            raise ValueError("DatabaseCatalog requires at least one task.")
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be finite and positive.")
        if type(observation_rows) is not int or observation_rows < 1:
            raise ValueError("observation_rows must be a positive integer.")
        if type(observation_cell_chars) is not int or observation_cell_chars < 1:
            raise ValueError("observation_cell_chars must be a positive integer.")
        self._databases = {
            key: Path(value).resolve() for key, value in task_databases.items()
        }
        for task_id, path in self._databases.items():
            if not task_id or not path.is_file():
                raise FileNotFoundError(
                    f"Invalid database mapping: {task_id} -> {path}"
                )
        self.timeout_seconds = float(timeout_seconds)
        self.observation_rows = observation_rows
        self.observation_cell_chars = observation_cell_chars

    def path_for(self, task_id: str) -> Path:
        try:
            return self._databases[task_id]
        except KeyError as exc:
            raise KeyError(f"Unknown Text-to-SQL task: {task_id}") from exc

    @staticmethod
    def _validate_query(query: str) -> str:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a nonempty string.")
        value = query.strip()
        if not _READ_ONLY_PREFIX.match(value):
            raise ValueError("Only SELECT, WITH, or EXPLAIN QUERY PLAN is allowed.")
        return value

    def execute(self, task_id: str, query: str) -> QueryResult:
        """Execute one statement with SQLite query-only mode and a hard deadline."""

        try:
            statement = self._validate_query(query)
        except ValueError as exc:
            return QueryResult(error=str(exc))
        database = self.path_for(task_id)
        started = time.monotonic()
        connection = sqlite3.connect(
            f"file:{database}?mode=ro", uri=True, timeout=self.timeout_seconds
        )
        try:
            connection.execute("PRAGMA query_only=ON")
            connection.set_progress_handler(
                lambda: int(time.monotonic() - started > self.timeout_seconds),
                10_000,
            )
            cursor = connection.execute(statement)
            rows = tuple(tuple(value for value in row) for row in cursor.fetchall())
            columns = tuple(item[0] for item in (cursor.description or ()))
            return QueryResult(rows, columns)
        except sqlite3.Error as exc:
            timed_out = "interrupted" in str(exc).lower()
            message = (
                f"SQL query exceeded {self.timeout_seconds:g} seconds."
                if timed_out
                else f"SQLite error: {exc}"
            )
            return QueryResult(error=message, timed_out=timed_out)
        finally:
            connection.set_progress_handler(None, 0)
            connection.close()

    def execute_tool(self, query: str) -> dict[str, Any]:
        """Execute for the active episode and return a bounded JSON observation."""

        context = current_execution_context()
        if context is None or context.task_id is None:
            raise RuntimeError("execute_sql requires an active task identity.")
        result = self.execute(context.task_id, query)
        if not result.ok:
            return {"ok": False, "error": result.error, "timed_out": result.timed_out}
        visible = result.rows[: self.observation_rows]

        def shorten(value: Any) -> str | int | float | None:
            if (
                value is None
                or isinstance(value, (int, float))
                and math.isfinite(value)
            ):
                return value
            text = str(value)
            if len(text) > self.observation_cell_chars:
                return text[: self.observation_cell_chars] + "...(truncated)"
            return text

        return {
            "ok": True,
            "columns": list(result.columns),
            "rows": [[shorten(value) for value in row] for row in visible],
            "returned_rows": len(result.rows),
            "truncated": len(result.rows) > len(visible),
        }


class SQLActionParser:
    """Parse JSON actions that retain reasoning beside a tool call or final SQL.

    The generic strict parser intentionally accepts no auxiliary fields. This
    application-specific parser adds exactly one analysis string so the rule-
    based evidence reward can inspect model behavior without modifying AgentRL.
    """

    def parse(self, generation) -> AgentAction:
        text = generation.text.strip()
        try:
            payload = json.loads(text)
        except (TypeError, json.JSONDecodeError) as exc:
            raise ActionParseError("The action must be one JSON object.") from exc
        if not isinstance(payload, dict):
            raise ActionParseError("The action must be one JSON object.")
        analysis = payload.get("analysis")
        if not isinstance(analysis, str):
            raise ActionParseError("The action needs a string analysis field.")
        message = {"role": "assistant", "content": generation.text}

        if set(payload) == {"analysis", "final"}:
            final = payload["final"]
            if not isinstance(final, str) or not final.strip():
                raise ActionParseError("The final SQL must be a nonempty string.")
            return AgentAction(message, final_text=final.strip())
        if set(payload) != {"analysis", "tool_calls"}:
            raise ActionParseError(
                "Use analysis with either final or a nonempty tool_calls list."
            )
        raw_calls = payload["tool_calls"]
        if not isinstance(raw_calls, list) or not raw_calls:
            raise ActionParseError("tool_calls must be a nonempty list.")
        calls: list[ToolCall] = []
        for index, raw in enumerate(raw_calls):
            if not isinstance(raw, dict) or set(raw) != {"name", "arguments"}:
                raise ActionParseError("Every tool call needs name and arguments.")
            if not isinstance(raw["name"], str) or not isinstance(
                raw["arguments"], dict
            ):
                raise ActionParseError(
                    "Tool name must be text and arguments an object."
                )
            calls.append(ToolCall(str(index), raw["name"], raw["arguments"]))
        return AgentAction(message, tuple(calls))


def sql_tools(catalog: DatabaseCatalog) -> FunctionToolExecutor:
    """Expose one retry-safe read-only tool; task identity stays runner-owned."""

    return FunctionToolExecutor(
        [
            FunctionTool(
                name="execute_sql",
                description="Execute one read-only SQLite query for the current task.",
                parameters={
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                    "additionalProperties": False,
                },
                function=catalog.execute_tool,
                retry_safe=True,
            )
        ]
    )


def build_workflow(config: AgentConfig, tokenizer, catalog, scorer):
    """Build a workflow only from public runtime and trajectory interfaces."""

    cache = PrefixCache(config.prefix_cache_size) if config.prefix_cache_size else None
    logger = JsonlEpisodeLogger(config.log_path) if config.log_path else None
    renderer = TokenAppendRenderer(
        tokenizer,
        advertise_tools=config.advertise_tools,
        prefix_cache=cache,
        **config.template_kwargs,
    )
    runner = EpisodeRunner(
        parser=SQLActionParser(),
        renderer=renderer,
        tools=sql_tools(catalog),
        scorer=scorer,
        observations=JsonObservationFormatter(),
        limits=config.limits,
        retry=config.retry,
        prompt_key=config.prompt_key,
        trajectory_builder=EpisodeTrajectoryBuilder(mode=config.export_mode),
    )
    return AgentRolloutWorkflow(
        runner,
        max_concurrency=config.max_concurrency,
        logger=logger,
        min_usable_group_size=config.min_usable_group_size,
        shared_prefix_policy=config.shared_prefix_policy,
    )
