"""Isolated optional adapter for bounded VeriEQL SQL equivalence checks."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import sqlite3
import sys
from functools import cache
from pathlib import Path
from typing import Protocol


class SQLVerifier(Protocol):
    """Return True, False, or None when equivalence is unknown."""

    async def equivalent(
        self, database: Path, predicted_sql: str, gold_sql: str
    ) -> bool | None: ...


class UnknownVerifier:
    """Disable formal shaping while preserving the scorer interface."""

    async def equivalent(
        self, database: Path, predicted_sql: str, gold_sql: str
    ) -> bool | None:
        return None


_TYPE_GROUPS = (
    (("INT", "BOOL"), "INT"),
    (("REAL", "FLOAT", "DOUBLE", "NUMERIC", "DECIMAL", "NUMBER"), "INT"),
    (("DATE", "TIME", "YEAR"), "VARCHAR"),
    (("CHAR", "TEXT", "CLOB", "STRING", "VARCHAR", "BLOB", "BINARY"), "VARCHAR"),
)


def _verieql_type(sqlite_type: str) -> str:
    value = (sqlite_type or "").upper().strip()
    for keywords, result in _TYPE_GROUPS:
        if any(keyword in value for keyword in keywords):
            return result
    return "VARCHAR"


@cache
def extract_schema(database: str) -> dict[str, dict[str, str]]:
    """Extract the compact type map expected by VeriEQL from SQLite metadata."""

    schema: dict[str, dict[str, str]] = {}
    connection = sqlite3.connect(f"file:{Path(database).resolve()}?mode=ro", uri=True)
    try:
        tables = connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
        ).fetchall()
        for (table,) in tables:
            escaped = str(table).replace("'", "''")
            columns = connection.execute(f"PRAGMA table_info('{escaped}')").fetchall()
            typed = {str(row[1]): _verieql_type(str(row[2])) for row in columns}
            if typed:
                schema[str(table)] = typed
    finally:
        connection.close()
    return schema


class VeriEQLVerifier:
    """Run each solver request in a killable subprocess.

    Solver state is intentionally not shared across concurrent episodes. A
    timeout or unsupported SQL feature returns unknown, matching the blog's
    conservative policy: only a definite non-equivalence receives a penalty.
    """

    def __init__(self, *, timeout_seconds: float = 30.0, bound_size: int = 2) -> None:
        if timeout_seconds <= 0 or bound_size < 1:
            raise ValueError("VeriEQL timeout and bound_size must be positive.")
        self.timeout_seconds = float(timeout_seconds)
        self.bound_size = int(bound_size)
        self.worker = Path(__file__).with_name("verieql_worker.py")

    @staticmethod
    def available() -> bool:
        """Detect an importable checkout or an explicit source directory."""

        override = os.environ.get("VERIEQL_PATH")
        return importlib.util.find_spec("environment") is not None or bool(
            override and Path(override, "environment.py").is_file()
        )

    def require_available(self) -> None:
        if not self.available():
            raise RuntimeError(
                "VeriEQL is enabled but its environment module is unavailable. "
                "Install the optional verifier before live training."
            )

    async def equivalent(
        self, database: Path, predicted_sql: str, gold_sql: str
    ) -> bool | None:
        payload = json.dumps(
            {
                "schema": extract_schema(str(database.resolve())),
                "predicted_sql": predicted_sql,
                "gold_sql": gold_sql,
                "bound_size": self.bound_size,
            },
            ensure_ascii=False,
        ).encode()
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            str(self.worker),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, _ = await asyncio.wait_for(
                process.communicate(payload), timeout=self.timeout_seconds
            )
        except asyncio.TimeoutError:
            process.kill()
            await process.wait()
            return None
        try:
            response = json.loads(stdout.decode())
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None
        result = response.get("result")
        return result if isinstance(result, bool) else None
