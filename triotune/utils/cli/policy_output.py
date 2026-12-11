"""Persist standalone predictions and commit terminal run status."""

from __future__ import annotations

import asyncio
import json
import sys
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
from pathlib import Path

import yaml

from ..artifacts import _redact, write_json_atomic
from ..exception_compat import add_exception_note


def _now():
    return datetime.now(timezone.utc).isoformat()


class PolicyOutput:
    """Track streamed records and write aggregate metrics after a successful run."""

    def __init__(self, config, rendered, *, output=None, evaluate=False):
        self.config = config
        self.rendered = rendered
        self.evaluate = evaluate
        self.destination = None
        self.paths = {}
        if config.output_dir is not None:
            directory = Path(config.output_dir).expanduser()
            self.destination = directory / "predictions.jsonl"
            self.paths = {name: directory / f"{name}.json" for name in ("config", "run", "metrics")}
        elif output is not None and output != "-":
            self.destination = Path(output).expanduser()
            self.paths = {
                name: self.destination.with_name(f"{self.destination.name}.{name}.json")
                for name in ("config", "run")
            }
        self.meta = {
            "status": "running", "completed": 0, "attempted": 0, "failed": 0,
            "started_at": _now(), "task_type": config.task_type,
            "model": vars(config.model), "evaluation": evaluate,
            "sampling": vars(config.sampling),
            "seed": config.sampling.seed,
        }
        self.metrics = None
        self.position = None

    def _sanitize(self, record, *, path=(), protected=()):
        if isinstance(record, dict):
            return {
                key: self._sanitize(value, path=(*path, key), protected=protected)
                for key, value in record.items()
                if (not path and key in protected)
                or (key not in self.config.omit_fields
                    and ".".join((*path, str(key))) not in self.config.omit_fields)
            }
        if isinstance(record, (list, tuple)):
            return [self._sanitize(item, path=path, protected=protected) for item in record]
        return record

    def prediction(self, record, *, failed=False):
        """Write one JSONL record and advance counters only after flushing it."""
        self.meta["attempted"] += 1
        clean = self._sanitize(_redact(record), protected=("id", "task_id", "status"))
        line = json.dumps(clean, ensure_ascii=False, allow_nan=False)
        self._stream.write(line + "\n")
        self._stream.flush()
        self.meta["failed" if failed else "completed"] += 1

    def _status(self):
        payload = self._sanitize(_redact(self.meta), protected=("status",))
        if self.paths:
            write_json_atomic(self.paths["run"], payload)
        else:
            print(json.dumps(payload, ensure_ascii=False, allow_nan=False), file=sys.stderr)

    @contextmanager
    def open(self):
        """Reserve a fresh prediction destination and commit one terminal status."""
        if self.destination is None:
            stream = nullcontext(sys.stdout)
        else:
            self.destination.parent.mkdir(parents=True, exist_ok=True)
            if any(path.exists() or path.is_symlink() for path in self.paths.values()):
                raise FileExistsError(f"Run artifacts already exist alongside {self.destination}.")
            stream = self.destination.open("x", encoding="utf-8")
        published_metrics = False
        try:
            with stream as self._stream:
                if self.paths:
                    payload = self._sanitize(_redact(yaml.safe_load(self.rendered)))
                    write_json_atomic(self.paths["config"], payload)
                yield self
            status = "completed_with_errors" if self.meta["failed"] else "completed"
            self.meta.update(status=status, finished_at=_now())
            if self.evaluate and self.metrics is not None:
                metrics = dict(self.metrics)
                metrics.update(
                    status=status,
                    completed=self.meta["completed"],
                    failed=self.meta["failed"],
                )
                write_json_atomic(self.paths["metrics"], metrics)
                published_metrics = True
            self._status()
        except BaseException as error:
            cancelled = isinstance(error, (KeyboardInterrupt, asyncio.CancelledError))
            self.meta.update(
                status="interrupted" if cancelled else "failed", finished_at=_now(),
                error=str(error) or type(error).__name__, failed_at=self.position,
                failed=max(self.meta["failed"], self.meta["attempted"] - self.meta["completed"], 1),
            )
            try:
                if published_metrics:
                    self.paths["metrics"].unlink()
                self._status()
            except BaseException as cleanup_error:
                add_exception_note(error, f"Could not persist run failure status: {cleanup_error}")
            if self.position is not None:
                add_exception_note(error, f"Input {self.position}; {self.meta['completed']} successful records written.")
            raise
