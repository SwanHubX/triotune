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


def _failure_status(error):
    return "interrupted" if isinstance(error, (KeyboardInterrupt, asyncio.CancelledError)) else "failed"


def _error_type(error):
    return type(error.__cause__).__name__ if error.__cause__ is not None else type(error).__name__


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
        self.failure_persisted = False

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

    def summary(self, *, relative_to=None):
        """Return committed output paths and counters for the evaluation result."""
        paths = {"predictions": self.destination, **self.paths}
        return {
            key: self.meta[key] for key in ("status", "attempted", "completed", "failed")
        } | {
            "paths": {
                name: str(path.relative_to(relative_to) if relative_to is not None else path)
                for name, path in paths.items() if path is not None and path.is_file()
            }
        }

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
                metrics = self._sanitize(_redact(dict(self.metrics)), protected=("status",))
                metrics.update(
                    status=status,
                    completed=self.meta["completed"],
                    failed=self.meta["failed"],
                )
                write_json_atomic(self.paths["metrics"], metrics)
                published_metrics = True
                self.metrics = metrics
            self._status()
        except BaseException as error:
            self.meta.update(
                status=_failure_status(error), finished_at=_now(),
                error=_error_type(error), failed_at=self.position,
                failed=max(self.meta["failed"], self.meta["attempted"] - self.meta["completed"], 1),
            )
            try:
                if published_metrics:
                    self.paths["metrics"].unlink()
                self._status()
                self.failure_persisted = True
            except BaseException as cleanup_error:
                add_exception_note(error, f"Could not persist run failure status: {cleanup_error}")
            if self.position is not None:
                add_exception_note(error, f"Input {self.position}; {self.meta['completed']} successful records written.")
            raise


class SuiteOutput:
    """Reserve a directory and index completed and partial evaluation artifacts."""

    def __init__(self, root, config, items, rendered):
        self.root = root
        self.writer = PolicyOutput(config, rendered, evaluate=True)
        self.results = {item.name: {"status": "not_started"} for item in items}
        self.metrics = {}
        self.run = {
            "schema_version": 1,
            "status": "running",
            "started_at": _now(),
            "benchmark": list(self.results),
            "results": self.results,
            "progress": {
                "completed_benchmarks": 0,
                "total_benchmarks": len(items),
                "current_benchmark": None,
            },
        }

    def _write_run(self):
        write_json_atomic(
            self.root / "run.json",
            self.writer._sanitize(_redact(self.run), protected=("status",)),
        )

    @contextmanager
    def open(self):
        try:
            self.root.mkdir(parents=True, exist_ok=False)
        except FileExistsError as error:
            raise FileExistsError(
                f"Evaluation directory {self.root} already exists. Choose a fresh --output-dir."
            ) from error
        metrics_path = self.root / "metrics.json"
        published_metrics = False
        try:
            write_json_atomic(
                self.root / "config.json", self.writer._sanitize(_redact(yaml.safe_load(self.writer.rendered))),
            )
            self._write_run()
            yield
            if len(self.metrics) == len(self.results):
                status = "completed"
            else:
                status = "completed_with_errors" if self.metrics else "failed"
            if self.metrics:
                payload = {
                    "schema_version": 1, "status": status, "benchmark": list(self.results),
                    "metrics": self.metrics, "results": self.results,
                }
                write_json_atomic(metrics_path, self.writer._sanitize(_redact(payload), protected=("status",)))
                published_metrics = True
            self.run.update(status=status, finished_at=_now())
            self._write_run()
        except BaseException as error:
            self.run["progress"]["current_benchmark"] = None
            self.run.update(
                status=_failure_status(error), finished_at=_now(), error=_error_type(error),
            )
            try:
                if published_metrics:
                    metrics_path.unlink()
                self._write_run()
            except BaseException as cleanup_error:
                add_exception_note(error, f"Could not persist evaluation status: {cleanup_error}")
            raise

    @contextmanager
    def item(self, item, *, recoverable=()):
        writer = PolicyOutput(item.config, item.rendered, evaluate=True)
        self.run["progress"]["current_benchmark"] = item.name
        self._write_run()
        try:
            with writer.open():
                yield writer
        except BaseException as error:
            self.results[item.name] = writer.summary(relative_to=self.root) | {
                "status": _failure_status(error), "error": _error_type(error),
            }
            self.run["progress"]["completed_benchmarks"] += 1
            self.run["progress"]["current_benchmark"] = None
            if not isinstance(error, recoverable) or not writer.failure_persisted:
                raise
            self._write_run()
        else:
            self.results[item.name] = writer.summary(relative_to=self.root)
            self.metrics[item.name] = writer.metrics
            self.run["progress"]["completed_benchmarks"] += 1
            self.run["progress"]["current_benchmark"] = None
            self._write_run()
