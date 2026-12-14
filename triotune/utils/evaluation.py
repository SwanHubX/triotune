"""Public standalone evaluation API for base models and exported samplers."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .cli.eval_config import render_evaluation, resolve_evaluation
from .cli.policy_config import normalize_policy_settings, reject_training_resume

__all__ = ["EvalRequest", "EvaluationResult", "evaluate", "evaluate_async"]


@dataclass(frozen=True)
class EvalRequest:
    """An evaluation request with the same fields as the eval YAML file."""

    _settings: dict

    @classmethod
    def from_dict(cls, settings: Mapping[str, Any]) -> EvalRequest:
        if not isinstance(settings, Mapping):
            raise TypeError("Evaluation settings must be a mapping.")
        copied = deepcopy(dict(settings))
        normalize_policy_settings(copied)
        reject_training_resume(copied)
        return cls(copied)


@dataclass(frozen=True)
class EvaluationResult:
    """Evaluation status, artifact locations and metrics keyed by benchmark."""

    status: str
    output_dir: Path
    results: dict[str, dict]
    metrics: dict[str, dict]


async def _evaluate_items(items) -> EvaluationResult:
    from .cli.policy_run import run_evaluation

    status, results, metrics = await run_evaluation(items, render_evaluation(items))
    directory = Path(items[0].config.output_dir).expanduser()
    return EvaluationResult(status, directory.parent if len(items) > 1 else directory, results, metrics)


def _require_sync_context():
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return
    raise RuntimeError("Use await evaluate_async() inside an active event loop.")


def _evaluate(items) -> EvaluationResult:
    _require_sync_context()
    return asyncio.run(_evaluate_items(items))


def evaluate(request: EvalRequest) -> EvaluationResult:
    """Validate and score the requested benchmarks synchronously."""
    _require_sync_context()
    return asyncio.run(evaluate_async(request))


async def evaluate_async(request: EvalRequest) -> EvaluationResult:
    """Validate and score the requested benchmarks in the current event loop."""
    if not isinstance(request, EvalRequest):
        raise TypeError("Evaluation requires an EvalRequest.")
    return await _evaluate_items(resolve_evaluation(request._settings))
