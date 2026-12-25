"""Cross-cutting metric collection and experiment reporting.

Trainers remain responsible for computing metrics with the correct algorithmic
meaning. ``MetricsAPI`` owns only the shared transport concerns: validating
numeric values, applying stable chart names, averaging sparse metric windows,
writing portable JSONL history, publishing at a configured step interval, and
closing the reporting run.
"""

from __future__ import annotations

import copy
import json
import math
import time
import warnings
from collections.abc import Callable, Mapping
from dataclasses import asdict
from datetime import datetime, timezone
from numbers import Real
from pathlib import Path
from typing import Any
from uuid import uuid4

import swanlab

MetricFilter = Callable[[str], bool]
_UNSET = object()


_COMMON_NAMES = {
    "optim/lr": "train/learning_rate",
    "optim/grad_norm": "train/grad_norm",
    "grad_norm": "train/grad_norm",
    "gradient_norm": "train/grad_norm",
    "data/tokens": "train/tokens",
    "data/total_tokens": "train/total_tokens",
    "data/total_pairs": "train/total_pairs",
    "token_count": "train/backend_token_count",
}

_TENSORBOARD_HPARAM_PATHS = (
    ("training.batch_size", ("training", "batch_size")),
    ("training.max_steps", ("training", "max_steps")),
    ("training.epochs", ("training", "epochs")),
    ("training.seed", ("training", "seed")),
    ("optimizer.learning_rate", ("optimizer", "learning_rate")),
    ("optimizer.beta1", ("optimizer", "beta1")),
    ("optimizer.beta2", ("optimizer", "beta2")),
    ("optimizer.weight_decay", ("optimizer", "weight_decay")),
    ("data.max_length", ("data", "max_length")),
    ("execution.max_in_flight", ("execution", "max_in_flight")),
    ("reporting.logging_steps", ("reporting", "logging_steps")),
    ("reporting.record_histograms", ("reporting", "record_histograms")),
)

_TENSORBOARD_FINAL_METRICS = (
    "train/loss",
    "train/epoch",
    "train/perplexity",
    "train/learning_rate",
    "train/token_accuracy",
    "eval/loss",
    "eval/perplexity",
)


def metric_name(name: str) -> str:
    """Return a stable chart name without knowing the reporting backend.

    Algorithms should emit meaningful namespaces such as ``reward/``,
    ``policy/``, ``distill/`` or ``eval/``. This function only normalizes SDK
    and optimizer spellings that are shared by every trainer.
    """

    name = str(name)
    if name in _COMMON_NAMES:
        return _COMMON_NAMES[name]
    if name.startswith(("trainer/", "scalar/")):
        return "train/" + name.partition("/")[2]
    if "/" not in name:
        return "train/" + name
    return name


def normalize_metrics(
    metrics: Mapping[str, Any],
    *,
    exclude: MetricFilter | None = None,
) -> dict[str, float]:
    """Copy finite real scalars into their reporting namespace.

    Boolean values are rejected even though ``bool`` is an ``int`` subclass.
    Non-numeric and non-finite backend metadata is ignored instead of being
    sent to a reporting backend as an invalid scalar series.
    """

    normalized: dict[str, float] = {}
    for raw_name, value in metrics.items():
        name = str(raw_name)
        if exclude is not None and exclude(name):
            continue
        if not isinstance(value, Real) or isinstance(value, bool):
            continue
        number = float(value)
        if math.isfinite(number):
            normalized[metric_name(name)] = number
    return normalized


def accumulate_metrics(
    window: dict[str, tuple[float, float]],
    metrics: Mapping[str, float],
    weights: Mapping[str, float] | None = None,
) -> None:
    """Accumulate sparse metrics with an independent observation weight."""

    for name, value in metrics.items():
        weight = 1.0 if weights is None else float(weights.get(name, 1.0))
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError("Metric weights must be finite and positive.")
        total, count = window.get(name, (0.0, 0))
        window[name] = (total + value * weight, count + weight)


def averaged_metrics(
    window: Mapping[str, tuple[float, float]],
) -> dict[str, float]:
    """Return one mean for every metric currently present in the window."""

    return {name: total / count for name, (total, count) in window.items()}


def _mean_for_std(name: str) -> str | None:
    """Return the companion mean series for a reported standard deviation."""

    if name.endswith("/std"):
        return name[:-4] + "/mean"
    if name.endswith("_std"):
        stem = name[:-4]
        if stem.endswith("_sampled"):
            return stem
        if stem in {"policy/ratio", "critic/value", "critic/return"}:
            return stem if stem == "policy/ratio" else stem + "_mean"
        return stem + "_mean"
    return None


def _text_markdown(data: Any, caption: Any = None) -> str:
    """Render one or more text samples as readable TensorBoard Markdown."""

    values = list(data) if isinstance(data, (list, tuple)) else [data]
    if isinstance(caption, (list, tuple)):
        captions = list(caption)
    else:
        captions = [caption] * len(values)
    sections = []
    for index, value in enumerate(values):
        heading = captions[index] if index < len(captions) else None
        prefix = f"### {heading}\n\n" if heading is not None else ""
        sections.append(prefix + str(value))
    return "\n\n---\n\n".join(sections)


def _nested_config_value(config: Mapping[str, Any], path: tuple[str, ...]) -> Any:
    """Read a nested configuration value without reflecting over arbitrary data."""

    value: Any = config
    for part in path:
        if not isinstance(value, Mapping) or part not in value:
            return None
        value = value[part]
    return value


def _tensorboard_hparams(
    config: Mapping[str, Any],
) -> dict[str, bool | str | float | int]:
    """Select a safe, stable hyperparameter subset for TensorBoard."""

    model = config.get("model")
    hparams: dict[str, bool | str | float | int] = {}
    model_name = (
        model
        if isinstance(model, str)
        else _nested_config_value(config, ("model", "name"))
    )
    lora_rank = config.get(
        "lora_rank",
        _nested_config_value(config, ("model", "lora_rank")),
    )
    for name, value in (("model.name", model_name), ("model.lora_rank", lora_rank)):
        if isinstance(value, (bool, str, int, float)):
            hparams[name] = value
    for name, path in _TENSORBOARD_HPARAM_PATHS:
        value = _nested_config_value(config, path)
        if isinstance(value, (bool, str, int, float)):
            hparams[name] = value
    return hparams


def _resolve_logging_steps(
    logging_steps: Any = _UNSET,
    logging_step: Any = _UNSET,
) -> int:
    """Resolve the canonical cadence while accepting one deprecated spelling."""

    if logging_steps is not _UNSET and logging_step is not _UNSET:
        raise ValueError("logging_step and logging_steps cannot both be set.")
    if logging_step is not _UNSET:
        warnings.warn(
            "logging_step is deprecated; use logging_steps.",
            DeprecationWarning,
            stacklevel=3,
        )
        logging_steps = logging_step
    value = 1 if logging_steps is _UNSET else logging_steps
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("logging_steps must be a positive integer.")
    return value


class _TensorBoardRun:
    """Adapt a TensorBoard summary writer to the shared metrics run API."""

    def __init__(
        self,
        *,
        name: str,
        log_dir: str | None,
        config: Mapping[str, Any],
        purge_step: int | None = None,
    ) -> None:
        try:
            from tensorboardX import SummaryWriter
        except ImportError as error:
            raise RuntimeError(
                "TensorBoard reporting requires the 'tensorboard' extra: "
                "pip install 'triotune[tensorboard]'"
            ) from error

        safe_name = "".join(
            character if character.isalnum() or character in "-._" else "-"
            for character in name
        ).strip("-.") or "triotune"
        root = Path(log_dir or "runs").expanduser().resolve()
        self.log_dir = str(root / safe_name)
        event_dir = Path(self.log_dir)
        existing_events = event_dir.is_dir() and any(
            event_dir.glob("events.out.tfevents.*")
        )
        effective_purge_step = purge_step if existing_events else None
        session_id = f"{time.time_ns():020d}-{uuid4().hex[:8]}"
        self._writer = SummaryWriter(
            logdir=self.log_dir,
            purge_step=effective_purge_step,
            filename_suffix=f".{session_id}",
        )
        self._hparams_name = f"hparams-{session_id}"
        self._last_step = 0
        self._latest: dict[str, float] = {}
        self._hparams = _tensorboard_hparams(config)
        payload = json.dumps(
            config,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            default=str,
        )
        self._writer.add_text("run/config", f"```json\n{payload}\n```", 0)

    def log(self, data: Mapping[str, Any], *, step: int) -> None:
        """Write scalar metrics at one global step."""

        self._last_step = int(step)
        for name, value in data.items():
            self._writer.add_scalar(str(name), value, self._last_step)
            if isinstance(value, Real) and not isinstance(value, bool):
                number = float(value)
                if math.isfinite(number):
                    self._latest[str(name)] = number

    def log_text(
        self,
        *,
        key: str,
        data: Any,
        step: int,
        caption: Any = None,
    ) -> None:
        """Write text samples after converting captions to Markdown headings."""

        self._last_step = int(step)
        self._writer.add_text(
            key,
            _text_markdown(data, caption),
            self._last_step,
        )

    def log_histogram(self, *, key: str, values: list[float], step: int) -> None:
        """Write one finite local value distribution at a completed step."""

        self._last_step = int(step)
        self._writer.add_histogram(key, values, global_step=self._last_step)

    def finish(self, *, state: str = "success", error: str | None = None) -> None:
        """Persist final status and close the event writer."""

        try:
            self._writer.add_text("run/status", state, self._last_step)
            if error is not None:
                self._writer.add_text("run/error", error, self._last_step)
            final_metrics = {
                name: self._latest[name]
                for name in _TENSORBOARD_FINAL_METRICS
                if name in self._latest
            }
            final_metrics.update(
                {
                    "hparams/final_step": float(self._last_step),
                    "hparams/success": float(state == "success"),
                }
            )
            self._writer.add_hparams(
                self._hparams,
                final_metrics,
                name=self._hparams_name,
                global_step=self._last_step,
            )
            self._writer.flush()
        finally:
            self._writer.close()


class _WandbRun:
    """Adapt a W&B run to the shared metrics run API."""

    def __init__(self, wandb_module: Any, run: Any) -> None:
        self._wandb = wandb_module
        self._run = run

    def log(self, data: Mapping[str, Any], *, step: int) -> None:
        self._run.log(dict(data), step=int(step))

    def log_text(
        self, *, key: str, data: Any, step: int, caption: Any = None
    ) -> None:
        values = list(data) if isinstance(data, (list, tuple)) else [data]
        captions = (
            list(caption)
            if isinstance(caption, (list, tuple))
            else [caption] * len(values)
        )
        table = self._wandb.Table(columns=["caption", "text"])
        for index, value in enumerate(values):
            heading = captions[index] if index < len(captions) else None
            table.add_data("" if heading is None else str(heading), str(value))
        self._run.log({key: table}, step=int(step))

    def log_histogram(self, *, key: str, values: list[float], step: int) -> None:
        self._run.log({key: self._wandb.Histogram(values)}, step=int(step))

    def finish(self, *, state: str = "success", error: str | None = None) -> None:
        self._run.summary["run/status"] = state
        if error is not None:
            self._run.summary["run/error"] = error
        self._run.finish(exit_code=0 if state == "success" else 1)


def start_run(
    args: Any,
    *,
    default_name: str,
    metadata: Mapping[str, Any],
    log_dir: str | None | object = _UNSET,
    purge_step: int | None = None,
) -> Any:
    """Initialize the reporting backend selected by trainer configuration."""

    if args.report_to is None:
        return None

    def public(value: Any) -> Any:
        if isinstance(value, Mapping):
            return {
                str(key): public(item)
                for key, item in value.items()
                if not str(key).startswith("_")
            }
        if isinstance(value, list):
            return [public(item) for item in value]
        return value

    effective_config = public(asdict(args))
    if isinstance(effective_config.get("data"), Mapping):
        effective_config.pop("train_dataset", None)
        effective_config.pop("valid_dataset", None)
    if log_dir is not _UNSET:
        reporting = effective_config.get("reporting")
        if isinstance(reporting, dict):
            reporting["log_dir"] = log_dir
    selected_log_dir = args.log_dir if log_dir is _UNSET else log_dir
    name = args.run_name or default_name
    config = {
        **effective_config,
        # Runtime metadata describes the concrete client actually created by
        # the trainer and therefore overrides optional experiment fields that
        # may be omitted for legacy constructor-based configurations.
        **metadata,
    }
    if args.report_to == "tensorboard":
        return _TensorBoardRun(
            name=name,
            log_dir=selected_log_dir,
            config=config,
            purge_step=purge_step,
        )
    if args.report_to == "wandb":
        try:
            import wandb
        except ImportError as error:
            raise RuntimeError(
                "W&B reporting requires the 'wandb' extra: "
                "pip install 'triotune[wandb]'"
            ) from error
        run = wandb.init(
            project=args.project,
            entity=args.workspace,
            tags=args.tags,
            name=name,
            dir=selected_log_dir,
            config=config,
        )
        return _WandbRun(wandb, run)
    return swanlab.init(
        project=args.project,
        workspace=args.workspace,
        tags=args.tags,
        name=name,
        log_dir=selected_log_dir,
        config=config,
    )


def finish_run(run: Any, *, state: str, error: str | None = None) -> None:
    """Finish an enabled run."""

    if run is not None:
        run.finish(state=state, error=error)


class MetricsAPI:
    """Collect arbitrary trainer metrics and publish them through one API."""

    def __init__(
        self,
        run: Any = None,
        *,
        logging_steps: Any = _UNSET,
        log_dir: str | None = None,
        logging_step: Any = _UNSET,
    ) -> None:
        self._run = run
        self._logging_steps = _resolve_logging_steps(logging_steps, logging_step)
        self._window: dict[str, tuple[float, float]] = {}
        self._histogram_window: dict[str, list[float]] = {}
        self._second_moments: dict[str, tuple[float, float]] = {}
        self._extrema: dict[str, float] = {}
        self._latest: dict[str, float] = {}
        self._last_step = 0
        self._history_path: Path | None = None
        self._history_closed = False
        self._deferred_start: tuple[Any, str, dict[str, Any]] | None = None
        if log_dir is not None:
            root = Path(log_dir).expanduser().resolve()
            root.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            self._history_path = root / f"metrics-{stamp}-{uuid4().hex[:8]}.jsonl"

    @classmethod
    def from_config(
        cls,
        args: Any,
        *,
        default_name: str,
        metadata: Mapping[str, Any],
        logging_steps: Any = _UNSET,
        defer_start: bool = False,
        purge_step: int | None = None,
        logging_step: Any = _UNSET,
    ) -> MetricsAPI:
        """Create a reporter immediately or defer all output until training.

        Deferred construction is used by trainers so inspecting a tokenizer or
        validating configuration cannot create local directories or reporting
        runs. Standalone MetricsAPI callers retain eager behavior by default.
        """

        if logging_steps is _UNSET and logging_step is _UNSET:
            logging_steps = args.logging_steps
        cadence = _resolve_logging_steps(logging_steps, logging_step)
        if defer_start:
            api = cls(logging_steps=cadence)
            api._deferred_start = (args, default_name, dict(metadata))
            return api

        api = cls(
            start_run(
                args,
                default_name=default_name,
                metadata=metadata,
                purge_step=purge_step,
            ),
            logging_steps=cadence,
            log_dir=args.log_dir,
        )
        api._write_history(
            "run",
            step=0,
            data={
                "name": args.run_name or default_name,
                "report_to": args.report_to,
                **dict(metadata),
            },
        )
        return api

    def start(
        self,
        *,
        log_dir: str | None | object = _UNSET,
        purge_step: int | None = None,
    ) -> None:
        """Activate a deferred reporting backend and JSONL history once."""

        if self._deferred_start is None:
            return
        args, default_name, metadata = self._deferred_start
        self._deferred_start = None
        self._run = start_run(
            args,
            default_name=default_name,
            metadata=metadata,
            log_dir=log_dir,
            purge_step=purge_step,
        )
        selected_log_dir = args.log_dir if log_dir is _UNSET else log_dir
        if selected_log_dir is not None:
            root = Path(selected_log_dir).expanduser().resolve()
            root.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            self._history_path = root / f"metrics-{stamp}-{uuid4().hex[:8]}.jsonl"
        self._write_history(
            "run",
            step=0,
            data={
                "name": args.run_name or default_name,
                "report_to": args.report_to,
                **metadata,
            },
        )

    @property
    def enabled(self) -> bool:
        """Return whether this instance owns an active reporting run."""

        return self._run is not None

    @property
    def history_path(self) -> str | None:
        """Return the local metric history path when ``log_dir`` is configured."""

        return str(self._history_path) if self._history_path is not None else None

    def _write_history(
        self,
        event: str,
        *,
        step: int,
        data: Mapping[str, Any] | None = None,
    ) -> None:
        """Append one durable JSONL event when ``log_dir`` is configured."""

        if self._history_path is None or self._history_closed:
            return
        payload = {
            "event": event,
            "step": int(step),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        if data:
            payload.update(data)
        with self._history_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(payload, ensure_ascii=False, allow_nan=False))
            stream.write("\n")

    def record(
        self,
        metrics: Mapping[str, Any],
        *,
        step: int,
        weights: Mapping[str, float] | None = None,
        exclude: MetricFilter | None = None,
        histograms: Mapping[str, Any] | None = None,
    ) -> dict[str, float]:
        """Add one training step and flush when its interval is complete."""

        payload = normalize_metrics(metrics, exclude=exclude)
        self._last_step = step
        self._latest.update(payload)
        self._write_history("metrics", step=step, data={"metrics": payload})
        if self._run is None:
            return payload
        normalized_weights = (
            None
            if weights is None
            else {metric_name(name): float(value) for name, value in weights.items()}
        )
        accumulate_metrics(self._window, payload, normalized_weights)
        if histograms is not None and callable(
            getattr(self._run, "log_histogram", None)
        ):
            for raw_name, values in histograms.items():
                name = metric_name(str(raw_name))
                finite_values = [
                    float(value)
                    for value in values
                    if isinstance(value, Real)
                    and not isinstance(value, bool)
                    and math.isfinite(float(value))
                ]
                if finite_values:
                    self._histogram_window.setdefault(name, []).extend(finite_values)
        for name, value in payload.items():
            if name.endswith(("/min", "_min")):
                self._extrema[name] = min(self._extrema.get(name, value), value)
            elif name.endswith(("/max", "_max")):
                self._extrema[name] = max(self._extrema.get(name, value), value)
        for name, std in payload.items():
            mean_name = _mean_for_std(name)
            if mean_name is None or mean_name not in payload:
                continue
            weight = (
                1.0
                if normalized_weights is None
                else normalized_weights.get(name, 1.0)
            )
            total, count = self._second_moments.get(name, (0.0, 0.0))
            self._second_moments[name] = (
                total + weight * (std**2 + payload[mean_name] ** 2),
                count + weight,
            )
        if step % self._logging_steps == 0:
            self.flush(step=step)
        return payload

    def publish(
        self,
        metrics: Mapping[str, Any],
        *,
        step: int,
        exclude: MetricFilter | None = None,
    ) -> dict[str, float]:
        """Publish evaluation or summary metrics without window averaging."""

        payload = normalize_metrics(metrics, exclude=exclude)
        self._last_step = step
        self._latest.update(payload)
        self._write_history("metrics", step=step, data={"metrics": payload})
        if self._run is not None and payload:
            self._run.log(
                {**payload, "train/step": float(step)},
                step=step,
            )
        return payload

    def flush(self, *, step: int) -> dict[str, float]:
        """Publish and clear the current training metric window."""

        payload = averaged_metrics(self._window)
        self._window.clear()
        payload.update(self._extrema)
        self._extrema.clear()
        for name, (second_sum, count) in self._second_moments.items():
            mean_name = _mean_for_std(name)
            if mean_name in payload:
                payload[name] = math.sqrt(
                    max(0.0, second_sum / count - payload[mean_name] ** 2)
                )
        self._second_moments.clear()
        if "train/loss" in payload and "train/perplexity" in payload:
            payload["train/perplexity"] = math.exp(
                min(700.0, payload["train/loss"])
            )
        if self._run is not None and payload:
            self._run.log(
                {**payload, "train/step": float(step)},
                step=step,
            )
        publish_histogram = (
            None
            if self._run is None
            else getattr(self._run, "log_histogram", None)
        )
        if callable(publish_histogram):
            for key, values in self._histogram_window.items():
                if values:
                    publish_histogram(key=key, values=values, step=step)
        self._histogram_window.clear()
        return payload

    def log_text(
        self,
        *,
        key: str,
        data: Any,
        step: int,
        caption: Any = None,
    ) -> None:
        """Publish algorithm-owned text, tables, or qualitative samples."""

        if key.startswith("checkpoint/"):
            self._write_history(
                "checkpoint",
                step=step,
                data={"key": key, "path": str(data)},
            )
        if self._run is not None:
            kwargs = {"key": key, "data": data, "step": step}
            if caption is not None:
                kwargs["caption"] = caption
            self._run.log_text(**kwargs)

    def state_dict(self) -> dict:
        """Retain unfinished weighted metric windows across an orderly pause."""
        return copy.deepcopy({name: getattr(self, name) for name in (
            "_window", "_histogram_window", "_second_moments", "_extrema",
            "_latest", "_last_step",
        )})

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore aggregation only; output handles belong to the new process."""
        for name in (
            "_window", "_second_moments", "_extrema", "_latest", "_last_step",
        ):
            setattr(self, name, copy.deepcopy(state[name]))
        # Checkpoints written before histogram windows existed are safe to
        # resume: diagnostic distributions never affect optimizer semantics.
        self._histogram_window = copy.deepcopy(state.get("_histogram_window", {}))

    def finish(self, *, state: str = "success", error: str | None = None, flush: bool = True) -> None:
        """Finish the active run once and make later calls no-ops."""

        if (self._window or self._histogram_window) and flush:
            self.flush(step=self._last_step)
        self._write_history(
            "finish",
            step=self._last_step,
            data={"state": state, "error": error, "metrics": self._latest},
        )
        self._history_closed = True
        if self._run is not None:
            finish_run(self._run, state=state, error=error)
            self._run = None
