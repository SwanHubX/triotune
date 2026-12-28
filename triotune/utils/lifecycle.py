"""Truthful terminal summaries for a TrioTune training lifecycle.

The reporter is intentionally presentation-only.  It reads public trainer
configuration and state, but it never loads a model, tokenizes an example,
consumes an iterable dataset, creates an output directory, or constructs a
checkpoint URI.  Those boundaries keep terminal output observational: adding
or removing a summary cannot change training behavior.
"""

from __future__ import annotations

import asyncio
import functools
import inspect
import shlex
import sys
import threading
import time
from collections.abc import Iterable, Mapping, Sequence, Sized
from pathlib import Path
from typing import Any, TextIO

from tqdm import tqdm

from .terminal import (
    AGENT_OPD_TRAIN_FIELDS,
    AGENT_PPO_TRAIN_FIELDS,
    DPO_TRAIN_FIELDS,
    OPD_TRAIN_FIELDS,
    PPO_TRAIN_FIELDS,
    SFT_TRAIN_FIELDS,
    format_progress_metrics,
    progress_metric_line,
)

_SENSITIVE_OPTIONS = {
    "api-key",
    "apikey",
    "auth-token",
    "password",
    "passwd",
    "secret",
    "token",
}
_NON_COMMAND_ENTRYPOINTS = {
    "-c",
    "ipykernel_launcher.py",
    "py.test",
    "pytest",
    "unittest",
}

FIRST_UPDATE_WAIT_SECONDS = 30.0


class FirstUpdateStatus:
    """Report a long first update without changing the training schedule."""

    def __init__(self, reporter, current_step, initial_step):
        self.reporter = reporter
        self.current_step = current_step
        self.initial_step = initial_step
        self.message = ""
        self.started_at = 0.0
        self.task = None

    def start(self, message: str) -> None:
        if self.task is not None:
            return
        self.message = message
        self.started_at = time.monotonic()
        self.reporter._info("first_update", message)
        self.task = asyncio.create_task(self._heartbeat())

    def update(self, message: str) -> None:
        if self.task is not None and self.current_step() == self.initial_step:
            self.message = message
            self.reporter._info("first_update", message)

    async def _heartbeat(self) -> None:
        while True:
            await asyncio.sleep(FIRST_UPDATE_WAIT_SECONDS)
            if self.current_step() != self.initial_step:
                return
            elapsed = int(time.monotonic() - self.started_at)
            self.reporter._info("first_update", f"{self.message} (elapsed: {elapsed}s)")

    def cancel(self) -> None:
        if self.task is not None:
            self.task.cancel()

    async def close(self) -> None:
        if self.task is not None:
            self.cancel()
            await asyncio.gather(self.task, return_exceptions=True)


def first_update_step(message: str, *, include_training: bool = False, agent_loop: bool = False):
    """Report the first direct update, including sync methods without an event loop."""

    def decorate(method):
        def should_report(owner):
            checkpoint = owner._checkpoint
            algorithm = owner._artifacts.run_algorithm or ""
            return (
                not getattr(owner, "_first_direct_update_reported", False)
                and not getattr(owner, "_first_direct_update_active", False)
                and (include_training or not checkpoint.in_train_loop)
                and (agent_loop or not algorithm.startswith("agent-"))
            )

        if inspect.iscoroutinefunction(method):
            @functools.wraps(method)
            async def async_wrapper(instance, *args, **kwargs):
                owner = instance.trainer if agent_loop else instance
                if not should_report(owner):
                    return await method(instance, *args, **kwargs)
                status = FirstUpdateStatus(
                    instance._run_reporter, lambda: owner.state.global_step, owner.state.global_step
                )
                status.start(message)
                owner._first_direct_update_active = True
                try:
                    result = await method(instance, *args, **kwargs)
                    owner._first_direct_update_reported = True
                    return result
                finally:
                    owner._first_direct_update_active = False
                    await status.close()

            return async_wrapper

        @functools.wraps(method)
        def sync_wrapper(owner, *args, **kwargs):
            if not should_report(owner):
                return method(owner, *args, **kwargs)
            stopped = threading.Event()
            started = time.monotonic()
            initial_step = owner.state.global_step
            owner._run_reporter._info("first_update", message)

            def heartbeat():
                while not stopped.wait(FIRST_UPDATE_WAIT_SECONDS):
                    if owner.state.global_step != initial_step:
                        return
                    elapsed = int(time.monotonic() - started)
                    owner._run_reporter._info("first_update", f"{message} (elapsed: {elapsed}s)")

            thread = threading.Thread(target=heartbeat, daemon=True)
            thread.start()
            try:
                result = method(owner, *args, **kwargs)
                owner._first_direct_update_reported = True
                return result
            finally:
                stopped.set()
                thread.join()

        return sync_wrapper

    return decorate


def _is_sensitive_option(value: str) -> bool:
    """Return whether an argv option name conventionally carries a secret."""

    name = value.lstrip("-").split("=", 1)[0].lower().replace("_", "-")
    return name in _SENSITIVE_OPTIONS or any(
        name.endswith("-" + marker) for marker in _SENSITIVE_OPTIONS
    )


def _redacted_argv(argv: Sequence[str]) -> list[str]:
    """Copy argv while hiding values attached to common secret options.

    Both ``--api-key value`` and ``--api-key=value`` forms are handled.  The
    option name remains visible so the reported command is still useful for
    diagnosing which launch settings were supplied.
    """

    redacted: list[str] = []
    hide_next = False
    for raw in argv:
        value = str(raw)
        if hide_next:
            redacted.append("<redacted>")
            hide_next = False
            continue
        if value.startswith("-") and _is_sensitive_option(value):
            if "=" in value:
                redacted.append(value.split("=", 1)[0] + "=<redacted>")
            else:
                redacted.append(value)
                hide_next = True
            continue
        redacted.append(value)
    return redacted


def launch_command() -> str:
    """Return the observable Python entry command or ``python-api``.

    Shell wrappers, aliases, environment assignments, and a preceding
    ``uv run`` no longer exist in process state and therefore cannot be
    reconstructed reliably.  Test runners and notebook kernels are reported
    as API use instead of exposing their unrelated process arguments.
    """

    if not sys.argv:
        return "python-api"
    entry = sys.argv[0]
    name = Path(entry).name
    if (
        not entry
        or name in _NON_COMMAND_ENTRYPOINTS
        or "pytest" in name
        or "unittest" in name
    ):
        return "python-api"
    if name.startswith("ipykernel"):
        return "python-api"
    return shlex.join([sys.executable, *_redacted_argv(sys.argv)])


def _row_count(dataset: object) -> str:
    """Read a declared sized-dataset count without advancing an iterator."""

    if isinstance(dataset, Sized):
        try:
            return str(len(dataset))
        except (OSError, RuntimeError, TypeError, ValueError):
            # Third-party dataset wrappers occasionally implement a deferred
            # or unavailable length despite advertising the Sized protocol.
            pass
    return "unknown"


def _dataset_source(config: object, dataset: object) -> str:
    """Describe a configured path or the materialized dataset's broad kind."""

    provenance = getattr(dataset, "provenance", None)
    if provenance:
        return ",".join(
            f"{item.provider}:{item.dataset_id}" for item in provenance
        )
    source = getattr(config, "source", getattr(config, "path", None))
    if isinstance(source, str) and source.strip():
        return source
    return "in-memory" if isinstance(dataset, Sized) else "iterable"


class RunReporter:
    """Print one start and one terminal summary from already-owned facts.

    ``algorithm`` is supplied by the concrete loop because PPO-family presets
    are not retained in the current public configuration after construction.
    Calling that family ``GRPO`` based on critic or normalization settings
    would be an inference rather than a fact.
    """

    def __init__(
        self,
        algorithm: str,
        args: Any,
        *,
        model: str,
        lora_rank: int,
        train_dataset: Iterable[Mapping[str, Any]] | None,
        eval_dataset: Iterable[Mapping[str, Any]] | None,
        reference_model: str | None = None,
        teacher_models: Sequence[str] = (),
        critic_enabled: bool | None = None,
        agent_config: Any | None = None,
        stream: TextIO | None = None,
        artifacts: Any | None = None,
    ) -> None:
        self.algorithm = algorithm.strip().lower()
        self.args = args
        self.model = model
        self.lora_rank = lora_rank
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        self.reference_model = reference_model
        self.teacher_models = tuple(teacher_models)
        self.critic_enabled = critic_enabled
        self.agent_config = agent_config
        self.stream = stream or sys.stderr
        self.artifacts = artifacts
        self._started = False
        self._finished = False
        self._last_logged_step: int | None = None

    def _log(self, level: str, message: str, **fields: object) -> None:
        """Forward lifecycle facts to the optional artifact text logger."""

        logger = getattr(self.artifacts, "log", None)
        if callable(logger):
            try:
                logger(level, message, **fields)
            except OSError:
                # Presentation logging must not replace a training result or
                # mask the original exception when the log sink is unavailable.
                return

    def log_step(
        self,
        *,
        step: int,
        total: int | None,
        metrics: Mapping[str, object],
        terminal: bool = False,
    ) -> None:
        """Write one completed step, suppressing duplicate progress callbacks.

        Public ``step()`` methods and dataset-driven progress bars can observe
        the same optimizer update. Deduplication here keeps the lifecycle
        contract in one place and lets algorithm loops pass metrics without
        formatting a second textual representation.
        """

        if self._last_logged_step == step:
            return
        if self.algorithm == "sft":
            fields = SFT_TRAIN_FIELDS
        elif self.algorithm == "dpo":
            fields = DPO_TRAIN_FIELDS
        elif self.algorithm == "opd":
            fields = OPD_TRAIN_FIELDS
        elif self.algorithm == "opsd":
            fields = OPD_TRAIN_FIELDS
        elif self.algorithm == "agent-opd":
            fields = AGENT_OPD_TRAIN_FIELDS
        elif self.algorithm.startswith("agent-"):
            fields = AGENT_PPO_TRAIN_FIELDS
        else:
            fields = PPO_TRAIN_FIELDS
        selected = format_progress_metrics(metrics, fields)
        if terminal and selected:
            total_text = "?" if total is None else str(total)
            self._write(
                f"step {step}/{total_text} {progress_metric_line(selected)}"
            )
        logger = getattr(self.artifacts, "log_step", None)
        if callable(logger):
            try:
                logger(step=step, total=total, metrics=selected)
            except OSError:
                return
            else:
                self._last_logged_step = step

    def _write(self, line: str = "") -> None:
        """Write around active tqdm bars without affecting trainer outcomes."""

        try:
            tqdm.write(line, file=self.stream)
        except OSError:
            # Terminal reporting must never turn a completed remote update into
            # a failed training run when stderr has been closed by a caller.
            return

    def _info(self, name: str, value: object) -> None:
        self._write(f"[INFO:triotune] {name}: {value}")

    @property
    def _display_name(self) -> str:
        """Render stable human-facing names without changing routing keys."""

        return {
            "sft": "SFT",
            "dpo": "DPO",
            "opd": "OPD",
            "opsd": "OPSD",
            "ppo-family": "PPO-family",
            "agent-opd": "Agent OPD",
            "agent-ppo-family": "Agent PPO-family",
        }.get(self.algorithm, self.algorithm.replace("-", " ").upper())

    def _dataset(self, name: str, config: object, dataset: object) -> None:
        source = _dataset_source(config, dataset)
        self._info(f"{name}_dataset", f"loaded (source={source}, rows={_row_count(dataset)})")

    def _training_fields(self) -> None:
        """Print only limits represented by the selected algorithm config."""

        args = self.args
        if self.algorithm == "sft":
            self._info("max_context_tokens", args.max_length)
            self._info("max_completion_tokens", "not_applicable")
            self._info("max_in_flight", args.max_in_flight)
        elif self.algorithm == "dpo":
            self._info("max_context_tokens", args.max_length)
            self._info("max_completion_tokens", "not_applicable")
        elif self.algorithm in {"opd", "opsd", "agent-opd"}:
            self._info("max_context_tokens", args.max_length)
            self._info("max_completion_tokens", args.max_completion_length)
            self._info("generations_per_prompt", args.num_generations)
            self._info("importance_ratio_cap", args.importance_ratio_cap)
        else:
            # PPOConfig exposes a completion budget but no independent prompt
            # context ceiling, so a context number would be fabricated here.
            self._info("prompt_groups_per_step", args.batch_size)
            self._info("generations_per_prompt", args.num_generations)
            self._info("max_completion_tokens", args.max_tokens)

    def start(
        self,
        *,
        metrics_path: str | None = None,
        artifact_paths: Mapping[str, str] | None = None,
        state_dir: str | Path | None = None,
    ) -> None:
        """Print the pre-training summary once."""

        if self._started:
            return
        self._started = True
        self._write(f"***** TrioTune {self._display_name} run *****")
        self._info("command", launch_command())
        for name in (
            "run_dir",
            "config",
            "run",
            "artifacts",
            "train_log",
            "episodes",
        ):
            value = (artifact_paths or {}).get(name)
            if value is not None:
                self._info(name, value)
        self._write()
        self._info("model", self.model)
        if self.reference_model is not None:
            reference = (
                "base model" if self.reference_model == self.model else self.reference_model
            )
            self._info("reference_model", reference)
        if self.teacher_models:
            self._info("teacher_model", ", ".join(self.teacher_models))
        if self.critic_enabled is not None:
            self._info("critic", "enabled" if self.critic_enabled else "disabled")
        self._info("adapter", f"LoRA(rank={self.lora_rank}, backend=PyTRIO)")
        self._info("seed", self.args.seed)
        self._write()
        self._info("max_steps", self.args.max_steps)
        self._info("epochs", self.args.epochs)
        if self.args.epochs is not None:
            self._info("effective_stop", "training.epochs (max_steps ignored)")
        elif self.args.max_steps is not None:
            self._info("effective_stop", "training.max_steps")
        else:
            self._info("effective_stop", "one training data pass")
        self._info("batch_size", self.args.batch_size)
        self._training_fields()
        artifact_metadata = getattr(self.artifacts, "metadata", None)
        image_validation = (
            artifact_metadata.get("image_validation", {})
            if isinstance(artifact_metadata, Mapping)
            else {}
        )
        if image_validation:
            self._info("image_input_validation", "unverified")
            for component, report in image_validation.items():
                self._info(
                    f"image_input_validation.{component}",
                    f"server={report.get('server', 'unknown')}, "
                    f"processor={report.get('processor', 'not_checked')}, "
                    f"template={report.get('template', 'unverified')}",
                )

        if self.agent_config is not None:
            limits = self.agent_config.limits
            self._info("agent_mode", "enabled")
            self._info("max_turns", limits.max_turns)
            self._info("max_generated_tokens", limits.max_generated_tokens)
            self._info("rollout_concurrency", self.agent_config.max_concurrency)

        self._write()
        self._dataset("train", self.args.train_dataset, self.train_dataset)
        if self.eval_dataset is None:
            self._info("validation", "disabled")
        else:
            self._info("validation", "explicit_dataset")
            self._dataset("val", self.args.valid_dataset, self.eval_dataset)

        self._write()
        self._info(
            "eval_every",
            f"{self.args.eval_steps} global steps"
            if self.args.eval_steps
            else "disabled",
        )
        self._info(
            "checkpoint_every",
            f"{self.args.save_every} global steps"
            if self.args.save_every
            else "final_only",
        )
        sampler = self.args.checkpoint.sampler
        if sampler.enabled:
            cadence = (
                f"final step and every {sampler.save_every} steps"
                if sampler.save_every
                else "final step"
            )
            self._info("sampler_export", cadence)
        else:
            self._info("sampler_export", "disabled")
        if metrics_path is not None:
            self._info("metrics", metrics_path)
        state_dir = state_dir or self.args.checkpoint.state_dir
        if self.artifacts is not None and self.artifacts.paths is not None:
            state_dir = self.artifacts.paths.state or state_dir
        if state_dir is not None:
            self._info("state_manifests", state_dir)
        if (
            self.agent_config is not None
            and self.agent_config.log_path is not None
            and "episodes" not in (artifact_paths or {})
            and Path(self.agent_config.log_path).expanduser().exists()
        ):
            self._info("episodes", self.agent_config.log_path)
        target_kind = (
            "epochs"
            if self.args.epochs is not None
            else "max_steps"
            if self.args.max_steps is not None
            else "single_pass"
        )
        target_value = (
            self.args.epochs
            if self.args.epochs is not None
            else self.args.max_steps
        )
        self._log(
            "INFO",
            "run started",
            algorithm=self.algorithm,
            target_kind=target_kind,
            target_value=target_value,
        )

    def _artifact_fields(
        self,
        state: Any,
        *,
        metrics_path: str | None,
        episodes_path: str | None,
        manifest_label: str = "state_manifest",
        sampler_step: int | None = None,
    ) -> None:
        """Print only paths that exist in public state or configured logging."""

        for label, attribute in (
            ("actor_checkpoint", "checkpoint_path"),
            ("critic_checkpoint", "critic_checkpoint_path"),
            ("sampler_checkpoint", "sampler_checkpoint_path"),
            (manifest_label, "checkpoint_manifest_path"),
        ):
            value = getattr(state, attribute, None)
            if label == "sampler_checkpoint" and sampler_step != state.global_step:
                continue
            if value is not None:
                self._info(label, value)
        if metrics_path is not None:
            self._info("metrics", metrics_path)
        if episodes_path is not None:
            self._info("episodes", episodes_path)

    def complete(
        self,
        state: Any,
        *,
        paused: bool = False,
        metrics_path: str | None = None,
        episodes_path: str | None = None,
        artifact_paths: Mapping[str, str] | None = None,
        sampler_step: int | None = None,
    ) -> None:
        """Print a success or orderly-pause summary once."""

        if not self._started or self._finished:
            return
        self._finished = True
        title_status = "paused" if paused else "completed"
        run_status = "paused" if paused else "success"
        self._write()
        self._write(f"***** TrioTune {self._display_name} {title_status} *****")
        self._info("status", run_status)
        step = state.global_step
        if self.args.epochs is not None:
            self._info("global_step", step)
            completed_epochs = state.metrics.get("train/epoch")
            if completed_epochs is None and isinstance(self.train_dataset, Sized):
                row_count = len(self.train_dataset)
                if row_count > 0:
                    completed_epochs = getattr(state, "data_cursor", 0) / row_count
            if completed_epochs is not None:
                self._info("train_epoch", completed_epochs)
            self._info("target_epochs", self.args.epochs)
        else:
            maximum = self.args.max_steps
            self._info("global_step", f"{step}/{maximum}" if maximum is not None else step)
        if hasattr(state, "optimizer_steps"):
            self._info("optimizer_steps", state.optimizer_steps)
        self._write()
        self._artifact_fields(
            state,
            metrics_path=metrics_path,
            episodes_path=episodes_path,
            manifest_label="resume_manifest" if paused else "state_manifest",
            sampler_step=sampler_step,
        )
        for name in ("result", "artifacts"):
            value = (artifact_paths or {}).get(name)
            if value is not None:
                self._info(name, value)
        self._log("INFO", f"status={run_status}")

    def failed(
        self,
        error: BaseException,
        state: Any,
        *,
        metrics_path: str | None = None,
        episodes_path: str | None = None,
        artifact_paths: Mapping[str, str] | None = None,
    ) -> None:
        """Print failure context without calling the latest save "final"."""

        if not self._started or self._finished:
            return
        self._finished = True
        message = " ".join(str(error).split())
        if len(message) > 300:
            message = message[:297] + "..."
        self._write()
        self._write(f"***** TrioTune {self._display_name} failed *****")
        self._write(f"[ERROR:triotune] error: {type(error).__name__}: {message}")
        self._info("last_completed_step", getattr(state, "global_step", 0))
        for label, attribute in (
            ("last_actor_checkpoint", "checkpoint_path"),
            ("last_critic_checkpoint", "critic_checkpoint_path"),
            ("last_sampler_checkpoint", "sampler_checkpoint_path"),
        ):
            value = getattr(state, attribute, None)
            if value is not None:
                self._info(label, value)
        manifest = getattr(state, "checkpoint_manifest_path", None)
        if manifest is not None:
            self._info("last_state_manifest", manifest)
        if metrics_path is not None:
            self._info("metrics", metrics_path)
        if episodes_path is not None:
            self._info("episodes", episodes_path)
        for name in ("result", "artifacts"):
            value = (artifact_paths or {}).get(name)
            if value is not None:
                self._info(name, value)
        self._log("ERROR", "status=failed", error_type=type(error).__name__)
