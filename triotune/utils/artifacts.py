"""Atomic local records and remote URI indexing for one training run.

The artifact layer owns filesystem layout and JSON persistence only. Trainers
retain checkpoint ordering and algorithm state, while :mod:`lifecycle` owns
terminal presentation. A disabled instance performs no filesystem operation.
"""

from __future__ import annotations

import json
import math
import os
import platform
import re
import tempfile
import threading
from collections.abc import Mapping, Sized
from contextlib import contextmanager
from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any
from uuid import uuid4

from .exception_compat import add_exception_note
from .lifecycle import launch_command
from .output_paths import (
    allocate_version_directory,
    run_state_directory,
    standalone_state_version,
    versioned_output,
)

SCHEMA_VERSION = 1
_SECRET_NAMES = {
    "api_key",
    "apikey",
    "auth_token",
    "password",
    "passwd",
    "secret",
    "token",
}
_STATE_ARTIFACT_NAMES = {
    "actor_checkpoint",
    "critic_checkpoint",
    "sampler_checkpoint",
    "latest_actor_checkpoint",
    "latest_critic_checkpoint",
    "latest_sampler_checkpoint",
    "state_manifest",
    "resume_manifest",
    "latest_state_manifest",
}
_ANSI_ESCAPE = re.compile(
    r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07]*(?:\x07|\x1b\\))"
)
_PRIVATE_LOG_NAMES = {
    "input_ids",
    "output_ids",
    "prompt",
    "prompts",
    "sample",
    "samples",
    "token_id",
    "token_ids",
}


# ---------------------------------------------------------------------------
# Stable JSON and metadata helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RunPaths:
    """Resolved destinations owned or indexed by one run."""

    run_dir: Path
    config: Path
    run: Path
    result: Path
    artifacts: Path
    logs: Path
    train_log: Path | None = None
    episodes: Path | None = None
    state: Path | None = None


def _package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _jsonable(value: Any) -> Any:
    """Convert supported configuration/state values without using object reprs."""

    if is_dataclass(value) and not isinstance(value, type):
        return _jsonable(asdict(value))
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {
            str(key): _jsonable(item)
            for key, item in value.items()
            if not str(key).startswith("_")
        }
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_jsonable(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return f"{type(value).__module__}.{type(value).__qualname__}"


def _redact(value: Any) -> Any:
    """Recursively replace conventionally secret configuration values."""

    if isinstance(value, Mapping):
        result = {}
        for raw_key, item in value.items():
            key = str(raw_key)
            normalized = key.lower().replace("-", "_")
            sensitive = normalized in _SECRET_NAMES or any(
                normalized.endswith("_" + name) for name in _SECRET_NAMES
            )
            result[key] = "<redacted>" if sensitive else _redact(item)
        return result
    if isinstance(value, list):
        return [_redact(item) for item in value]
    return value


def _normalized_field_name(value: object) -> str:
    """Normalize a field name for secret and training-data policy checks."""

    return str(value).strip().lower().replace("-", "_").replace("/", "_")


def _private_log_field(name: object) -> bool:
    """Reject payload-shaped fields that could expose examples or token IDs.

    The text log is intentionally a metrics and lifecycle view, not another
    training-data audit stream. Exact names and namespaced suffixes are both
    excluded so callers cannot accidentally add ``request/prompt`` or
    ``batch_token_ids`` while still allowing aggregate fields such as
    ``train_tokens_total``.
    """

    normalized = _normalized_field_name(name)
    return normalized in _PRIVATE_LOG_NAMES or any(
        normalized.endswith("_" + marker) for marker in _PRIVATE_LOG_NAMES
    )


def _without_private_log_fields(value: object) -> object:
    """Recursively remove payload fields before rendering any log value."""

    if isinstance(value, Mapping):
        return {
            str(name): _without_private_log_fields(item)
            for name, item in value.items()
            if not _private_log_field(name)
        }
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_without_private_log_fields(item) for item in value]
    return value


def _single_line(value: object) -> str:
    """Render one deterministic field value without terminal control data."""

    if isinstance(value, str):
        cleaned = _ANSI_ESCAPE.sub("", value).replace("\r", " ").replace("\n", " ")
        cleaned = " ".join(cleaned.split())
        if not cleaned:
            return ""
        if not any(character.isspace() for character in cleaned):
            return cleaned
        return json.dumps(cleaned, ensure_ascii=False)
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    rendered = json.dumps(
        _redact(_jsonable(value)),
        ensure_ascii=False,
        sort_keys=True,
        allow_nan=False,
        separators=(",", ":"),
    )
    return _ANSI_ESCAPE.sub("", rendered).replace("\r", " ").replace("\n", " ")


def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    """Replace one UTF-8 JSON file without exposing a partially written file."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(
                _jsonable(payload),
                stream,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def _dataset_metadata(config: Any, dataset: object) -> dict[str, Any]:
    provenance = getattr(dataset, "provenance", None)
    if provenance:
        return {
            "source": ",".join(f"{item.provider}:{item.dataset_id}" for item in provenance),
            "rows": _safe_dataset_length(dataset),
            "sources": [_jsonable(item) for item in provenance],
        }
    configured = getattr(config, "source", getattr(config, "path", None))
    source = configured if isinstance(configured, str) and configured.strip() else (
        "in-memory" if isinstance(dataset, Sized) else "iterable"
    )
    rows = _safe_dataset_length(dataset)
    return {"source": source, "rows": rows}


def _safe_dataset_length(dataset: object) -> int | None:
    """Return a non-consuming dataset size when one is available."""

    if isinstance(dataset, Sized):
        try:
            return len(dataset)
        except (OSError, RuntimeError, TypeError, ValueError):
            pass
    return None


def _resume_metadata(config: Any) -> dict[str, Any]:
    """Describe how this run starts without requiring a local source record."""

    checkpoint = config.checkpoint
    resume_from = checkpoint.resume_from
    weights_from = checkpoint.weights_from
    if weights_from is not None:
        return {
            "start_mode": "weights_warm_start",
            "source_run_id": None,
            "start_step": 0,
        }
    if resume_from is None:
        return {
            "start_mode": "new_training",
            "source_run_id": None,
            "start_step": 0,
        }

    metadata: dict[str, Any] = {
        "start_mode": "full_resume",
        "source_run_id": None,
        "start_step": 0,
    }
    if resume_from.startswith("trio://"):
        step = re.search(r"(?:^|-)step-(\d+)$", resume_from)
        if step:
            metadata["start_step"] = int(step.group(1))
        return metadata

    source = Path(resume_from).expanduser()
    try:
        with source.open(encoding="utf-8") as stream:
            manifest = json.load(stream)
        state = manifest.get("state", {})
        step = state.get("global_step", 0)
        if type(step) is int and step >= 0:
            metadata["start_step"] = step
        for parent in source.resolve().parents:
            run_record = parent / "run.json"
            try:
                with run_record.open(encoding="utf-8") as stream:
                    run = json.load(stream)
            except (OSError, ValueError, TypeError):
                continue
            run_id = run.get("run_id") if isinstance(run, dict) else None
            if isinstance(run_id, str) and run_id:
                metadata["source_run_id"] = run_id
            break
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    return metadata


class RunArtifacts:
    """Manage one idempotently created training-output directory.

    Explicit output parents allocate a versioned child unless add_version is
    disabled. A missing reporting log directory and AgentRL episode path get
    defaults inside ``run_dir``. Complete checkpoint manifests remain opt-in
    because assigning ``checkpoint.state_dir`` changes resume semantics.
    """

    def __init__(
        self,
        algorithm: str,
        config: Any,
        *,
        model: str,
        lora_rank: int,
        train_dataset: object,
        eval_dataset: object,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self.algorithm = self._algorithm_name(algorithm)
        self.config = config
        self.model = model
        self.lora_rank = lora_rank
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        self.metadata = dict(metadata or {})
        self._lock = threading.RLock()
        self._started = False
        self._finished = False
        self._disabled = False
        self._paths: RunPaths | None = None
        self._run_id: str | None = None
        self._run_record: dict[str, Any] = {}
        self._items: dict[str, dict[str, Any]] = {}
        self._result_override: Path | None = None
        self._reservation: tuple[str, Path, datetime] | None = None
        self._reservation_marker: Path | None = None
        self._reservation_created_dir = False
        self._reserved_output: tuple[Path, bool] | None = None
        self._state_reservation: Path | None = None

    # ------------------------------------------------------------------
    # Run identity and directory creation
    # ------------------------------------------------------------------

    @staticmethod
    def _algorithm_name(value: str) -> str:
        name = str(value).strip().lower()
        if not name or any(
            character not in "abcdefghijklmnopqrstuvwxyz0123456789-"
            for character in name
        ):
            raise ValueError(
                "Artifact algorithm names require lowercase letters, digits or hyphens."
            )
        return name

    @property
    def started(self) -> bool:
        return self._started

    @property
    def enabled(self) -> bool:
        return not self._disabled and bool(self.config.output.enabled)

    @property
    def paths(self) -> RunPaths | None:
        return self._paths

    @property
    def run_algorithm(self) -> str | None:
        return self._run_record.get("algorithm") if self._run_record else None

    def set_result_path(self, path: str | Path) -> None:
        """Select an explicit result destination before the run starts."""

        with self._lock:
            if self._started:
                raise RuntimeError("result_path must be selected before training starts.")
            self._result_override = Path(path).expanduser()

    def _root(self, cwd: Path) -> Path:
        """Resolve the root used only for automatically allocated runs."""

        configured = self.config.output.root_dir
        raw = configured if configured is not None else os.getenv(
            "TRIOTUNE_OUTPUT_DIR", "output"
        )
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError("The artifact output root must be a non-empty path.")
        root = Path(raw).expanduser()
        return (root if root.is_absolute() else cwd / root).resolve()

    def _explicit_run_dir(self, cwd: Path) -> tuple[str, Path, datetime] | None:
        """Reserve a versioned child or claim an exact configured directory.

        Within the selected child or exact directory, ``run.json`` is the
        durable ownership marker and receives the most
        specific error. Any other content also makes the directory unsafe,
        because no overwrite option exists in this lifecycle contract.
        """

        configured = self.config.output.output_dir
        if configured is None:
            return None
        if self._reservation is not None:
            directory = self._reservation[1]
            if not self._reservation_marker.is_file() or any(
                item != self._reservation_marker for item in directory.iterdir()
            ):
                raise FileExistsError(
                    f"Reserved run directory changed before training started: {directory}. "
                    "Choose a new empty --output-dir."
                )
            return self._reservation
        raw = Path(configured).expanduser()
        directory = (raw if raw.is_absolute() else cwd / raw).resolve()
        requested = directory
        versioned = versioned_output(self.config)
        if versioned:
            directory = allocate_version_directory(directory)
        if versioned:
            created = True
        else:
            directory.parent.mkdir(parents=True, exist_ok=True)
            try:
                directory.mkdir()
                created = True
            except FileExistsError:
                if not directory.is_dir():
                    raise FileExistsError(f"Run directory is not a directory: {directory}")
                created = False
        marker = directory / ".triotune-run.lock"
        guidance = (
            " Choose a new empty --output-dir or enable output.add_version "
            "for independent run directories. To resume, provide --resume-from "
            "with a checkpoint and choose a new output directory."
        )
        try:
            stream = marker.open("x", encoding="utf-8")
        except FileExistsError as error:
            raise FileExistsError(
                f"Run directory is reserved: {directory}. "
                f"If no run is active, inspect and remove {marker}.{guidance}"
            ) from error
        except BaseException:
            if created:
                try:
                    directory.rmdir()
                except OSError:
                    pass
            raise
        self._reservation_marker = marker
        self._reservation_created_dir = created
        try:
            with stream:
                stream.write(f"pid={os.getpid()}\n")
            if (directory / "run.json").exists():
                raise FileExistsError(
                    f"Run directory already contains run.json: {directory}.{guidance}"
                )
            if any(item != marker for item in directory.iterdir()):
                raise FileExistsError(
                    f"Explicit run directory must be empty: {directory}.{guidance}"
                )
            started = datetime.now().astimezone()
            run_id = (
                directory.name if versioned
                else f"{started:%Y%m%d-%H%M%S}-{uuid4().hex[:8]}"
            )
            self._reservation = (run_id, directory, started)
            self._reserved_output = (requested, versioned)
            return self._reservation
        except BaseException as error:
            try:
                self.release_reservation()
            except OSError as cleanup_error:
                add_exception_note(error, f"Output reservation cleanup failed: {cleanup_error}")
            raise

    def reserve(self) -> None:
        """Reserve an explicit directory or check that the automatic root is writable."""

        with self._lock:
            if self._started:
                return
            if standalone_state_version(self.config):
                probe = Path(self.config.checkpoint.state_dir).expanduser().resolve()
                while not probe.exists():
                    probe = probe.parent
                if not probe.is_dir():
                    raise NotADirectoryError(f"Checkpoint state path is not a directory: {probe}")
                with tempfile.TemporaryFile(dir=probe):
                    pass
            if self._reservation is not None:
                configured = self.config.output.output_dir
                if (
                    not self.config.output.enabled
                    or configured is None
                    or (
                        Path(configured).expanduser().resolve(),
                        versioned_output(self.config),
                    ) != self._reserved_output
                ):
                    self.release_reservation()
                    raise ValueError("Output configuration changed after the run directory was reserved.")
                return
            if not self.config.output.enabled:
                return
            cwd = Path.cwd().resolve()
            if self.config.output.output_dir is not None:
                self._explicit_run_dir(cwd)
            else:
                root = self._root(cwd)
                probe = root
                while not probe.exists():
                    probe = probe.parent
                if not probe.is_dir():
                    raise NotADirectoryError(f"Artifact output path is not a directory: {probe}")
                with tempfile.TemporaryFile(dir=probe):
                    pass

    def release_reservation(self) -> None:
        """Release only this instance's reservation, preserving user files."""

        with self._lock:
            if self._state_reservation is not None:
                if not self._started:
                    try:
                        self._state_reservation.rmdir()
                    except OSError:
                        pass
                self._state_reservation = None
            marker = self._reservation_marker
            if marker is None:
                return
            directory = marker.parent
            marker.unlink(missing_ok=True)
            self._reservation_marker = None
            self._reservation = None
            self._reserved_output = None
            if self._reservation_created_dir:
                try:
                    directory.rmdir()
                except OSError:
                    pass
            self._reservation_created_dir = False

    @contextmanager
    def preparing(self):
        """Keep an explicit reservation through initialization and release it on failure."""

        self.reserve()
        try:
            yield
        except BaseException as error:
            try:
                self.release_reservation()
            except OSError as cleanup_error:
                add_exception_note(error, f"Output reservation cleanup failed: {cleanup_error}")
            raise

    def _new_run_dir(self, root: Path, algorithm: str) -> tuple[str, Path, datetime]:
        for _ in range(16):
            started = datetime.now().astimezone()
            run_id = f"{started:%Y%m%d-%H%M%S}-{uuid4().hex[:8]}"
            directory = root / algorithm / run_id
            try:
                directory.mkdir(parents=True, exist_ok=False)
            except FileExistsError:
                continue
            return run_id, directory, started
        raise FileExistsError("Unable to allocate a unique TrioTune run directory.")

    def start(
        self,
        *,
        algorithm: str | None = None,
        agent_config: Any | None = None,
        episode_path: str | Path | None = None,
        create_episodes: bool = True,
        config_overrides: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> RunPaths | None:
        """Create the run layout and initial manifests exactly once."""

        with self._lock, self.preparing():
            if self._started:
                return self._paths
            if not self.config.output.enabled:
                self._disabled = True
                self._started = True
                return None

            selected_algorithm = self._algorithm_name(algorithm or self.algorithm)
            cwd = Path.cwd().resolve()
            explicit = self._explicit_run_dir(cwd)
            run_id, run_dir, started = (
                explicit
                if explicit is not None
                else self._new_run_dir(self._root(cwd), selected_algorithm)
            )
            logs = run_dir / "logs"
            if self.config.reporting.log_dir is not None:
                configured_logs = Path(self.config.reporting.log_dir).expanduser()
                logs = (
                    configured_logs
                    if configured_logs.is_absolute()
                    else cwd / configured_logs
                )
                logs = logs.resolve()

            episodes = None
            effective_agent = None
            if agent_config is not None and create_episodes:
                configured_episode_path = episode_path or getattr(
                    agent_config, "log_path", None
                )
                episode_path = (
                    run_dir / "episodes.jsonl"
                    if configured_episode_path is None
                    else Path(configured_episode_path).expanduser()
                )
                episodes = (
                    episode_path
                    if episode_path.is_absolute()
                    else (cwd / episode_path).resolve()
                )
                episodes.parent.mkdir(parents=True, exist_ok=True)
                effective_agent = _jsonable(agent_config)
                effective_agent["log_path"] = str(episodes)
            elif agent_config is not None:
                effective_agent = _jsonable(agent_config)

            result = self._result_override or run_dir / "result.json"
            if not result.is_absolute():
                result = (cwd / result).resolve()
            state_dir = run_state_directory(self.config, run_dir, allocate=True)
            if standalone_state_version(self.config):
                self._state_reservation = state_dir
            paths = RunPaths(
                run_dir=run_dir,
                config=run_dir / "config.json",
                run=run_dir / "run.json",
                result=result,
                artifacts=run_dir / "artifacts.json",
                logs=logs,
                train_log=(
                    logs / "train.log"
                    if self.config.output.save_train_log
                    else None
                ),
                episodes=episodes,
                state=state_dir,
            )
            self._paths = paths
            self._run_id = run_id

            config_payload = _redact(_jsonable(self.config))
            for section, values in (config_overrides or {}).items():
                config_payload.setdefault(section, {}).update(_jsonable(values))
            if isinstance(config_payload.get("data"), Mapping):
                config_payload.pop("train_dataset", None)
                config_payload.pop("valid_dataset", None)
            if explicit is not None:
                config_payload["output"]["output_dir"] = str(run_dir)
                # This snapshot describes effective paths, not a request for
                # a second version below the directory already allocated.
                config_payload["output"]["add_version"] = False
            else:
                config_payload["output"]["root_dir"] = str(self._root(cwd))
                if standalone_state_version(self.config):
                    config_payload["output"]["add_version"] = False
            config_payload["reporting"]["log_dir"] = str(logs)
            if paths.state is not None:
                config_payload["checkpoint"]["state_dir"] = str(paths.state)
            if effective_agent is not None:
                config_payload["agent"] = _redact(effective_agent)
            if self.config.output.save_config:
                write_json_atomic(paths.config, config_payload)
                self._register_local("config", paths.config, kind="config")

            datasets = {
                "train": _dataset_metadata(
                    self.config.train_dataset, self.train_dataset
                ),
                "validation": (
                    None
                    if self.eval_dataset is None
                    else _dataset_metadata(
                        self.config.valid_dataset, self.eval_dataset
                    )
                ),
            }
            resume_metadata = _resume_metadata(self.config)
            self._run_record = {
                "schema_version": SCHEMA_VERSION,
                "run_id": run_id,
                "algorithm": selected_algorithm,
                "agent_mode": agent_config is not None,
                "status": "running",
                "global_step": resume_metadata["start_step"],
                "started_at": started.isoformat(),
                "finished_at": None,
                "cwd": str(cwd),
                "command": launch_command(),
                "model": self.model,
                "lora_rank": self.lora_rank,
                "seed": self.config.seed,
                "datasets": datasets,
                "resume_from": self.config.checkpoint.resume_from,
                "weights_from": self.config.checkpoint.weights_from,
                **resume_metadata,
                "versions": {
                    "python": platform.python_version(),
                    "triotune": _package_version("triotune"),
                    "pytrio": _package_version("pytrio"),
                },
                "metadata": _redact(_jsonable(self.metadata)),
            }
            write_json_atomic(paths.run, self._run_record)
            self._register_local("run", paths.run, kind="run")
            self._register_local("artifacts", paths.artifacts, kind="artifact_index")
            if paths.train_log is not None:
                paths.train_log.parent.mkdir(parents=True, exist_ok=True)
                paths.train_log.touch(exist_ok=True)
                self._register_local("train_log", paths.train_log, kind="log")
            if episodes is not None and episodes.exists():
                self._register_local("episodes", episodes, kind="episodes")
            self._write_index(status="running", global_step=resume_metadata["start_step"])
            self._started = True
            self.release_reservation()
            return paths

    # ------------------------------------------------------------------
    # Stable human-readable lifecycle log
    # ------------------------------------------------------------------

    def log(self, level: str, message: str, **fields: object) -> None:
        """Append one sanitized lifecycle line to ``logs/train.log``.

        Text logging deliberately accepts only metadata-like fields. Prompt,
        sample and token-ID payloads are dropped, conventionally sensitive
        names reuse the configuration redaction policy, non-finite numbers are
        omitted, and terminal control sequences never reach the file.
        """

        if not self.enabled or self._paths is None or self._paths.train_log is None:
            return
        # Level and message form the human-readable prefix, so spaces in the
        # message remain unquoted; field values still use stable JSON quoting.
        clean_level = " ".join(
            _ANSI_ESCAPE.sub("", str(level).upper())
            .replace("\r", " ")
            .replace("\n", " ")
            .split()
        )
        clean_message = " ".join(
            _ANSI_ESCAPE.sub("", str(message))
            .replace("\r", " ")
            .replace("\n", " ")
            .split()
        )
        rendered: list[str] = []
        for raw_name in sorted(fields, key=str):
            if _private_log_field(raw_name):
                continue
            value = fields[raw_name]
            if isinstance(value, float) and not math.isfinite(value):
                continue
            name = (
                _ANSI_ESCAPE.sub("", str(raw_name))
                .replace("\r", "")
                .replace("\n", "")
            )
            if not name:
                continue
            try:
                # Route every field through the same recursive redaction used
                # by config.json so sensitive-name behavior cannot diverge.
                safe_value = _without_private_log_fields({name: value})
                rendered_value = _single_line(_redact(safe_value)[name])
            except (TypeError, ValueError):
                # Nested non-finite values and unsupported containers are not
                # coerced to repr because repr may expose arbitrary payloads.
                continue
            rendered.append(f"{name}={rendered_value}")
        timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
        suffix = "" if not rendered else " " + " ".join(rendered)
        prefix = f"{timestamp} {clean_level}"
        if clean_message:
            prefix += f" {clean_message}"
        line = f"{prefix}{suffix}\n"
        with self._lock:
            with self._paths.train_log.open("a", encoding="utf-8") as stream:
                stream.write(line)
                stream.flush()

    def log_step(
        self,
        *,
        step: int,
        total: int | None,
        metrics: Mapping[str, object],
    ) -> None:
        """Append one completed optimizer step with stable metric ordering."""

        fields: dict[str, object] = {"step": int(step)}
        if total is not None:
            fields["total"] = int(total)
        fields.update({str(name): value for name, value in metrics.items()})
        self.log("STEP", "", **fields)

    def _local_path(self, path: Path) -> tuple[str, bool]:
        assert self._paths is not None
        target = path.expanduser().resolve()
        try:
            return str(target.relative_to(self._paths.run_dir)), False
        except ValueError:
            return str(target), True

    # ------------------------------------------------------------------
    # Local and remote artifact registry
    # ------------------------------------------------------------------

    def _register_local(self, name: str, path: Path, *, kind: str) -> None:
        stored, external = self._local_path(path)
        self._items[name] = {
            "name": name,
            "kind": kind,
            "location": "local",
            "path": stored,
            "external": external,
        }

    def register_local(
        self, name: str, path: str | Path | None, *, kind: str
    ) -> None:
        """Index one existing local file without copying it."""

        if not self.enabled or path is None:
            return
        target = Path(path).expanduser()
        if not target.exists():
            return
        with self._lock:
            self._register_local(name, target, kind=kind)
            self._write_index(
                status=self._run_record.get("status", "running"),
                global_step=int(self._run_record.get("global_step", 0)),
            )

    def _register_existing_local(
        self, name: str, path: str | Path | None, *, kind: str
    ) -> None:
        """Update the in-memory index for a path verified during one transaction."""

        if path is None:
            return
        target = Path(path).expanduser()
        if target.exists():
            self._register_local(name, target, kind=kind)

    def register_remote(
        self,
        name: str,
        uri: str | None,
        *,
        component: str,
        step: int,
        final: bool,
    ) -> None:
        """Index one URI returned by a remote service without rewriting it."""

        if not self.enabled or not isinstance(uri, str) or not uri.strip():
            return
        self._items[name] = {
            "name": name,
            "kind": "checkpoint",
            "location": "remote",
            "component": component,
            "uri": uri,
            "step": int(step),
            "final": bool(final),
        }

    def _state_payload(self, state: Any) -> dict[str, Any]:
        if is_dataclass(state) and not isinstance(state, type):
            return _jsonable(asdict(state))
        if hasattr(state, "__dict__"):
            return _jsonable(vars(state))
        return {"value": _jsonable(state)}

    # ------------------------------------------------------------------
    # Trainer-state snapshots and terminal status transitions
    # ------------------------------------------------------------------

    def _collect_state(
        self,
        state: Any,
        *,
        final: bool,
        paused: bool,
        sampler_step: int | None = None,
    ) -> None:
        for name in _STATE_ARTIFACT_NAMES:
            self._items.pop(name, None)
        step = int(getattr(state, "global_step", 0))
        prefix = "" if final else "latest_"
        for label, attribute, component in (
            ("actor_checkpoint", "checkpoint_path", "actor"),
            ("critic_checkpoint", "critic_checkpoint_path", "critic"),
            ("sampler_checkpoint", "sampler_checkpoint_path", "sampler"),
        ):
            if component == "sampler" and (final or paused) and sampler_step != step:
                continue
            self.register_remote(
                prefix + label,
                getattr(state, attribute, None),
                component=component,
                step=step,
                final=final,
            )
        manifest = getattr(state, "checkpoint_manifest_path", None)
        if manifest is not None and Path(manifest).exists():
            manifest_name = (
                "resume_manifest"
                if paused
                else "state_manifest"
                if final
                else "latest_state_manifest"
            )
            self._register_local(
                manifest_name,
                Path(manifest),
                kind="checkpoint_manifest",
            )

    def _write_result(
        self,
        state: Any,
        *,
        status: str,
        error: BaseException | None,
    ) -> None:
        assert self._paths is not None and self._run_id is not None
        if not self.config.output.save_result and self._result_override is None:
            return
        payload = {
            "schema_version": SCHEMA_VERSION,
            "run_id": self._run_id,
            "status": status,
            "global_step": int(getattr(state, "global_step", 0)),
            "max_steps": self.config.max_steps,
            "optimizer_steps": int(getattr(state, "optimizer_steps", 0)),
            "state": self._state_payload(state),
            "error": (
                None
                if error is None
                else {
                    "type": type(error).__name__,
                    "message": " ".join(str(error).split()),
                }
            ),
            "updated_at": datetime.now().astimezone().isoformat(),
            "finished_at": (
                None
                if status == "running"
                else datetime.now().astimezone().isoformat()
            ),
        }
        write_json_atomic(self._paths.result, payload)
        self._register_local("result", self._paths.result, kind="result")

    def _write_index(self, *, status: str, global_step: int) -> None:
        if self._paths is None or self._run_id is None:
            return
        payload = {
            "schema_version": SCHEMA_VERSION,
            "run_id": self._run_id,
            "algorithm": self._run_record.get("algorithm", self.algorithm),
            "status": status,
            "global_step": int(global_step),
            "updated_at": datetime.now().astimezone().isoformat(),
            "artifacts": list(self._items.values()),
        }
        write_json_atomic(self._paths.artifacts, payload)

    def snapshot(
        self,
        state: Any,
        *,
        metrics_path: str | None = None,
        episodes_path: str | None = None,
        sampler_step: int | None = None,
    ) -> None:
        """Persist the latest acknowledged state while a direct-step run continues."""

        if not self.enabled or not self._started or self._finished:
            return
        with self._lock:
            self._register_existing_local("metrics", metrics_path, kind="metrics")
            self._register_existing_local(
                "episodes", episodes_path, kind="episodes"
            )
            self._collect_state(
                state,
                final=False,
                paused=False,
                sampler_step=sampler_step,
            )
            self._write_result(state, status="running", error=None)
            step = int(getattr(state, "global_step", 0))
            self._run_record["global_step"] = step
            write_json_atomic(self._paths.run, self._run_record)
            self._write_index(status="running", global_step=step)

    def finish(
        self,
        state: Any,
        *,
        status: str = "success",
        metrics_path: str | None = None,
        episodes_path: str | None = None,
        sampler_step: int | None = None,
    ) -> None:
        """Finalize local records after an orderly success or pause."""

        if not self.enabled or not self._started or self._finished:
            return
        if status not in {"success", "paused", "cancelled", "interrupted"}:
            raise ValueError("Unsupported artifact completion status.")
        with self._lock:
            self._register_existing_local("metrics", metrics_path, kind="metrics")
            self._register_existing_local(
                "episodes", episodes_path, kind="episodes"
            )
            paused = status == "paused"
            self._collect_state(
                state,
                final=not paused,
                paused=paused,
                sampler_step=sampler_step,
            )
            self._write_result(state, status=status, error=None)
            step = int(getattr(state, "global_step", 0))
            self._write_index(status=status, global_step=step)
            self._run_record.update(
                status=status,
                global_step=step,
                finished_at=datetime.now().astimezone().isoformat(),
            )
            write_json_atomic(self._paths.run, self._run_record)
            self._finished = True

    def fail(
        self,
        error: BaseException,
        state: Any,
        *,
        metrics_path: str | None = None,
        episodes_path: str | None = None,
    ) -> None:
        """Record a failure without describing a previous checkpoint as final."""

        if not self.enabled or not self._started or self._finished:
            return
        with self._lock:
            self._register_existing_local("metrics", metrics_path, kind="metrics")
            self._register_existing_local(
                "episodes", episodes_path, kind="episodes"
            )
            self._collect_state(state, final=False, paused=False)
            self._write_result(state, status="failed", error=error)
            step = int(getattr(state, "global_step", 0))
            self._write_index(status="failed", global_step=step)
            self._run_record.update(
                status="failed",
                global_step=step,
                finished_at=datetime.now().astimezone().isoformat(),
                error={
                    "type": type(error).__name__,
                    "message": " ".join(str(error).split()),
                },
            )
            write_json_atomic(self._paths.run, self._run_record)
            self._finished = True

    def fail_safely(
        self,
        error: BaseException,
        state: Any,
        *,
        metrics_path: str | None = None,
        episodes_path: str | None = None,
    ) -> None:
        """Preserve the training exception when failure persistence also fails."""

        try:
            self.fail(
                error,
                state,
                metrics_path=metrics_path,
                episodes_path=episodes_path,
            )
        except Exception as artifact_error:
            add_exception_note(
                error,
                "Artifact failure reporting also failed: "
                f"{type(artifact_error).__name__}: {artifact_error}",
            )

    def display_paths(self, *, include_result: bool) -> dict[str, str]:
        """Return absolute paths that already exist for terminal reporting."""

        if not self.enabled or self._paths is None:
            return {}
        candidates = {
            "run_dir": self._paths.run_dir,
            "config": self._paths.config,
            "run": self._paths.run,
            "artifacts": self._paths.artifacts,
        }
        if self._paths.train_log is not None:
            candidates["train_log"] = self._paths.train_log
        if self._paths.episodes is not None:
            candidates["episodes"] = self._paths.episodes
        if include_result:
            candidates["result"] = self._paths.result
        return {
            name: str(path)
            for name, path in candidates.items()
            if path.exists()
        }


__all__ = ["RunArtifacts", "RunPaths", "write_json_atomic"]
