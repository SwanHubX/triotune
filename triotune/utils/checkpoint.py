"""Cross-cutting checkpoint names and validated sync/async saves.

Save cadence and state publication belong to each algorithm. In particular,
SFT submits queued saves in its trainer to preserve the SDK's request ordering.
"""

import copy
import hashlib
import importlib.util
import json
import math
import os
import random
import re
import sys
import tempfile
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from pytrio import PyTrioError

from ..api.cli_args import BaseTrainerConfig, CheckpointConfig, ResourceMetadata
from ..api.client_api import call, call_async
from ..api.capabilities import (
    bind_client,
    validate_operation,
    validate_operation_sync,
    validate_trainer_config_capability,
    validate_training_rank,
)
from .dataloader import (
    dataset_identity,
    num_batches,
    training_rows,
    training_rows_from_cursor,
)
from .scheduler import optimizer_horizons, scheduler_state
from .output_paths import run_state_directory


def checkpoint_name(algorithm: str, step: int) -> str:
    return f"{algorithm}-trainer-step-{step:08d}"


def training_checkpoint_uri(uri: str) -> tuple[str, int]:
    """Read the algorithm and step encoded in a PyTRIO Train checkpoint URI."""
    match = re.search(r"(?:^|/)weights/(sft|dpo|opd|opsd|ppo)(?:-trainer)?-step-(\d{8,})$", uri)
    if not uri.startswith("trio://") or match is None:
        raise ValueError(
            "checkpoint.resume_from URI must identify a PyTRIO Train checkpoint. "
            "Use checkpoint.weights_from for sampler weights."
        )
    return match.group(1), int(match.group(2))


def checkpoint_path(saved: Any, *, method: str = "save_state") -> str:
    path = getattr(saved, "path", None)
    if not isinstance(path, str) or not path:
        raise TypeError(f"PyTRIO {method}() returned no checkpoint path.")
    return path


def weight_metadata(
    resource: ResourceMetadata, algorithm: str, step: int, *,
    final: bool = False, component: str = "actor",
) -> dict[str, str]:
    """Expand only explicitly configured weight names. Legacy labels stay literal."""
    name = resource.display_name
    if name is not None:
        name = name.format(
            algorithm=algorithm,
            step=step,
            phase="final" if final else "step",
            component=component,
        )
    return ResourceMetadata(name, resource.description).metadata_kwargs()


def display_algorithm(config: BaseTrainerConfig, prefix: str) -> str:
    """Resolve the experiment label without changing the resumable URI prefix."""
    if prefix not in {"ppo", "ppo-critic"}:
        return prefix
    name = getattr(config, "algorithm_name", "ppo")
    return "ppo" if name == "ppo-family" else name


def train_checkpoint_kwargs(
    algorithm: str, step: int, *,
    config: BaseTrainerConfig | CheckpointConfig | None = None,
    final: bool = False,
) -> dict[str, str]:
    """Keep the step in the URI even for final saves so URI resume stays precise."""
    result = {"name": checkpoint_name(algorithm, step)}
    if isinstance(config, BaseTrainerConfig):
        result.update(config.checkpoint.metadata_kwargs())
        result.update(weight_metadata(
            config.pytrio.train_checkpoint, display_algorithm(config, algorithm), step,
            final=final, component="critic" if algorithm == "ppo-critic" else "actor",
        ))
    elif config is not None:
        result.update(config.metadata_kwargs())
    return result


def save_checkpoint(
    client: Any, algorithm: str, step: int, *,
    config: BaseTrainerConfig | CheckpointConfig | None = None,
    final: bool = False,
) -> str:
    kwargs = train_checkpoint_kwargs(algorithm, step, config=config, final=final)
    return checkpoint_path(call(client, "save_state", **kwargs))


async def save_checkpoint_async(
    client: Any, algorithm: str, step: int, *,
    error_method: str = "save_state_async",
    config: BaseTrainerConfig | CheckpointConfig | None = None,
    final: bool = False,
) -> str:
    kwargs = train_checkpoint_kwargs(algorithm, step, config=config, final=final)
    return checkpoint_path(await call_async(client, "save_state", **kwargs), method=error_method)


# ---------------------------------------------------------------------------
# Versioned local runtime manifests
# ---------------------------------------------------------------------------


FORMAT_VERSION = 3
_RUNTIME_FIELDS = (
    "_last_eval_step",
    "_train_tokens",
    "_total_tokens",
    "_total_pairs",
    "_sample_input_tokens",
    "_sample_output_tokens",
    "_eval_sample_input_tokens",
    "_eval_sample_output_tokens",
    "_next_group",
    "_sampling_seed_offset",
)


def _json_bytes(value):
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def _tuple_tree(value):
    return tuple(_tuple_tree(v) for v in value) if isinstance(value, list) else value


def _loop_identity(identity, kind):
    """Normalize defaults recorded after legacy Agent manifests were written."""
    identity = copy.deepcopy(identity)
    evaluation = identity.get("evaluation")
    if isinstance(evaluation, dict):
        for name in ("temperature", "top_p"):
            if evaluation.get(name) == 1.0:
                evaluation.pop(name)
    if (
        kind == "agent"
        and identity.get("async_rollouts", False) is False
        and "rollout_schedule" not in identity
    ):
        identity.setdefault("async_rollouts", False)
        identity.setdefault("rollout_prefetch_capacity", 1)
        identity.setdefault("max_policy_staleness", 0)
        identity["rollout_schedule"] = {
            "mode": "sync",
            "prefetch_capacity": 0,
            "max_policy_staleness": 0,
            "scheduler_version": 1,
        }
    return identity


def capture_rng():
    """Serialize local RNGs as plain JSON, never executable pickle payloads.

    PyTRIO owns remote optimizer state and accepts explicit sampling seeds.
    Python/NumPy/Torch CPU state covers local reward/loss randomness; sampling
    seed offsets are retained separately in trainer/agent runtime state.
    """
    import numpy as np

    np_state = np.random.get_state()
    result = {
        "python": random.getstate(),
        "numpy": [np_state[0], np_state[1].tolist(), *np_state[2:]],
    }
    if "torch" in sys.modules:
        import torch

        result["torch_cpu"] = torch.get_rng_state().tolist()
        if torch.cuda.is_initialized():
            result["torch_cuda"] = [
                state.tolist() for state in torch.cuda.get_rng_state_all()
            ]
    return result


def restore_rng(value):
    """Restore only known RNG formats after clients and hooks are initialized."""
    import numpy as np

    random.setstate(_tuple_tree(value["python"]))
    algorithm, keys, position, has_gauss, cached = value["numpy"]
    np.random.set_state(
        (algorithm, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached)
    )
    if "torch_cpu" in value:
        import torch

        torch.set_rng_state(torch.tensor(value["torch_cpu"], dtype=torch.uint8))
        if "torch_cuda" in value:
            torch.cuda.set_rng_state_all(
                [torch.tensor(v, dtype=torch.uint8) for v in value["torch_cuda"]]
            )


def load_training_checkpoint(path):
    """Read the unified manifest before allocating any remote training client.

    Only the versioned JSON format is accepted. A bare PyTRIO URI has no cursor,
    optimizer identity or RNG progress and cannot provide complete continuation.
    Trainers validate its configuration/data identity before using its URIs.
    """
    if str(path).startswith("trio://"):
        raise ValueError(
            "Complete resume requires a local JSON manifest, not a bare weight URI."
        )
    with Path(path).expanduser().open(encoding="utf-8") as stream:
        payload = json.load(stream)
    required = {
        "format_version",
        "algorithm",
        "identity",
        "identity_sha256",
        "components",
        "state",
        "runtime",
        "rng",
        "loop",
        "reporting",
    }
    if isinstance(payload, dict) and payload.get("format_version", 1) >= 2:
        required.add("schedulers")
    if (
        not isinstance(payload, dict)
        or set(payload) != required
        or type(payload["format_version"]) is not int
        or payload["format_version"] not in (1, 2, FORMAT_VERSION)
    ):
        raise ValueError("Unsupported or incomplete training checkpoint manifest.")
    _json_bytes(payload)
    if (
        hashlib.sha256(_json_bytes(payload["identity"])).hexdigest()
        != payload["identity_sha256"]
    ):
        raise ValueError("Checkpoint configuration/data identity hash is invalid.")
    state = payload["state"]
    state_fields = {
        "global_step",
        "optimizer_steps",
        "data_cursor",
        "metrics",
        "checkpoint_path",
        "checkpoint_manifest_path",
    }
    if payload["algorithm"] == "ppo":
        state_fields |= {"critic_optimizer_steps", "critic_checkpoint_path"}
    elif payload["algorithm"] in {"opd", "opsd"}:
        state_fields.add("behavior_policy_version")
    # Playground export metadata is optional so older manifests remain loadable.
    if "sampler_checkpoint_path" in state:
        state_fields.add("sampler_checkpoint_path")
        sampler_path = state["sampler_checkpoint_path"]
        if sampler_path is not None and (not isinstance(sampler_path, str) or not sampler_path):
            raise ValueError("Checkpoint sampler URI must be non-empty text or null.")
    if set(state) != state_fields or not isinstance(state["metrics"], dict):
        raise ValueError("Checkpoint trainer state is incomplete.")
    for name in ("global_step", "optimizer_steps", "data_cursor"):
        if type(state.get(name)) is not int or state[name] < 0:
            raise ValueError(f"Checkpoint {name} must be a nonnegative integer.")
    if (
        state["optimizer_steps"] < state["global_step"]
        or state["data_cursor"] < state["global_step"]
    ):
        raise ValueError("Checkpoint optimizer/data progress precedes global_step.")
    for name, component in payload["components"].items():
        if (
            name not in {"actor", "critic"}
            or not isinstance(component.get("uri"), str)
            or not component["uri"]
        ):
            raise ValueError("Checkpoint component URI is invalid.")
        if (
            type(component.get("train_tokens")) is not int
            or component["train_tokens"] < 0
        ):
            raise ValueError("Checkpoint component token accounting is invalid.")
        sampler = component.get("sampler_checkpoint")
        if sampler is not None:
            if (
                name != "actor"
                or not isinstance(sampler, dict)
                or set(sampler) != {"uri", "step", "ttl_seconds"}
                or not isinstance(sampler["uri"], str)
                or not sampler["uri"]
                or (sampler["step"] is not None and (
                    type(sampler["step"]) is not int
                    or not 0 < sampler["step"] <= state["global_step"]
                ))
                or (sampler["ttl_seconds"] is not None and (
                    type(sampler["ttl_seconds"]) is not int or sampler["ttl_seconds"] < 1
                ))
            ):
                raise ValueError("Checkpoint sampler export metadata is invalid.")
            if state.get("sampler_checkpoint_path", sampler["uri"]) != sampler["uri"]:
                raise ValueError("Checkpoint sampler URI does not match trainer state.")
    if payload["format_version"] >= 2:
        if set(payload["schedulers"]) != set(payload["components"]):
            raise ValueError("Checkpoint scheduler components are incomplete.")
        for name, schedule in payload["schedulers"].items():
            counter = state[
                "critic_optimizer_steps" if name == "critic" else "optimizer_steps"
            ]
            if (
                set(schedule) != {"total_steps", "optimizer_steps", "last_lr"}
                or type(schedule["optimizer_steps"]) is not int
                or schedule["optimizer_steps"] != counter
            ):
                raise ValueError(
                    "Checkpoint scheduler counter does not match optimizer state."
                )
            total, rate = schedule["total_steps"], schedule["last_lr"]
            if total is not None and (type(total) is not int or total < 1):
                raise ValueError("Checkpoint scheduler horizon is invalid.")
            if (counter == 0 and rate is not None) or (
                counter > 0
                and (
                    type(rate) not in (int, float)
                    or not math.isfinite(rate)
                    or rate <= 0
                )
            ):
                raise ValueError("Checkpoint scheduler learning rate is invalid.")
    if (
        "actor" not in payload["components"]
        or "python" not in payload["rng"]
        or "numpy" not in payload["rng"]
    ):
        raise ValueError("Checkpoint actor or RNG state is missing.")
    reporting_fields = {
        "_window",
        "_second_moments",
        "_extrema",
        "_latest",
        "_last_step",
    }
    reporting = set(payload["reporting"])
    if reporting not in (
        reporting_fields,
        reporting_fields | {"_histogram_window"},
    ) or set(payload["loop"]) != {
        "kind",
        "identity",
        "state",
    }:
        raise ValueError("Checkpoint reporting or loop progress is incomplete.")
    required_runtime = {
        "sft": {"_last_eval_step", "_train_tokens"},
        "dpo": {
            "_last_eval_step",
            "_total_tokens",
            "_total_pairs",
            "_sample_input_tokens",
            "_sample_output_tokens",
        },
        "opd": {
            "_last_eval_step",
            "_total_tokens",
            "_sampling_seed_offset",
            "_sample_input_tokens",
            "_sample_output_tokens",
        },
        "opsd": {
            "_last_eval_step",
            "_total_tokens",
            "_sampling_seed_offset",
            "_sample_input_tokens",
            "_sample_output_tokens",
        },
        "ppo": {
            "_last_eval_step",
            "_next_group",
            "_sample_input_tokens",
            "_sample_output_tokens",
            "_eval_sample_input_tokens",
            "_eval_sample_output_tokens",
        },
    }
    if (
        payload["algorithm"] not in required_runtime
        or set(payload["runtime"]) != required_runtime[payload["algorithm"]]
    ):
        raise ValueError(
            "Checkpoint token, seed or evaluation counters are incomplete."
        )
    for name, value in payload["runtime"].items():
        if name == "_last_eval_step" and value is None:
            continue
        if type(value) is not int or value < 0:
            raise ValueError(
                "Checkpoint runtime counters must be nonnegative integers."
            )
    last_eval = payload["runtime"]["_last_eval_step"]
    if last_eval is not None and last_eval > state["global_step"]:
        raise ValueError("Checkpoint evaluation progress exceeds global_step.")
    if payload["components"]["actor"]["uri"] != state.get("checkpoint_path"):
        raise ValueError("Checkpoint actor URI does not match trainer state.")
    # Validate RNG payloads with isolated generators. Never mutate process RNG
    # state or create a remote run merely to discover a corrupt local record.
    import numpy as np

    random.Random().setstate(_tuple_tree(payload["rng"]["python"]))
    algorithm, keys, position, has_gauss, cached = payload["rng"]["numpy"]
    np.random.RandomState().set_state(
        (algorithm, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached)
    )
    if "torch_cpu" in payload["rng"]:
        import torch

        torch.Generator().set_state(
            torch.tensor(payload["rng"]["torch_cpu"], dtype=torch.uint8)
        )
    sampler = payload["components"]["actor"].get("sampler_checkpoint")
    if sampler is not None:
        state["sampler_checkpoint_path"] = sampler["uri"]
    return payload


def training_limit(config, step, stop_after_step=None):
    """Resolve the update ceiling for this call and any requested pause.

    A pause skips final-only evaluation/sampling, so a resumed run observes the
    same evaluation and RNG schedule as an uninterrupted run targeting N steps.
    Epoch targets end at a data boundary, so max_steps is ignored in that mode.
    A stop_after_step remains a per-call pause point within the epoch target.
    """
    if stop_after_step is not None:
        if type(stop_after_step) is not int or stop_after_step <= step:
            raise ValueError("stop_after_step must exceed the completed global_step.")
        if (
            config.epochs is None
            and config.max_steps is not None
            and stop_after_step > config.max_steps
        ):
            raise ValueError("stop_after_step cannot exceed max_steps.")
    limit = stop_after_step if stop_after_step is not None else (
        None if config.epochs is not None else config.max_steps
    )
    paused = stop_after_step is not None and (
        config.epochs is not None
        or config.max_steps is None
        or stop_after_step < config.max_steps
    )
    return limit, paused


class TrainingCheckpoint:
    """Pair complete optimizer snapshots with one atomic local runtime record.

    Disabled by default for compatibility with streaming/remote-only recipes.
    Enabling state_dir or resume_from requires finite, stable random-access
    datasets. The manifest is published only after remote saves and local
    bookkeeping succeed. Partial updates and failed actor/critic saves leave
    the preceding manifest usable. New files are published without replacement;
    a run can atomically refresh its own manifests. Portability requires copying
    the JSON and retaining remote URIs.
    """

    def __init__(self, config, algorithm, train_dataset, eval_dataset, *, identity):
        # Resolve once from the original training plan, never from remaining
        # rows or remaining steps after a restart. This also rejects unknown
        # decay horizons before any trainer allocates a remote client.
        self.optimizer_horizons = optimizer_horizons(config, train_dataset)
        self.enabled = bool(
            config.checkpoint.state_dir or config.checkpoint.resume_from
        )
        # Keep the same validated naming inputs for lazy clients and every save.
        # Dataset objects and other trainer dependencies need not be copied.
        self.config = copy.copy(config)
        self.config.pytrio = copy.deepcopy(config.pytrio)
        self.config.checkpoint = copy.deepcopy(config.checkpoint)
        self.config.pytrio.__post_init__()
        self.config.checkpoint.__post_init__()
        self.algorithm = algorithm
        self.loaded = None
        self.bootstrap_uri = None
        self.remote_resume_step = None
        self.weights_uri = config.checkpoint.weights_from
        self.started = False
        self.in_train_loop = False
        self.saved_step = None
        self.loop_owner = None
        self.loop = {"kind": "trainer", "identity": {}, "state": {}}
        self.bound = False
        self.publication_deferred = False
        self.rollout_schedule = self._resolve_rollout_schedule(
            config, None, config.checkpoint.resume_from
        )
        if config.checkpoint.resume_from:
            if config.checkpoint.resume_from.startswith("trio://"):
                saved_algorithm, self.remote_resume_step = training_checkpoint_uri(
                    config.checkpoint.resume_from
                )
                if saved_algorithm != algorithm:
                    raise ValueError(
                        f"Train checkpoint algorithm {saved_algorithm!r} does not "
                        f"match {algorithm!r}."
                    )
                self.bootstrap_uri = config.checkpoint.resume_from
            else:
                self.loaded = load_training_checkpoint(config.checkpoint.resume_from)
                if algorithm == "ppo" and self.loaded["algorithm"] == "ppo":
                    saved_strategy = self.loaded["identity"].get("ppo_partition_strategy")
                    # An unversioned actor-only run already used group partitions.
                    # An old critic used trajectory partitions: equal minibatch
                    # counts alone cannot establish equivalent continuation.
                    legacy_actor_only = (
                        saved_strategy is None
                        and "critic" not in self.loaded["components"]
                    )
                    if saved_strategy != config.MINIBATCH_STRATEGY and not legacy_actor_only:
                        raise ValueError(
                            "Checkpoint PPO partition strategy is incompatible with "
                            "shared comparison-group partitions. Continue with the "
                            "original implementation, or start a new run from model "
                            "weights using checkpoint.weights_from."
                        )
        if not self.enabled:
            return
        if train_dataset is None:
            raise ValueError("Complete checkpoints require a training dataset.")
        values = asdict(config)
        # Automatic mode is text-equivalent for resumable runs: image SFT
        # recovery is rejected by the trainer. Retain pre-auto text identities.
        media = values["data"].get("media")
        if isinstance(media, dict) and media.get("enabled") is None:
            media["enabled"] = False
        # Preserve existing text-only resume identities after moving template
        # ownership. Media settings affect identity only when non-default.
        if values["data"].get("media") == {
            "enabled": False, "base_dir": None, "allow_remote": False,
        }:
            values["data"].pop("media")
        if algorithm != "sft" and values["data"].get("template_name") is None:
            values["data"].pop("template_name", None)
        if algorithm in {"ppo", "opd", "opsd"}:
            values["rollout"]["chat_template_kwargs"] = values["data"].pop("chat_template_kwargs")
        # Omitting the unselected conversation adapter preserves SFT identities
        # from before template_name existed; explicit formats affect training.
        if algorithm == "sft" and values["data"].get("template_name") is None:
            values["data"].pop("template_name", None)
        # Output destinations and save cadence do not affect optimization.
        # Resolved decay horizons are retained separately. Constant schedules
        # may extend the run; inferred decay horizons must remain unchanged.
        values.pop("checkpoint")
        values.pop("pytrio")
        reporting = values.pop("reporting")
        values.pop("output", None)
        values.pop("algorithm_name", None)
        values["logging_steps"] = reporting["logging_steps"]
        if config.epochs is not None:
            # max_steps is retained in the config preview but does not affect
            # either the epoch stop target or its resume identity.
            values["training"]["max_steps"] = None
        if algorithm == "ppo":
            # Resume identity describes effective behavior, not alias spelling.
            # Equality was validated before this deprecated field is omitted.
            values["critic"].pop("n_minibatches", None)
            manifest_loop = self.loaded["loop"] if self.loaded else None
            agent_manifest = bool(
                manifest_loop and manifest_loop.get("kind") == "agent"
            )
            if not agent_manifest:
                saved_rollout = None
                if self.loaded and self.loaded["algorithm"] == "ppo":
                    saved_config = self.loaded["identity"]["config"]
                    if "rollout" in saved_config and not isinstance(
                        saved_config["rollout"], dict
                    ):
                        raise ValueError(
                            f"Checkpoint rollout configuration is invalid: "
                            f"{config.checkpoint.resume_from}."
                        )
                    saved_rollout = saved_config.get("rollout", {})
                self.rollout_schedule = self._resolve_rollout_schedule(
                    config, saved_rollout, config.checkpoint.resume_from
                )
            rollout = values["rollout"]
            if agent_manifest:
                for name in self._ROLLOUT_SCHEDULE_FIELDS:
                    rollout.pop(name, None)
            else:
                rollout.update(self._schedule_identity(self.rollout_schedule))
        # Zero disables the opt-in objective and is semantically identical to
        # checkpoints written before this field existed. Omitting the default
        # keeps those manifests resumable while enabled runs still record the
        # coefficient as part of their exact optimization identity.
        actor = values.get("actor")
        if isinstance(actor, dict) and not actor.get("reference_kl_coef", 0.0):
            actor.pop("reference_kl_coef", None)
        self.identity = {
            "config": values,
            "clients": identity,
            "train_data": dataset_identity(train_dataset),
            "eval_data": dataset_identity(eval_dataset),
        }
        if algorithm == "ppo":
            self.identity["ppo_partition_strategy"] = config.MINIBATCH_STRATEGY
        _json_bytes(self.identity)
        if self.loaded:
            previous_identity = copy.deepcopy(self.loaded["identity"])
            previous_config = previous_identity["config"]
            if algorithm == "ppo" and self.loaded["algorithm"] == "ppo":
                # Only the verified legacy actor-only case can lack a strategy;
                # the early compatibility check rejected ambiguous critic state.
                previous_identity.setdefault(
                    "ppo_partition_strategy", config.MINIBATCH_STRATEGY,
                )
                previous_config.get("critic", {}).pop("n_minibatches", None)
            if algorithm == "ppo" and self.loaded["loop"]["kind"] == "agent":
                previous_rollout = previous_config.get("rollout")
                current_rollout = self.identity["config"].get("rollout")
                if isinstance(previous_rollout, dict):
                    for name in self._ROLLOUT_SCHEDULE_FIELDS:
                        previous_rollout.pop(name, None)
                if isinstance(current_rollout, dict):
                    for name in self._ROLLOUT_SCHEDULE_FIELDS:
                        current_rollout.pop(name, None)
            elif algorithm == "ppo" and self.loaded["algorithm"] == "ppo":
                previous_rollout = previous_config.get("rollout")
                if isinstance(previous_rollout, dict):
                    previous_rollout.update(
                        self._schedule_identity(self.rollout_schedule)
                    )
            if (
                "logging_step" in previous_config
                and "logging_steps" not in previous_config
            ):
                # Reporting cadence was renamed without changing its behavior.
                # Normalize the historical identity after its stored hash has
                # been verified so old complete checkpoints remain resumable.
                previous_config["logging_steps"] = previous_config.pop(
                    "logging_step"
                )
            if self.loaded["format_version"] == 1:
                # P0-02 manifests describe constant LR without a scheduler
                # module. Normalize only that historical default; changing LR
                # or introducing warmup/decay during resume remains a mismatch.
                old_config = previous_identity["config"]
                optimizers = [old_config["optimizer"]]
                if "critic" in old_config:
                    optimizers.append(old_config["critic"]["optimizer"])
                for optimizer in optimizers:
                    optimizer.setdefault(
                        "scheduler",
                        {
                            "type": "constant",
                            "warmup_steps": 0,
                            "total_steps": None,
                            "min_lr": None,
                        },
                    )
            # Versions 1 and 2 predate the public epoch target. Their stored
            # identity hash was checked above, so its absent field means null.
            previous_training = previous_identity["config"].setdefault(
                "training", {}
            )
            previous_training.setdefault("epochs", None)
            if "max_steps" not in previous_training:
                # Older manifests intentionally omitted the total update
                # target. Preserve their historical resume behavior while new
                # manifests include it in the training-plan identity.
                previous_training["max_steps"] = self.identity["config"][
                    "training"
                ]["max_steps"]
            if self.loaded["algorithm"] != algorithm or previous_identity != json.loads(
                _json_bytes(self.identity)
            ):
                raise ValueError(
                    "Checkpoint configuration, model, optimizer or dataset identity does not match."
                )
            expected = (
                {"actor", "critic"}
                if getattr(config, "use_critic", False)
                else {"actor"}
            )
            if set(self.loaded["components"]) != expected:
                raise ValueError(
                    "Checkpoint actor/critic components do not match the configuration."
                )
            expected_schedules = self._scheduler_states(self.loaded["state"])
            if self.loaded["format_version"] == 1:
                for name in expected:
                    optimizer = (
                        config.critic.optimizer
                        if name == "critic"
                        else config.optimizer
                    )
                    if (
                        optimizer.scheduler.type != "constant"
                        or optimizer.scheduler.warmup_steps
                    ):
                        raise ValueError(
                            "Version 1 checkpoints require constant LR without warmup."
                        )
            else:
                for name, schedule in expected_schedules.items():
                    previous = self.loaded["schedulers"][name]
                    lr_matches = (
                        previous["last_lr"] is schedule["last_lr"]
                        if schedule["last_lr"] is None
                        else math.isclose(
                            previous["last_lr"],
                            schedule["last_lr"],
                            rel_tol=1e-12,
                            abs_tol=1e-15,
                        )
                    )
                    if (
                        previous["total_steps"] != schedule["total_steps"]
                        or not lr_matches
                    ):
                        raise ValueError(
                            "Checkpoint scheduler horizon or LR does not match the original training plan."
                        )
            if "critic" in expected and (
                self.loaded["components"]["critic"]["uri"]
                != self.loaded["state"].get("critic_checkpoint_path")
                or self.loaded["state"].get("critic_optimizer_steps", -1) < 0
                or self.loaded["components"]["critic"]["uri"]
                == self.loaded["components"]["actor"]["uri"]
            ):
                raise ValueError(
                    "Checkpoint critic optimizer state is missing or inconsistent."
                )
            if train_dataset is None:
                raise ValueError("Checkpoint training dataset is missing.")
            if (
                config.epochs is None
                and config.max_steps is not None
                and config.max_steps < self.loaded["state"]["global_step"]
            ):
                raise ValueError("max_steps cannot precede the restored global_step.")
        elif self.remote_resume_step is not None:
            if algorithm == "ppo" and config.dynamic_sampling:
                raise ValueError(
                    "A PyTRIO Train URI cannot restore the data cursor for dynamic sampling. "
                    "Use a local resume manifest instead."
                )
            if algorithm == "ppo" and config.ppo_n_minibatches > 1:
                raise ValueError(
                    "A PyTRIO Train URI has no reliable PPO optimizer_steps counter: "
                    "active prompt groups can reduce the actual minibatch count. "
                    "Use a complete local resume manifest to restore actual optimizer "
                    "counts and keep the learning rate continuous."
                )
            one_pass_steps = (
                None
                if train_dataset is None
                else num_batches(train_dataset, config.batch_size)
            )
            requires_replay = (
                config.epochs is not None and config.epochs > 1
            ) or (
                config.epochs is None
                and config.max_steps is not None
                and (
                    one_pass_steps is None
                    or config.max_steps > one_pass_steps
                )
            )
            if requires_replay:
                raise ValueError(
                    "A PyTRIO Train URI cannot restore the data cursor for replayed training. "
                    "Use a local resume manifest instead."
                )
            if (
                config.epochs is None
                and config.max_steps is not None
                and config.max_steps < self.remote_resume_step
            ):
                raise ValueError("max_steps cannot precede the restored global_step.")
        self.directory = (
            Path(config.checkpoint.state_dir).expanduser()
            if config.checkpoint.state_dir
            else (
                Path(config.checkpoint.resume_from).expanduser().parent
                if self.loaded
                else Path("output/checkpoints")
            )
        )
        self._published_paths: set[Path] = set()
        self._run_directory_bound = False

    def bind_run_directory(
        self, run_dir: str | Path | None, *, state_dir: Path | None = None,
    ) -> None:
        """Use the same version for local state as for run artifacts."""

        if not self.enabled or self._run_directory_bound:
            return
        directory = state_dir or run_state_directory(
            self.config,
            Path(run_dir) if run_dir is not None else None,
            allocate=True,
        )
        if self.enabled and directory is not None:
            self.directory = directory
        self._run_directory_bound = True

    _ROLLOUT_SCHEDULE_FIELDS = (
        "async_rollouts",
        "rollout_prefetch_capacity",
        "max_policy_staleness",
    )

    @classmethod
    def _resolve_rollout_schedule(cls, config, saved_rollout, manifest_path):
        """Resolve ordinary PPO scheduling against a verified saved identity."""

        if not hasattr(config, "rollout") or not hasattr(
            config.rollout, "async_rollouts"
        ):
            return False, 1, 0
        rollout = config.rollout
        explicit_mode = rollout.async_rollouts
        if explicit_mode is not None and not isinstance(explicit_mode, bool):
            raise ValueError("rollout.async_rollouts must be a bool or null.")
        for name, minimum in (
            ("rollout_prefetch_capacity", 1),
            ("max_policy_staleness", 0),
        ):
            value = getattr(rollout, name)
            if value is not None and (
                type(value) is not int or value < minimum
            ):
                raise ValueError(f"rollout.{name} must be an integer >= {minimum}.")

        saved_mode = None
        if saved_rollout is not None:
            if not isinstance(saved_rollout, dict):
                raise ValueError(
                    f"Checkpoint rollout configuration is invalid: {manifest_path}."
                )
            present = [name in saved_rollout for name in cls._ROLLOUT_SCHEDULE_FIELDS]
            if any(present) and not all(present):
                raise ValueError(
                    f"Checkpoint rollout schedule is incomplete: {manifest_path}."
                )
            if all(present):
                saved_mode = saved_rollout["async_rollouts"]
                capacity = saved_rollout["rollout_prefetch_capacity"]
                staleness = saved_rollout["max_policy_staleness"]
                if (
                    type(saved_mode) is not bool
                    or type(capacity) is not int
                    or capacity < 1
                    or type(staleness) is not int
                    or staleness < 0
                ):
                    raise ValueError(
                        f"Checkpoint rollout schedule is invalid: {manifest_path}."
                    )
                if saved_mode and (capacity != 1 or staleness != 1):
                    raise ValueError(
                        f"Checkpoint asynchronous rollout schedule is invalid: {manifest_path}."
                    )
            else:
                # Manifests written before rollout scheduling are synchronous.
                saved_mode = False

        if (
            saved_mode is not None
            and explicit_mode is not None
            and explicit_mode != saved_mode
        ):
            raise ValueError(
                f"Checkpoint {manifest_path} saved async_rollouts={saved_mode}, "
                f"but the explicit value is {explicit_mode}."
            )
        enabled = (
            saved_mode
            if explicit_mode is None and saved_mode is not None
            else bool(explicit_mode)
        )
        capacity = rollout.rollout_prefetch_capacity
        staleness = rollout.max_policy_staleness
        if enabled and (
            (capacity is not None and capacity != 1)
            or (staleness is not None and staleness != 1)
        ):
            raise ValueError(
                "Asynchronous rollouts require rollout_prefetch_capacity=1 "
                "and max_policy_staleness=1."
            )
        return enabled, 1, 1 if enabled else 0

    @classmethod
    def _schedule_identity(cls, schedule):
        """Return the canonical effective values persisted in PPO identity."""

        return dict(zip(cls._ROLLOUT_SCHEDULE_FIELDS, schedule, strict=True))

    def bootstrap_remote_optimizer(self, uri: str) -> None:
        """Use one legacy remote optimizer snapshot before local manifests exist."""
        if self.weights_uri:
            raise ValueError(
                "Remote optimizer bootstrap cannot be combined with sampler weights."
            )
        if not self.enabled or self.loaded is not None or self.started:
            raise ValueError(
                "Remote optimizer bootstrap requires a new enabled checkpoint manager."
            )
        if not isinstance(uri, str) or not uri.startswith("trio://"):
            raise ValueError("Remote optimizer bootstrap requires a trio:// URI.")
        self.bootstrap_uri = uri

    def _scheduler_states(self, state):
        """Pair each component's schedule with its acknowledged optimizer count."""
        result = {
            "actor": scheduler_state(
                self.config.optimizer,
                state["optimizer_steps"],
                self.optimizer_horizons["actor"],
            )
        }
        if "critic" in self.optimizer_horizons:
            result["critic"] = scheduler_state(
                self.config.critic.optimizer,
                state["critic_optimizer_steps"],
                self.optimizer_horizons["critic"],
            )
        return result

    def bind_loop(self, kind="trainer", *, identity=None, owner=None):
        """Validate the application loop as well as the underlying PPO config."""
        if not self.enabled:
            return
        if self.remote_resume_step is not None and kind != "trainer":
            raise ValueError(
                "PyTRIO Train checkpoint URIs cannot restore Agent loop state. "
                "Use a local resume manifest."
            )
        current = {
            "kind": kind,
            "identity": json.loads(_json_bytes(_loop_identity(identity or {}, kind))),
            "state": {},
        }
        if self.loaded and (
            self.loaded["loop"]["kind"] != current["kind"]
            or _loop_identity(self.loaded["loop"]["identity"], kind) != current["identity"]
        ):
            raise ValueError(
                "Checkpoint execution loop or agent configuration does not match."
            )
        self.loop, self.loop_owner, self.bound = current, owner, True
        if self.loaded and owner is not None:
            owner.restore_checkpoint_state(self.loaded["loop"]["state"])

    def _client_request(self, component, kwargs):
        """Use the same run metadata for fresh, resumed and weights-only clients."""
        metadata = self.config.pytrio.training_run.metadata_kwargs()
        if self.loaded:
            path = self.loaded["components"][component]["uri"]
        elif component == "actor":
            path = self.bootstrap_uri
        else:
            # Remote actor checkpoints and sampler exports carry no critic.
            path = None
        if path:
            return "create_training_client_from_state_with_optimizer", {"path": path, **metadata}
        if self.weights_uri and component == "actor":
            return "create_training_client_from_state", {"path": self.weights_uri, **metadata}
        return "create_lora_training_client", {**kwargs, **metadata}

    def create_client(self, service, **kwargs):
        method, options = self._client_request("actor", kwargs)
        self._check_sampler_factory(service, method)
        try:
            model = kwargs.get("base_model")
            rank = kwargs.get("rank")
            if isinstance(model, str):
                if rank is not None:
                    validate_training_rank(model, rank)
                capability = validate_operation_sync(service, model, "training")
                validate_trainer_config_capability(
                    self.config, capability, model,
                    component={"opd": "student", "opsd": "student", "dpo": "policy"}.get(getattr(self, "algorithm", None), "actor"),
                )
            if method == "create_lora_training_client":
                client = service.create_lora_training_client(**options)
            else:
                client = call(service, method, **options)
            if isinstance(model, str):
                bind_client(client, service, model, "training")
            return client
        except PyTrioError as error:
            self._attach_client_error_context(error, "actor", kwargs)
            raise

    async def create_client_async(self, service, *, component="actor", **kwargs):
        method, options = self._client_request(component, kwargs)
        self._check_sampler_factory(service, method, asynchronous=True)
        try:
            model = kwargs.get("base_model")
            rank = kwargs.get("rank")
            if isinstance(model, str):
                if rank is not None:
                    validate_training_rank(model, rank)
                capability = await validate_operation(service, model, "training")
                validate_trainer_config_capability(self.config, capability, model, component=component)
            client = await call_async(service, method, **options)
            if isinstance(model, str):
                bind_client(client, service, model, "training")
            return client
        except PyTrioError as error:
            self._attach_client_error_context(error, component, kwargs)
            raise

    @staticmethod
    def _attach_client_error_context(error, component, kwargs):
        """Keep SDK diagnostics and add the requested model/rank on rejection."""
        error.details = {
            **error.details,
            "triotune_training_request": {
                "component": component,
                "model": kwargs.get("base_model"),
                "rank": kwargs.get("rank"),
            },
        }

    def _check_sampler_factory(self, service, method, *, asynchronous=False):
        if not self.weights_uri or method != "create_training_client_from_state":
            return
        available = callable(getattr(service, method, None))
        if asynchronous:
            available = available or callable(getattr(service, f"{method}_async", None))
        if not available:
            try:
                installed = version("pytrio")
            except PackageNotFoundError:
                installed = "unknown"
            raise RuntimeError(
                f"checkpoint.weights_from requires PyTRIO's {method}() factory; "
                f"installed PyTRIO version: {installed}."
            )

    def restore(self, trainer):
        """Rehydrate local counters after algorithm/client construction completes."""
        if not self.loaded and self.remote_resume_step is None:
            return
        if self.remote_resume_step is not None:
            step = self.remote_resume_step
            optimizer_steps = step
            if self.algorithm == "ppo":
                # Bare URIs are accepted only with one actor minibatch; every
                # completed nonempty update then has exactly update_epochs steps.
                optimizer_steps *= trainer.args.actor.update_epochs
            trainer.state.global_step = step
            trainer.state.optimizer_steps = optimizer_steps
            trainer.state.data_cursor = min(
                len(trainer.train_dataset), step * trainer.args.batch_size
            )
            trainer.state.checkpoint_path = self.bootstrap_uri
            self.saved_step = step
            actor = getattr(trainer, "_actor", None)
            if actor is not None:
                actor.optimizer_steps = optimizer_steps
            critic = getattr(trainer, "critic", None)
            if critic is not None:
                critic.global_step = step
            return
        self.saved_step = self.loaded["state"]["global_step"]
        for key, value in self.loaded["state"].items():
            setattr(trainer.state, key, copy.deepcopy(value))
        sampler = self.loaded["components"]["actor"].get("sampler_checkpoint")
        if sampler is not None:
            trainer._sampler_checkpoint.restore(sampler)
        for key, value in self.loaded["runtime"].items():
            if key in _RUNTIME_FIELDS:
                setattr(trainer, key, copy.deepcopy(value))
        actor = getattr(trainer, "_actor", None)
        if actor is not None:
            actor.optimizer_steps = trainer.state.optimizer_steps
            actor.train_tokens = self.loaded["components"]["actor"]["train_tokens"]
        critic = getattr(trainer, "critic", None)
        if "critic" in self.loaded["components"]:
            if critic is None:
                raise ValueError("Checkpoint requires a built-in trainable critic.")
            critic.optimizer_steps = trainer.state.critic_optimizer_steps
            critic.train_tokens = self.loaded["components"]["critic"]["train_tokens"]
            critic.global_step = trainer.state.global_step
            critic.checkpoint_path = trainer.state.critic_checkpoint_path
        self.reporter(trainer).load_state_dict(self.loaded["reporting"])

    @staticmethod
    def reporter(trainer):
        return (
            trainer._metrics_api
            if hasattr(trainer, "_metrics_api")
            else trainer._metrics
        )

    def begin(self):
        """Restore RNG once, immediately before the first resumed operation."""
        if not self.enabled or self.started:
            return
        if not self.bound:
            self.bind_loop()
        if self.loaded:
            restore_rng(self.loaded["rng"])
        elif self.config.seed is not None:
            import numpy as np

            random.seed(self.config.seed)
            np.random.seed(self.config.seed)
            if importlib.util.find_spec("torch") is not None:
                import torch

                torch.manual_seed(self.config.seed)
        self.started = True

    def rows(self, trainer, *, speculative=False):
        self.in_train_loop = True
        if not self.enabled:
            return iter(trainer.train_dataset)
        if speculative:
            return training_rows_from_cursor(
                trainer.train_dataset, trainer.state.data_cursor
            )
        return training_rows(trainer.train_dataset, trainer.state)

    def defer_publication(self, deferred: bool) -> None:
        """Hold local manifest writes until an async PPO batch is committed."""

        self.publication_deferred = deferred

    def require_training_loop(self):
        """Prevent manual steps from publishing an untracked dataset cursor."""
        if self.enabled and not self.in_train_loop:
            raise ValueError(
                "Complete checkpoint updates require train(); manual step() has no resumable data cursor."
            )

    def end(self):
        self.in_train_loop = False

    def evaluation_due(self, trainer, last_eval_step):
        """Replay an evaluation interrupted after a saved optimizer boundary."""
        config, step = trainer.args, trainer.state.global_step
        return trainer.eval_dataset is not None and (
            (config.eval_before_train and last_eval_step is None)
            or (
                self.enabled
                and step > 0
                and config.eval_steps > 0
                and step % config.eval_steps == 0
                and last_eval_step != step
            )
        )

    def needs_train_save(self, step: int) -> bool:
        """A restored or already acknowledged step needs no new Train snapshot."""
        return step > 0 and self.saved_step != step

    def needs_final_export(self, trainer) -> bool:
        """Retry missing exports from manifests, without guessing from a bare URI."""
        step = trainer.state.global_step
        if step == self.remote_resume_step:
            return False
        return trainer._sampler_checkpoint.due(step, final=True)

    def remote_saved(self, trainer, *, publish=True):
        """Mark the exact remote boundary eligible for local manifest refresh."""
        self.saved_step = trainer.state.global_step
        # AgentTrainingLoop still needs to commit candidate history and sample
        # accounting after PPOTrainer.step returns. Its update/finalization
        # boundary publishes the paired record once that bookkeeping is done.
        if not publish or self.loop_owner is not None:
            return None
        return self.publish(trainer)

    def publish(self, trainer):
        """Publish only a fully acknowledged actor/critic update boundary."""
        if not self.enabled or self.publication_deferred:
            return None
        if self.saved_step != trainer.state.global_step:
            return None
        # A bare actor URI has no matching critic state for a complete manifest.
        if (
            self.remote_resume_step == self.saved_step
            and getattr(trainer.args, "use_critic", False)
            and not trainer.state.critic_checkpoint_path
        ):
            return None
        if not self.bound:
            self.bind_loop()
        if not trainer.state.checkpoint_path:
            raise ValueError("Cannot publish runtime state without saved actor state.")
        state = asdict(trainer.state)
        # Optional exports belong to component metadata. Keep the historical
        # state schema so older Triotune loaders can still resume our manifests.
        sampler_path = state.pop("sampler_checkpoint_path", None)
        self.directory.mkdir(parents=True, exist_ok=True)
        target = (
            self.directory
            / f"{self.algorithm}-step-{trainer.state.global_step:08d}.json"
        )
        if (
            self.loaded is not None
            and trainer.state.global_step == self.loaded["state"]["global_step"]
            and target.resolve() == (
                Path(self.config.checkpoint.resume_from).expanduser().resolve()
            )
        ):
            # A resume already at its target reuses the source boundary. There
            # is no new update to publish and the source remains immutable.
            return str(target.resolve())
        state["checkpoint_manifest_path"] = str(target.resolve())
        actor = getattr(trainer, "_actor", None)
        components = {
            "actor": {
                "uri": trainer.state.checkpoint_path,
                "train_tokens": actor.train_tokens
                if actor
                else getattr(
                    trainer, "_train_tokens", getattr(trainer, "_total_tokens", 0)
                ),
            }
        }
        if sampler_path is not None:
            components["actor"]["sampler_checkpoint"] = (
                trainer._sampler_checkpoint.metadata(sampler_path)
            )
        if getattr(trainer.args, "use_critic", False):
            if not trainer.state.critic_checkpoint_path:
                raise ValueError(
                    "Cannot publish a PPO checkpoint without critic state."
                )
            components["critic"] = {
                "uri": trainer.state.critic_checkpoint_path,
                "train_tokens": trainer.critic.train_tokens,
            }
        loop = copy.deepcopy(self.loop)
        if self.loop_owner is not None:
            loop["state"] = self.loop_owner.checkpoint_state()
        payload = {
            "format_version": FORMAT_VERSION,
            "algorithm": self.algorithm,
            "identity": self.identity,
            "identity_sha256": hashlib.sha256(_json_bytes(self.identity)).hexdigest(),
            "components": components,
            "schedulers": self._scheduler_states(state),
            "state": state,
            "runtime": {
                key: getattr(trainer, key)
                for key in _RUNTIME_FIELDS
                if hasattr(trainer, key)
            },
            "rng": capture_rng(),
            "loop": loop,
            "reporting": self.reporter(trainer).state_dict(),
        }
        encoded = _json_bytes(payload)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=self.directory, prefix=".state-", delete=False
            ) as stream:
                temporary = Path(stream.name)
                stream.write(encoded + b"\n")
                stream.flush()
                os.fsync(stream.fileno())
            if target.resolve() in self._published_paths:
                # The same run may refresh exports/accounting at its boundary.
                os.replace(temporary, target)
            else:
                # Publish a complete new file without replacing another run's
                # manifest, including under an explicitly shared state path.
                try:
                    os.link(temporary, target)
                except FileExistsError as error:
                    raise FileExistsError(
                        f"Checkpoint manifest already exists: {target.resolve()}. "
                        "Use a new checkpoint.state_dir or enable output.add_version."
                    ) from error
            if hasattr(os, "O_DIRECTORY"):
                directory_fd = os.open(self.directory, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
            self._published_paths.add(target.resolve())
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        trainer.state.checkpoint_manifest_path = str(target.resolve())
        return str(target.resolve())
