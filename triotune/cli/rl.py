"""PPO-family CLI configuration and dispatch."""

from __future__ import annotations

import argparse
import asyncio
import importlib
import inspect
from collections.abc import Mapping

import yaml

from ..api.cli_args import PPOConfig
from ..dataset.sources import load_dataset_bundle
from ..trainer.rl_trainer import PPOTrainer
from ..trainer.rollout_pipeline import RolloutSchedule
from ..utils.checkpoint import (
    TrainingCheckpoint,
    load_training_checkpoint,
    training_limit,
)
from .config import (
    _config_path,
    _resolve_file_paths,
    _set_nested,
    load_settings,
    render_config,
)

SCHEDULE_FIELDS = TrainingCheckpoint._ROLLOUT_SCHEDULE_FIELDS
TRAIN_OPTIONS = {
    "base_model": (str, ("model", "name")),
    "lora_rank": (int, ("model", "lora_rank")),
    "batch_size": (int, ("training", "batch_size")),
    "max_steps": (int, ("training", "max_steps")),
    "seed": (int, ("training", "seed")),
    "learning_rate": (float, ("optimizer", "learning_rate")),
    "num_generations": (int, ("rollout", "num_generations")),
    "max_tokens": (int, ("rollout", "max_tokens")),
    "eval_steps": (int, ("evaluation", "steps")),
    "save_steps": (int, ("checkpoint", "save_every")),
    "sampler_save_steps": (int, ("checkpoint", "sampler", "save_every")),
    "state_dir": (str, ("checkpoint", "state_dir")),
    "resume_from": (str, ("checkpoint", "resume_from")),
    "output_dir": (str, ("output", "output_dir")),
    "run_name": (str, ("reporting", "run_name")),
}


def add_train_parser(subparsers, command, handler, *, options=None):
    command_parser = subparsers.add_parser(command)
    train = command_parser.add_subparsers(dest="action", required=True).add_parser(
        "train", help="Train a PPO-family policy."
    )
    train.add_argument("--config")
    train.add_argument(
        "--set", action="append", default=[], metavar="SECTION.KEY=VALUE"
    )
    train.add_argument("--print-config", action="store_true")
    train.add_argument("--stop-after-step", type=int)
    train.add_argument("--algorithm", default=argparse.SUPPRESS)
    train.add_argument(
        "--async-rollouts",
        action=argparse.BooleanOptionalAction,
        default=argparse.SUPPRESS,
        help=f"Enable or disable {command} rollout prefetch.",
    )
    for name in ("train_dataset", "valid_dataset", "dataset_info"):
        train.add_argument(
            "--" + name.replace("_", "-"), action="append", default=argparse.SUPPRESS
        )
    for name, (kind, _) in (TRAIN_OPTIONS | (options or {})).items():
        train.add_argument(
            "--" + name.replace("_", "-"), type=kind, default=argparse.SUPPRESS
        )
    train.set_defaults(command_handler=handler)


def resolve_settings(namespace, *, agent=False, options=None):
    """Apply YAML, repeated --set, then explicit flags."""
    path = _config_path(namespace)
    settings = {} if path is None else load_settings(path)
    if agent and "trainer" in settings:
        nested = settings.pop("trainer")
        if not isinstance(nested, dict) or nested.keys() & settings.keys():
            raise ValueError(
                "Nested trainer settings must be a mapping with unique sections."
            )
        settings.update(nested)
    if path is not None:
        _resolve_file_paths(
            settings,
            path.parent,
            extra_routes=(
                ("agent", "log_path"),
                ("output", "output_dir"),
                ("output", "root_dir"),
            ),
        )

    extension = "workflow" if agent else "reward"
    for override in namespace.set:
        key, separator, value = override.partition("=")
        route = key.split(".")
        if not separator or any(not part for part in route):
            raise ValueError(f"Expected --set SECTION.KEY=VALUE, got {override!r}.")
        _set_nested(settings, route, yaml.safe_load(value))

    for name, (_, route) in (TRAIN_OPTIONS | (options or {})).items():
        if hasattr(namespace, name):
            _set_nested(settings, route, getattr(namespace, name))
    for name in ("train_dataset", "valid_dataset", "dataset_info"):
        if hasattr(namespace, name):
            _set_nested(settings, ("data", name), getattr(namespace, name))
    if hasattr(namespace, "async_rollouts"):
        _set_nested(
            settings,
            ("agent" if agent else "rollout", "async_rollouts"),
            namespace.async_rollouts,
        )
    if hasattr(namespace, "algorithm"):
        settings["algorithm"] = namespace.algorithm

    rollout = settings.get("rollout", {})
    if not isinstance(rollout, Mapping):
        raise TypeError("rollout must be a mapping.")
    if set(settings) & set(SCHEDULE_FIELDS):
        raise ValueError(
            "Use the command's rollout schedule section for asynchronous settings."
        )
    if agent and set(rollout) & set(SCHEDULE_FIELDS):
        raise ValueError(
            "agent train accepts asynchronous settings under agent.*, not rollout.*."
        )
    if not agent and ("agent" in settings or "workflow" in settings):
        raise ValueError("rl train accepts asynchronous settings under rollout.*.")
    extension_settings = settings.pop(extension, None)
    agent_settings = settings.pop("agent", {}) if agent else {}
    algorithm = settings.pop("algorithm", "grpo")
    config = PPOConfig.for_algorithm(algorithm, **settings)
    if config.model is None:
        raise ValueError("Set model.name or --base-model.")
    return config, agent_settings, extension_settings


def factory_spec(settings, label):
    if not isinstance(settings, Mapping) or set(settings) - {"factory", "settings"}:
        raise ValueError(f"{label} requires a factory and optional settings mapping.")
    reference = settings.get("factory")
    if not isinstance(reference, str):
        raise TypeError(f"Set {label}.factory to module:callable.")
    module, _, symbol = reference.partition(":")
    if (
        not all(part.isidentifier() for part in module.split("."))
        or not symbol.isidentifier()
    ):
        raise ValueError(f"Set {label}.factory to module:callable.")
    kwargs = settings.get("settings", {})
    if not isinstance(kwargs, dict) or any(not isinstance(key, str) for key in kwargs):
        raise ValueError(f"{label}.settings must be a mapping with string keys.")
    return {"factory": reference, "settings": kwargs}


def import_factory(spec, **context):
    module, symbol = spec["factory"].split(":")
    factory = getattr(importlib.import_module(module), symbol)
    if not callable(factory):
        raise TypeError(f"{spec['factory']} must be callable.")
    kwargs = context | spec["settings"]
    inspect.signature(factory).bind(**kwargs)
    return factory, kwargs


def load_datasets(config):
    bundle = load_dataset_bundle(config.data, seed=config.training.seed)
    if bundle.train is None:
        raise ValueError("Set data.train_dataset or --train-dataset.")
    return bundle


def resolve_resume(config, kind):
    path = config.checkpoint.resume_from
    if not path:
        return None
    loaded = load_training_checkpoint(path)
    if loaded["algorithm"] != "ppo" or loaded["loop"]["kind"] != kind:
        raise ValueError(f"Checkpoint requires a different training command: {path}.")
    return loaded


def validate_stop(config, loaded, stop):
    step = loaded["state"]["global_step"] if loaded else 0
    training_limit(config, step, stop)


def run(namespace):
    config, _, settings = resolve_settings(namespace)
    loaded = resolve_resume(config, "trainer")
    saved = loaded["identity"]["config"].get("rollout", {}) if loaded else None
    enabled, capacity, age = TrainingCheckpoint._resolve_rollout_schedule(
        config, saved, config.checkpoint.resume_from
    )
    if enabled:
        PPOTrainer._validate_async_actor(config.actor)
    validate_stop(config, loaded, namespace.stop_after_step)
    reward = factory_spec(settings, "reward")
    if namespace.print_config:
        print(
            render_config(
                config,
                reward=reward,
                rollout_schedule=RolloutSchedule.resolve(enabled, capacity, age),
            )
        )
        return 0
    factory, kwargs = import_factory(reward)
    reward_fn = factory(**kwargs)
    if not callable(reward_fn):
        raise TypeError("reward.factory must return a reward callable.")
    bundle = load_datasets(config)
    trainer = PPOTrainer(
        args=config,
        train_dataset=bundle.train,
        eval_dataset=bundle.validation,
        reward_fn=reward_fn,
    )
    asyncio.run(trainer.train(stop_after_step=namespace.stop_after_step))
    return 0
