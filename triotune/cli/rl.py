"""PPO-family CLI configuration and dispatch."""

from __future__ import annotations

import argparse
import asyncio
import importlib
import inspect
from collections.abc import Mapping

import yaml

from ..api.cli_args import DPOConfig, OPDConfig, OPSDConfig, PPOConfig
from ..trainer.dpo_trainer import DPOTrainer
from ..trainer.opd_trainer import OPSDTrainer, OPDTrainer, resolve_teacher_topology
from ..trainer.opd.contracts import OPDTeacherGroup, OPDTeacherSpec
from ..trainer.rl_trainer import PPOTrainer
from ..trainer.rollout_pipeline import RolloutSchedule
from ..utils.checkpoint import (
    TrainingCheckpoint,
    load_training_checkpoint,
    training_checkpoint_uri,
    training_limit,
)
from .config import (
    PYTRIO_OPTION_ROUTES,
    REPORTING_OPTION_ROUTES,
    add_dataset_role_arguments,
    add_reporting_arguments,
    apply_dataset_role_overrides,
    set_training_option,
    pytrio_option_help,
    _boolean,
    _config_path,
    _positive_int,
    _resolve_file_paths,
    _set_nested,
    apply_overrides,
    load_settings,
    normalize_pytrio_options,
    report_training_paths,
    render_config,
)

from ..utils.cli.train_data import load_training_data

SCHEDULE_FIELDS = TrainingCheckpoint._ROLLOUT_SCHEDULE_FIELDS
TRAIN_OPTIONS = {
    **{key: (str, route) for key, route in PYTRIO_OPTION_ROUTES.items()},
    "base_model": (str, ("model", "name")),
    "lora_rank": (int, ("model", "lora_rank")),
    "trust_remote_code": (bool, ("model", "trust_remote_code")),
    "batch_size": (int, ("training", "batch_size")),
    "max_steps": (int, ("training", "max_steps")),
    "epochs": (_positive_int, ("training", "epochs")),
    "seed": (int, ("training", "seed")),
    "learning_rate": (float, ("optimizer", "learning_rate")),
    "eval_steps": (int, ("evaluation", "steps")),
    "eval_before_train": (bool, ("evaluation", "before_train")),
    "eval_after_train": (bool, ("evaluation", "after_train")),
    "eval_batch_size": (int, ("evaluation", "batch_size")),
    "eval_max_batches": (int, ("evaluation", "max_batches")),
    "split_dataset_ratio": (float, ("data", "split_dataset_ratio")),
    "save_steps": (int, ("checkpoint", "save_every")),
    "sampler_enabled": (bool, ("checkpoint", "sampler", "enabled")),
    "sampler_save_steps": (int, ("checkpoint", "sampler", "save_every")),
    "state_dir": (str, ("checkpoint", "state_dir")),
    "resume_from": (str, ("checkpoint", "resume_from")),
    "weights_from": (str, ("checkpoint", "weights_from")),
    "display_name": (str, ("checkpoint", "display_name")),
    "description": (str, ("checkpoint", "description")),
    "output_dir": (str, ("output", "output_dir")),
    "run_name": (str, ("reporting", "run_name")),
    "report_to": (str, ("reporting", "report_to")),
}


PPO_OPTIONS = {
    "reference_model": (str, ("reference", "name")),
    "num_generations": (int, ("rollout", "num_generations")),
    "max_tokens": (int, ("rollout", "max_tokens")),
    "eps_clip": (float, ("actor", "eps_clip")),
    "update_epochs": (int, ("actor", "update_epochs")),
    "kl_coef": (float, ("actor", "reference_kl_coef")),
    "critic_enabled": (bool, ("critic", "enabled")),
}
TEXT_PPO_OPTIONS = {
    "reward": (str, ("reward", "factory")),
    "temperature": (float, ("rollout", "temperature")),
    "top_p": (float, ("rollout", "top_p")),
}
DPO_OPTIONS = {
    "reference_model": (str, ("reference", "name")),
    "beta": (float, ("objective", "beta")),
    "max_length": (int, ("data", "max_length")),
}
OPD_OPTIONS = {
    "teacher_model": (str, ("teacher", "name")),
    "teacher_model_path": (str, ("teacher", "model_path")),
    "num_generations": (int, ("rollout", "num_generations")),
    "max_completion_length": (int, ("rollout", "max_completion_length")),
    "max_length": (int, ("rollout", "max_length")),
    "max_concurrent_sampling": (int, ("execution", "max_concurrent_sampling")),
    "max_concurrent_scoring": (int, ("execution", "max_concurrent_scoring")),
    "kl_coef": (float, ("objective", "kl_coef")),
    "importance_ratio_cap": (float, ("objective", "importance_ratio_cap")),
}
OPSD_OPTIONS = {
    "problem_key": (str, ("problem_key",)),
    "solution_key": (str, ("solution_key",)),
    "kl_coef": (float, ("objective", "kl_coef")),
    "importance_ratio_cap": (float, ("objective", "importance_ratio_cap")),
    "max_completion_length": (int, ("rollout", "max_completion_length")),
    "max_length": (int, ("rollout", "max_length")),
    "num_generations": (int, ("rollout", "num_generations")),
    "max_concurrent_sampling": (int, ("execution", "max_concurrent_sampling")),
    "max_concurrent_scoring": (int, ("execution", "max_concurrent_scoring")),
    "temperature": (float, ("rollout", "temperature")),
    "top_p": (float, ("rollout", "top_p")),
    "top_k": (int, ("rollout", "top_k")),
    "student_prompt_template": (str, ("student_prompt_template",)),
    "teacher_prompt_template": (str, ("teacher_prompt_template",)),
    "student_enable_thinking": (bool, ("student_enable_thinking",)),
    "teacher_enable_thinking": (bool, ("teacher_enable_thinking",)),
    "loss_type": (str, ("objective", "loss_type")),
}
DATA_OPTIONS = ("train_dataset", "valid_dataset", "dataset_info", "dataset_columns")


def _algorithm_options(algorithm, *, agent):
    if algorithm == "dpo":
        return DPO_OPTIONS
    if algorithm == "opd":
        if agent:
            return {name: route for name, route in OPD_OPTIONS.items()
                    if name not in {"max_completion_length", "max_concurrent_sampling"}}
        return OPD_OPTIONS
    if algorithm == "opsd" and not agent:
        return OPSD_OPTIONS
    return PPO_OPTIONS if agent else PPO_OPTIONS | TEXT_PPO_OPTIONS


def _settings_file(namespace, *, agent):
    path = _config_path(namespace)
    settings = {} if path is None else load_settings(path)
    if agent and "trainer" in settings:
        nested = settings.pop("trainer")
        if not isinstance(nested, dict) or nested.keys() & settings.keys():
            raise ValueError(
                "Nested trainer settings must be a mapping with unique sections."
            )
        settings.update(nested)
    normalize_pytrio_options(settings)
    if path is not None:
        _resolve_file_paths(settings, path.parent, extra_routes=(("agent", "log_path"),))
    return settings


def _selected_algorithm(value):
    if isinstance(value, Mapping):
        value = value.get("name")
    if not isinstance(value, str):
        raise ValueError("algorithm must be a name.")
    return value


def selected_train_algorithm(argv):
    """Read selection flags first so train help and parsing use one algorithm schema."""
    args = list(argv)
    if args and args[0] == "--debug":
        args = args[1:]
    if len(args) < 2 or args[0] not in {"rl", "agent"} or args[1] != "train":
        return "grpo"
    selection = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    selection.add_argument("--algorithm")
    selection.add_argument("--config")
    selection.add_argument("--set", action="append", default=[])
    namespace, _ = selection.parse_known_args(args[2:])
    if namespace.algorithm is not None:
        return namespace.algorithm
    settings = _settings_file(namespace, agent=args[0] == "agent")
    apply_overrides(settings, [item for item in namespace.set if item.partition("=")[0] in {"algorithm", "algorithm.name"}])
    return _selected_algorithm(settings.get("algorithm", "grpo"))


def add_train_parser(actions, handler, *, agent=False, options=None, algorithm="grpo"):
    """Register common and selected algorithm options on the train action."""
    algorithms = (*PPOConfig.ALGORITHMS, "opd") if agent else (*PPOConfig.ALGORITHMS, "dpo", "opd", "opsd")
    train = actions.add_parser(
        "train", help="Train a policy.", allow_abbrev=False,
        epilog="Select an algorithm with --algorithm NAME before --help to see its options.",
    )
    train.add_argument("--config")
    train.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE")
    train.add_argument("--print-config", action="store_true")
    train.add_argument("--stop-after-step", type=int)
    train.add_argument("--algorithm", choices=algorithms, default=argparse.SUPPRESS)
    if algorithm in PPOConfig.ALGORITHMS:
        train.add_argument("--async-rollouts", action="store_true",
                           default=argparse.SUPPRESS, help="Enable asynchronous rollout prefetch.")
    for name in DATA_OPTIONS:
        if name == "dataset_columns":
            train.add_argument(
                "--dataset-columns", type=yaml.safe_load, default=argparse.SUPPRESS,
                help="Map source columns to OPSD fields, for example '{question: problem, answer: solution}'.",
            )
        else:
            train.add_argument("--" + name.replace("_", "-"), action="append", default=argparse.SUPPRESS)
    add_dataset_role_arguments(train, train_split_flag="--dataset-split")
    add_reporting_arguments(train)
    for name, (kind, _) in (TRAIN_OPTIONS | _algorithm_options(algorithm, agent=agent) | (options or {})).items():
        arguments = {"type": _boolean, "metavar": "{true,false}"} if kind is bool else {"type": kind}
        if name in PYTRIO_OPTION_ROUTES:
            arguments.update(metavar="TEXT", help=pytrio_option_help(name))
        elif name in {"display_name", "description"}:
            arguments.update(
                metavar="TEXT",
                help=f"{name.replace('_', ' ').capitalize()} for the PyTRIO session and saved checkpoints.",
            )
        elif name == "sampler_enabled":
            arguments["help"] = "Enable or disable persistent sampler weight exports."
        elif name == "sampler_save_steps":
            arguments["help"] = (
                "Export sampler weights every N updates and at successful completion. "
                "Use 0 to export only at completion when sampler exports are enabled."
            )
        elif name in {"temperature", "top_p"} and algorithm in PPOConfig.ALGORITHMS:
            arguments["help"] = "PPO-family text rollouts require a value of 1.0."
        elif name == "epochs":
            arguments["help"] = "Complete training data passes. Takes precedence over --max-steps."
        train.add_argument("--" + name.replace("_", "-"), default=argparse.SUPPRESS,
                           **arguments)
    train.set_defaults(command_handler=handler)


def resolve_settings(namespace, *, agent=False, options=None):
    """Apply YAML, repeated --set, then explicit flags."""
    settings = _settings_file(namespace, agent=agent)
    apply_overrides(settings, namespace.set)
    algorithm = _selected_algorithm(getattr(namespace, "algorithm", settings.pop("algorithm", "grpo")))
    allowed = (*PPOConfig.ALGORITHMS, "opd") if agent else (*PPOConfig.ALGORITHMS, "dpo", "opd", "opsd")
    if algorithm not in allowed:
        raise ValueError(f"Unsupported training algorithm {algorithm!r}. Choose from {', '.join(allowed)}.")
    extension = "workflow" if agent else "reward"

    for name, route in REPORTING_OPTION_ROUTES.items():
        if hasattr(namespace, name):
            set_training_option(settings, route, getattr(namespace, name))
    for name, (_, route) in (TRAIN_OPTIONS | _algorithm_options(algorithm, agent=agent) | (options or {})).items():
        if hasattr(namespace, name):
            set_training_option(settings, route, getattr(namespace, name))
    for name in DATA_OPTIONS:
        if hasattr(namespace, name):
            _set_nested(settings, ("data", name), getattr(namespace, name))
    apply_dataset_role_overrides(settings, namespace)
    reporting = settings.get("reporting", {})
    if isinstance(reporting, dict) and reporting.get("report_to") == "none":
        reporting["report_to"] = None
    if hasattr(namespace, "async_rollouts"):
        _set_nested(settings, ("agent" if agent else "rollout", "async_rollouts"),
                    namespace.async_rollouts)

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
    opd_options = {}
    if algorithm == "dpo":
        config = DPOConfig(**settings)
    elif algorithm == "opsd":
        config = OPSDConfig(**settings)
    elif algorithm == "opd":
        for key in ("teachers", "teacher_groups", "teacher_group_key", "teacher_group"):
            if key in settings:
                opd_options[key] = settings.pop(key)
        config = OPDConfig(**settings)
        opd_options = resolve_opd_options(config, opd_options, agent=agent)
    else:
        config = PPOConfig.for_algorithm(algorithm, **settings)
    if algorithm in {"dpo", "opd"} and not agent and extension_settings is not None:
        raise ValueError(f"{algorithm} does not consume a reward factory.")
    if config.model is None:
        raise ValueError("Set model.name or --base-model.")
    return config, agent_settings, extension_settings, opd_options


def resolve_opd_options(config, settings, *, agent):
    """Validate optional OPD teacher topology and the selected Agent group."""
    teacher = config.teacher
    teachers = settings.get("teachers")
    groups = settings.get("teacher_groups")
    if "teachers" in settings:
        if teacher is not None or not isinstance(teachers, list):
            raise ValueError("Use either a single teacher or a teachers list.")
        teachers = [OPDTeacherSpec(**item) for item in teachers]
    if "teacher_groups" in settings:
        if not isinstance(groups, list):
            raise TypeError("teacher_groups must be a list.")
        groups = [OPDTeacherGroup(**item) for item in groups]
    _, resolved_groups = resolve_teacher_topology(
        teacher.name if teacher else None, teacher.model_path if teacher else None, teachers, groups
    )
    names = {group.name for group in resolved_groups}
    key = settings.get("teacher_group_key", "teacher_group")
    if not isinstance(key, str) or not key.strip():
        raise ValueError("teacher_group_key must be a non-empty string.")
    if (agent and "teacher_group_key" in settings) or (not agent and "teacher_group" in settings):
        raise ValueError("teacher_group is for Agent OPD; teacher_group_key is for prompt OPD.")
    group = settings.get("teacher_group", "default" if "default" in names else (
        resolved_groups[0].name if len(resolved_groups) == 1 else None
    ))
    if agent and (not isinstance(group, str) or group not in names):
        raise ValueError("Select a configured teacher_group for Agent OPD.")
    return {
        "trainer": {"teachers": teachers, "teacher_groups": groups,
                    **({} if agent else {"teacher_group_key": key.strip()})},
        "teacher_group": group,
        "names": names,
        "display": {key: value for key, value in settings.items()},
    }


def _run_preference_or_distillation(namespace, config, opd_options):
    """Run DPO, prompt OPD or sampled-token OPSD with its own trainer."""
    is_opsd = isinstance(config, OPSDConfig)
    is_opd = isinstance(config, OPDConfig) and not is_opsd
    algorithm = "opsd" if is_opsd else "opd" if is_opd else "dpo"
    stop = namespace.stop_after_step
    loaded = resolve_resume(config, "trainer", algorithm=algorithm)
    validate_stop(config, loaded, stop)
    if namespace.print_config:
        print(render_config(config, algorithm=algorithm, **opd_options.get("display", {})))
        return 0
    report_training_paths(namespace, config)
    trainer_options = {} if is_opsd else opd_options.get("trainer", {})
    bundle = load_training_data(
        config, algorithm=algorithm, teacher_groups=opd_options.get("names"),
        teacher_group_key=trainer_options.get("teacher_group_key"),
        require_teacher_group=is_opd and opd_options["teacher_group"] is None,
    )
    trainer_type = OPSDTrainer if is_opsd else OPDTrainer if is_opd else DPOTrainer
    trainer = trainer_type(args=config, train_dataset=bundle.train, eval_dataset=bundle.validation,
                           **trainer_options)
    asyncio.run(trainer.train_async(stop_after_step=stop))
    return 0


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


def resolve_resume(config, kind, *, algorithm="ppo"):
    """Read a local manifest or validate a remote Train checkpoint URI."""
    path = config.checkpoint.resume_from
    if not path:
        return None
    if path.startswith("trio://"):
        saved_algorithm, step = training_checkpoint_uri(path)
        if saved_algorithm != algorithm:
            raise ValueError(
                f"Train checkpoint algorithm {saved_algorithm!r} does not "
                f"match {algorithm!r}."
            )
        if kind != "trainer":
            raise ValueError(
                "Agent resume requires a local manifest containing Agent loop state."
            )
        if config.epochs is None and config.max_steps is not None and config.max_steps < step:
            raise ValueError("max_steps cannot precede the restored global_step.")
        return {"remote": True, "state": {"global_step": step}}
    loaded = load_training_checkpoint(path)
    if loaded["algorithm"] != algorithm or loaded["loop"]["kind"] != kind:
        raise ValueError(f"Checkpoint requires a different training command: {path}.")
    return loaded


def validate_stop(config, loaded, stop):
    step = loaded["state"]["global_step"] if loaded else 0
    training_limit(config, step, stop)


def run(namespace):
    config, _, settings, opd_options = resolve_settings(namespace)
    if not isinstance(config, PPOConfig):
        return _run_preference_or_distillation(namespace, config, opd_options)
    loaded = resolve_resume(config, "trainer")
    saved = (
        loaded.get("identity", {}).get("config", {}).get("rollout")
        if loaded and not loaded.get("remote")
        else None
    )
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
    report_training_paths(namespace, config)
    factory, kwargs = import_factory(reward)
    reward_fn = factory(**kwargs)
    if not callable(reward_fn):
        raise TypeError("reward.factory must return a reward callable.")
    bundle = load_training_data(config, algorithm="ppo")
    trainer = PPOTrainer(
        args=config,
        train_dataset=bundle.train,
        eval_dataset=bundle.validation,
        reward_fn=reward_fn,
    )
    asyncio.run(trainer.train(stop_after_step=namespace.stop_after_step))
    return 0
