"""Shared configuration for commands that run a read-only policy."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from ...agentrl import AgentConfig
from ...api.capabilities import validate_config_context_budget, validate_samples_per_prompt
from ...api.cli_args import DatasetConfig, PyTRIOConfig, _integer, _non_empty_string, _positive, _probability
from ...dataset.registry import load_dataset_registry
from ...dataset.sources import _resolve_config
from ...cli.agent import OPTIONS as AGENT_OPTIONS
from ...cli.config import (
    PYTRIO_OPTION_ROUTES, _boolean, _config_path, _resolve_file_paths, _set_nested,
    apply_overrides, load_settings, pytrio_option_help, render_config,
)
from ...cli.rl import factory_spec

SESSION_OPTIONS = {
    name: (str, route, pytrio_option_help(name))
    for name, route in PYTRIO_OPTION_ROUTES.items()
    if route[1] == "service_session"
}

_OPTIONS = {
    **SESSION_OPTIONS,
    "task_type": (str, ("task_type",), "text or agent (default: text)"),
    "model_source": (str, ("model", "source"), "base or checkpoint (inferred if omitted)"),
    "base_model": (str, ("model", "base_model"), "PyTRIO base model ID, also required with a checkpoint"),
    "trust_remote_code": (_boolean, ("model", "trust_remote_code"), "Allow or reject custom tokenizer code (default: SDK behavior)"),
    "checkpoint": (str, ("model", "checkpoint"), "trio:// sampler checkpoint URI"),
    "dataset": (str, ("dataset", "source"), "Local dataset, Hub ID, or registered alias"),
    "dataset_split": (str, ("dataset", "split"), "Dataset split; required for generic evaluation"),
    "dataset_subset": (str, ("dataset", "subset"), "Hub dataset subset"),
    "dataset_provider": (str, ("dataset", "hub"), "huggingface, modelscope, or local"),
    "dataset_revision": (str, ("dataset", "revision"), "Hub dataset revision"),
    "dataset_columns": (yaml.safe_load, ("dataset", "columns"), "YAML mapping of source to target columns"),
    "max_examples": (int, ("dataset", "sample"), "Maximum input rows"),
    "temperature": (float, ("sampling", "temperature"), "Positive sampling temperature"),
    "top_p": (float, ("sampling", "top_p"), "Nucleus threshold in (0, 1]"),
    "seed": (int, ("sampling", "seed"), "Nonnegative sampling seed"),
    "num_generations": (int, ("sampling", "num_generations"), "Text generations per input"),
    "max_tokens": (int, ("sampling", "max_tokens"), "Maximum generated tokens per text completion"),
    "episodes_per_task": (int, ("episodes_per_task",), "Independent attempts per Agent task"),
    "output_dir": (str, ("output_dir",), "Run artifacts directory (default for eval: output/eval)"),
    **{
        name: (kind, route, f"Agent only: {name.replace('_', ' ')}")
        for name, (kind, route) in AGENT_OPTIONS.items()
        if name != "trace"
    },
}
@dataclass
class ModelSource:
    """Identify PyTRIO base weights or an exported sampling policy."""

    base_model: str
    checkpoint: str | None = None
    source: str | None = None
    trust_remote_code: bool | None = None

    def __post_init__(self):
        _non_empty_string("model.base_model", self.base_model)
        if self.trust_remote_code is not None and type(self.trust_remote_code) is not bool:
            raise ValueError("model.trust_remote_code must be boolean or None.")
        expected = "base" if self.checkpoint is None else "checkpoint"
        if self.source is not None and self.source != expected:
            raise ValueError(f"model.source must be {expected!r} for the supplied model options.")
        self.source = expected
        if self.checkpoint is not None and (
            not isinstance(self.checkpoint, str)
            or not self.checkpoint.startswith("trio://")
            or not self.checkpoint[7:].strip()
        ):
            raise ValueError("--checkpoint requires a trio:// sampler URI. Training resume manifests are unsupported.")


@dataclass
class SamplingConfig:
    """Sampling controls shared by text requests and Agent snapshots."""

    temperature: float = 1.0
    top_p: float = 1.0
    seed: int | None = None
    max_tokens: int = 256
    num_generations: int = 1
    chat_template_kwargs: dict = field(default_factory=dict)

    def __post_init__(self):
        _positive("sampling.temperature", self.temperature)
        _probability("sampling.top_p", self.top_p, include_zero=False)
        _integer("sampling.max_tokens", self.max_tokens, minimum=1)
        _integer("sampling.num_generations", self.num_generations, minimum=1)
        validate_samples_per_prompt(self.num_generations)
        if self.seed is not None:
            _integer("sampling.seed", self.seed, minimum=0)
        if not isinstance(self.chat_template_kwargs, dict) or {"tokenize", "add_generation_prompt"} & self.chat_template_kwargs.keys():
            raise ValueError("sampling.chat_template_kwargs must be a mapping without reserved template controls.")


@dataclass
class PolicyConfig:
    """The policy, dataset and Agent options common to read-only commands."""

    model: ModelSource
    pytrio: PyTRIOConfig = field(default_factory=PyTRIOConfig, kw_only=True)
    task_type: str = "text"
    dataset: DatasetConfig | None = None
    dataset_info: list[str] = field(default_factory=list)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    workflow: dict | None = None
    agent: AgentConfig | None = None
    episodes_per_task: int = 1
    output_dir: str | None = None
    omit_fields: list[str] = field(default_factory=list)

    def __post_init__(self):
        self.pytrio = PyTRIOConfig.for_sampling(self.pytrio)
        if self.output_dir is not None:
            _non_empty_string("output_dir", self.output_dir)
        for name in ("dataset_info", "omit_fields"):
            values = getattr(self, name)
            if not isinstance(values, list) or any(not isinstance(v, str) or not v.strip() for v in values):
                raise TypeError(f"{name} must be a list of non-empty strings.")
        _integer("episodes_per_task", self.episodes_per_task, minimum=1)
        base_model = getattr(self.model, "base_model", None)
        if self.task_type == "agent" and self.agent is not None:
            validate_config_context_budget(
                base_model,
                self.agent.limits.max_context_tokens,
                name="agent.limits.max_context_tokens",
            )
        else:
            validate_config_context_budget(
                base_model,
                self.sampling.max_tokens,
                name="sampling.max_tokens",
            )


def add_common_arguments(parser, *, dataset_options=None, output_options=None):
    """Register shared options, honoring command-specific exclusive groups."""
    parser.add_argument("--config")
    parser.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE")
    parser.add_argument("--print-config", action="store_true",
                        help="Print effective settings without initializing clients.")
    parser.add_argument("--dataset-info", action="append", default=argparse.SUPPRESS,
                        help="Additional dataset registry file (repeatable).")
    parser.add_argument("--omit-field", dest="omit_fields", action="append", default=argparse.SUPPRESS,
                        help="Omit an output field or nested key (repeatable).")
    for option, (kind, _, help_text) in _OPTIONS.items():
        owner = {"dataset": dataset_options, "output_dir": output_options}.get(option) or parser
        choices = {"task_type": ("text", "agent"), "model_source": ("base", "checkpoint")}
        owner.add_argument("--" + option.replace("_", "-"), type=kind,
                           default=argparse.SUPPRESS, help=help_text,
                           choices=choices.get(option))


def normalize_policy_settings(settings):
    """Normalize aliases shared by file and Python policy requests in place."""
    model = settings.get("model")
    if isinstance(model, dict) and "name" in model:
        name = model.pop("name")
        if "base_model" in model and model["base_model"] != name:
            raise ValueError("model.name and model.base_model cannot conflict.")
        model.setdefault("base_model", name)
    agent = settings.get("agent")
    if isinstance(agent, dict) and isinstance(agent.get("evaluation"), dict):
        evaluation = agent["evaluation"]
        sampling = settings.setdefault("sampling", {})
        if isinstance(sampling, dict):
            for name in ("temperature", "top_p", "seed"):
                if name in evaluation:
                    sampling.setdefault(name, evaluation[name])
        if "num_generations" in evaluation:
            settings.setdefault("episodes_per_task", evaluation["num_generations"])
    if isinstance(settings.get("dataset_info"), str):
        settings["dataset_info"] = [settings["dataset_info"]]
    if isinstance(settings.get("dataset"), str):
        settings["dataset"] = {"source": settings["dataset"]}


def load_policy_settings(namespace, *, options=None, file_routes=(), file_mapping_routes=()):
    """Merge file settings, ordered dotted overrides, and explicit flags."""
    path = _config_path(namespace)
    settings = {} if path is None else load_settings(path)
    normalize_policy_settings(settings)
    if path is not None:
        mapping_routes = [
            (section, key, *fields)
            for section, *fields in file_mapping_routes
            if isinstance(settings.get(section), dict)
            for key in settings[section]
        ]
        info = settings.get("dataset_info", [])
        if isinstance(info, list):
            settings["dataset_info"] = [
                str((path.parent / Path(item).expanduser()).resolve())
                if isinstance(item, str) else item
                for item in info
            ]
        _resolve_file_paths(settings, path.parent, extra_routes=(
            ("dataset", "source"), ("output_dir",), ("agent", "log_path"),
            ("workflow", "settings", "experiment_config"),
        ))
        _resolve_file_paths(
            settings, path.parent,
            extra_routes=[route for route in file_routes if settings.get(route[0]) != "-"] + mapping_routes,
        )
    alias_routes = {
        "model.name": "model.base_model",
        "agent.evaluation.temperature": "sampling.temperature",
        "agent.evaluation.top_p": "sampling.top_p",
        "agent.evaluation.seed": "sampling.seed",
        "agent.evaluation.num_generations": "episodes_per_task",
    }
    overrides = []
    for override in namespace.set:
        key, separator, value = override.partition("=")
        route = alias_routes.get(key)
        overrides.append(f"{route}={value}" if separator and route else override)
    apply_overrides(settings, overrides)
    for key, (_, route, _) in (_OPTIONS | (options or {})).items():
        if hasattr(namespace, key):
            _set_nested(settings, route, getattr(namespace, key))
    for key in ("dataset_info", "omit_fields"):
        if hasattr(namespace, key):
            settings[key] = getattr(namespace, key)
    if isinstance(settings.get("dataset_info"), str):
        settings["dataset_info"] = [settings["dataset_info"]]

    reject_training_resume(settings)
    return settings


def reject_training_resume(settings):
    """Reject training checkpoint settings on standalone policy requests."""
    checkpoint = settings.get("checkpoint")
    if "resume_from" in settings or (
        isinstance(checkpoint, dict) and checkpoint.get("resume_from") is not None
    ):
        raise ValueError("Use a sampler checkpoint; --resume-from is only for training.")


def resolve_policy_fields(settings, *, require_split=False):
    """Build typed shared fields and reject text/Agent route mismatches."""
    task_type = settings.get("task_type", "text")
    if task_type not in ("text", "agent"):
        raise ValueError("task_type must be text or agent.")
    model = settings.pop("model", {})
    if not isinstance(model, dict) or "base_model" not in model:
        raise ValueError("Set model.base_model or --base-model.")
    sampling = settings.pop("sampling", {})
    if not isinstance(sampling, dict):
        raise TypeError("sampling must be a mapping.")
    sampling_config = SamplingConfig(**sampling)
    dataset = settings.pop("dataset", None)

    if task_type == "agent":
        if set(sampling) & {"num_generations", "max_tokens", "chat_template_kwargs"}:
            raise ValueError("Use episodes_per_task, agent.limits and agent.template_kwargs for Agent runs.")
        workflow = factory_spec(settings.get("workflow"), "workflow")
        if {"config", "tokenizer"} & workflow["settings"].keys():
            raise ValueError("workflow.settings cannot override config or tokenizer.")
        settings["workflow"] = workflow
        agent_settings = settings.get("agent", {})
        if "log_path" in agent_settings:
            raise ValueError(
                "agent.log_path is a training trace; standalone runs write episodes to predictions.jsonl."
            )
        if set(agent_settings) & {"async_rollouts", "rollout_prefetch_capacity", "max_policy_staleness"}:
            raise ValueError("Agent rollout scheduling settings apply only to training.")
        agent_config = AgentConfig.from_dict(agent_settings)
        agent_config = AgentConfig(
            **{
                **agent_config.to_dict(),
                "evaluation": {
                    **agent_config.to_dict()["evaluation"],
                    "num_generations": settings.get("episodes_per_task", 1),
                    "temperature": sampling_config.temperature,
                    "top_p": sampling_config.top_p,
                    "seed": settings.get("sampling", {}).get(
                        "seed", agent_config.evaluation.seed
                    ),
                },
            }
        )
        settings["agent"] = agent_config
    else:
        if set(settings) & {"agent", "workflow", "episodes_per_task"}:
            raise ValueError("Workflow and episode settings require --task-type agent.")
    if dataset is not None:
        if not isinstance(dataset, dict) or not dataset.get("source"):
            raise ValueError("Set dataset.source or --dataset.")
        if require_split and "split" not in dataset:
            raise ValueError("Set dataset.split or --dataset-split for evaluation.")
        settings["dataset"] = DatasetConfig(**dataset)
    return dict(model=ModelSource(**model), sampling=sampling_config, **settings)


def effective_config(config, *, registry=None, **sections):
    """Render the effective config, resolving registry metadata without data loading."""
    dataset = config.dataset
    if dataset is not None:
        dataset, _, _, _ = _resolve_config(
            dataset, registry=registry or load_dataset_registry(config.dataset_info),
            default_hub="huggingface",
        )
    return render_config(config, dataset=dataset, **sections)
