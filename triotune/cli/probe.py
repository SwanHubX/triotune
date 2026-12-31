"""Diagnose tokenizer templates and optionally exercise live Agent episodes."""

from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import dataclass

from ..agentrl import AgentConfig
from ..agentrl.diagnostics.validation import probe_tokenizer
from ..agentrl.types import SYSTEM_STATUSES
from ..api.cli_args import _integer
from .agent import OPTIONS, build_workflow
from .config import _boolean
from ..utils.cli.policy_config import (
    SESSION_OPTIONS, PolicyConfig, effective_config, load_policy_settings, resolve_policy_fields,
)
from .rl import factory_spec

_MAX_TASKS = 10
_OPTIONS = {
    **SESSION_OPTIONS,
    "trust_remote_code": (bool, ("model", "trust_remote_code"), "Allow or reject custom tokenizer code"),
    "live": (bool, ("live",), "Sample live Agent tasks (default: tokenizer check only)"),
    "limit": (int, ("limit",), f"Maximum tasks to probe, from 1 to {_MAX_TASKS}"),
    "tokenizer": (str, ("tokenizer",), "Override the Hugging Face tokenizer ID or local directory"),
    "renderer": (str, ("agent", "renderer"), "Renderer for the tokenizer check and live workflow"),
}


@dataclass
class ProbeConfig(PolicyConfig):
    """Select diagnostic mode and bound the number of live tasks."""

    live: bool = False
    limit: int = 1
    tokenizer: str | None = None


def add_parser(actions):
    """Register the probe action without changing the training parser."""
    parser = actions.add_parser(
        "probe", help="Check an Agent tokenizer or run a bounded live probe.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  triotune agent probe --base-model MODEL\n"
            "  triotune agent probe --base-model MODEL --live true "
            "--dataset tasks.jsonl --dataset-split test --limit 2 "
            "--workflow package.workflow:build"
        ),
    )
    parser.add_argument("--config")
    parser.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE")
    parser.add_argument("--print-config", action="store_true")
    for argument, kind, description in (
        ("base-model", str, "PyTRIO base model ID (also the default tokenizer ID)"),
        ("checkpoint", str, "Sampler checkpoint URI (live only)"),
        ("dataset", str, "Task dataset (live only)"),
        ("dataset-split", str, "Dataset split (live only)"),
        ("seed", int, "Episode sampling seed (live only)"),
    ):
        parser.add_argument(f"--{argument}", type=kind, default=argparse.SUPPRESS, help=description)
    parser.add_argument("--dataset-info", action="append", default=argparse.SUPPRESS)
    for name, (kind, _) in OPTIONS.items():
        parser.add_argument("--" + name.replace("_", "-"), type=kind, default=argparse.SUPPRESS)
    for name, (kind, _, description) in _OPTIONS.items():
        arguments = {"type": _boolean, "metavar": "{true,false}"} if kind is bool else {"type": kind}
        if name == "renderer":
            arguments["choices"] = ("token_append", "chat_template")
        parser.add_argument(f"--{name}", default=argparse.SUPPRESS, help=description, **arguments)
    parser.set_defaults(command_handler=run)


def _resolve(namespace):
    settings = load_policy_settings(namespace, options=_OPTIONS)
    live = settings.get("live", False)
    if type(live) is not bool:
        raise TypeError("live must be boolean.")
    model = settings.get("model", {})
    if isinstance(model, dict) and "name" in model and "base_model" not in model:
        model["base_model"] = model.pop("name")
    settings["task_type"] = "agent"
    limit = settings.get("limit", 1)
    _integer("limit", limit, minimum=1)
    if limit > _MAX_TASKS:
        raise ValueError(f"Live probes support at most {_MAX_TASKS} tasks.")
    tokenizer = settings.get("tokenizer")
    if tokenizer is not None and (not isinstance(tokenizer, str) or not tokenizer.strip()):
        raise ValueError("tokenizer must be a nonempty ID or path.")
    if live:
        dataset = settings.get("dataset")
        if not isinstance(dataset, dict) or not dataset.get("source"):
            raise ValueError("--live requires --dataset.")
        if tokenizer is not None:
            raise ValueError("Live probes use the sampling policy tokenizer.")
        dataset["sample"] = min(dataset.get("sample") or limit, limit)
    else:
        if model.get("checkpoint") is not None or "dataset" in settings:
            raise ValueError("A checkpoint or dataset requires --live.")
        if settings.get("workflow") is not None:
            settings["workflow"] = factory_spec(settings["workflow"], "workflow")
        else:
            # The tokenizer-only path has no need to import or construct a workflow.
            agent = AgentConfig.from_dict(settings.pop("agent", {}))
            settings.pop("task_type")
            fields = resolve_policy_fields(settings)
            return ProbeConfig(**(fields | {"task_type": "agent", "agent": agent}))
    return ProbeConfig(**resolve_policy_fields(settings))


def _tokenizer_check(config):
    from transformers import AutoTokenizer

    kwargs = {} if config.model.trust_remote_code is None else {
        "trust_remote_code": config.model.trust_remote_code,
    }
    tokenizer = AutoTokenizer.from_pretrained(config.tokenizer or config.model.base_model, **kwargs)
    return _check_template(tokenizer, config.agent)


def _check_template(tokenizer, agent):
    return probe_tokenizer(tokenizer, template_kwargs=agent.template_kwargs, renderer=agent.renderer)


async def _live_probe(config):
    from ..utils.cli.policy_data import load_policy_rows, validate_agent_prompts
    from ..utils.cli.policy_runtime import (
        enable_cli_sync,
        open_configured_policy,
        own_workflow,
        owned_resources,
    )

    rows, _ = load_policy_rows(config)
    validate_agent_prompts(rows, config.agent)
    async with open_configured_policy(config) as policy, owned_resources() as own:
        report = _check_template(policy.tokenizer, config.agent)
        workflow = own_workflow(
            await build_workflow(config.workflow, config.agent, policy.tokenizer),
            own,
        )
        enable_cli_sync(workflow)
        batch = await workflow.collect(
            [item.row for item in rows], policy.snapshot(config.agent.stop),
            is_eval=True, strict=False, seed=config.sampling.seed,
            export_trajectories=False,
            score_episodes=True,
        )
        failed = sum(episode.status in SYSTEM_STATUSES for episode in batch.episodes)
        report.update(metrics=batch.metrics(), failures=failed,
                      episodes=[{"task_id": ep.task_id, "status": ep.status,
                                 "error": ep.error} for ep in batch.episodes])
        return report, failed


def run(namespace):
    """Run an offline template check or an explicit finite live diagnostic."""
    config = _resolve(namespace)
    if namespace.print_config:
        print(effective_config(config))
        return 0
    report, failed = asyncio.run(_live_probe(config)) if config.live else (_tokenizer_check(config), 0)
    print(json.dumps(report, ensure_ascii=False))
    return int(bool(failed))
