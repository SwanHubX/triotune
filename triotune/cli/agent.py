"""Assemble AgentRL training through the public PPO and workflow APIs."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Mapping
from dataclasses import asdict

from ..agentrl import AgentConfig, AgentRolloutWorkflow, AgentTrainingLoop
from ..trainer.rl_trainer import PPOTrainer
from ..trainer.rollout_pipeline import RolloutSchedule
from ..utils.exception_compat import add_exception_note
from .config import render_config
from .rl import (
    SCHEDULE_FIELDS,
    factory_spec,
    import_factory,
    load_datasets,
    resolve_resume,
    resolve_settings,
    validate_stop,
)

OPTIONS = {
    "workflow": (str, ("workflow", "factory")),
    "max_concurrency": (int, ("agent", "max_concurrency")),
    "max_turns": (int, ("agent", "limits", "max_turns")),
    "trace": (str, ("agent", "log_path")),
}


class _TrainerTokenizer:
    """Give the workflow access to the actor tokenizer when rollout starts."""

    def __init__(self, trainer):
        self._trainer = trainer

    def __getattr__(self, name):
        return getattr(self._trainer.tokenizer, name)


def resolve_agent_settings(settings, loaded, workflow):
    if not isinstance(settings, Mapping):
        raise TypeError("agent must be a mapping.")
    settings = dict(settings)
    if loaded:
        identity = loaded["loop"]["identity"]
        for name in SCHEDULE_FIELDS:
            if name in identity:
                settings.setdefault(name, identity[name])
    if settings.get("async_rollouts") is True:
        settings.setdefault("rollout_prefetch_capacity", 1)
        settings.setdefault("max_policy_staleness", 1)
    config = AgentConfig.from_dict(settings)
    schedule = RolloutSchedule.resolve(
        config.async_rollouts,
        config.rollout_prefetch_capacity,
        config.max_policy_staleness,
    )
    if loaded:
        saved_schedule = identity.get("rollout_schedule")
        if saved_schedule is None and not identity.get("async_rollouts", False):
            saved_schedule = asdict(RolloutSchedule.resolve(False, 1, 0))
        if saved_schedule != asdict(schedule):
            raise ValueError("Checkpoint Agent rollout schedule does not match.")
        if "workflow" in identity and identity["workflow"] != workflow:
            raise ValueError(
                "Checkpoint Agent workflow factory or settings do not match."
            )
        for key in SCHEDULE_FIELDS:
            if key in identity and identity[key] != getattr(config, key):
                raise ValueError(
                    f"Checkpoint Agent configuration differs at agent.{key}."
                )
    return config, schedule


async def train(config, agent, workflow_spec, stop):
    bundle = load_datasets(config)
    trainer = PPOTrainer(
        args=config, train_dataset=bundle.train, eval_dataset=bundle.validation
    )
    factory, kwargs = import_factory(
        workflow_spec, config=agent, tokenizer=_TrainerTokenizer(trainer)
    )
    workflow = factory(**kwargs)
    if inspect.isawaitable(workflow):
        workflow = await workflow
    if not isinstance(workflow, AgentRolloutWorkflow):
        raise TypeError("workflow.factory must return an AgentRolloutWorkflow.")
    legacy_identity = (
        trainer._checkpoint.loaded is not None
        and "workflow" not in trainer._checkpoint.loaded["loop"]["identity"]
    )
    try:
        loop = AgentTrainingLoop(
            trainer,
            workflow,
            config=agent,
            workflow_identity=None if legacy_identity else workflow_spec,
        )
    except BaseException as error:
        try:
            await workflow.close()
        except Exception as cleanup_error:  # noqa: BLE001 -- preserve the construction failure
            add_exception_note(
                error, f"Agent workflow cleanup also failed: {cleanup_error}"
            )
        raise
    await loop.train(stop_after_step=stop)


def run(namespace):
    config, agent_settings, workflow_settings = resolve_settings(
        namespace, agent=True, options=OPTIONS
    )
    workflow = factory_spec(workflow_settings, "workflow")
    if {"config", "tokenizer"} & workflow["settings"].keys():
        raise ValueError("workflow.settings cannot override config or tokenizer.")
    loaded = resolve_resume(config, "agent")
    agent, schedule = resolve_agent_settings(agent_settings, loaded, workflow)
    if agent.async_rollouts:
        PPOTrainer._validate_async_actor(config.actor, option="agent.async_rollouts")
    complete = bool(config.checkpoint.state_dir or config.checkpoint.resume_from)
    if schedule.prefetch_capacity > 1 and complete:
        raise ValueError(
            "Complete Agent checkpoints require at most one rollout prefetch slot."
        )
    stop = namespace.stop_after_step
    validate_stop(config, loaded, stop)
    if stop is not None and agent.async_rollouts and not complete:
        raise ValueError("Orderly async Agent pauses require complete checkpoints.")
    if namespace.print_config:
        print(
            render_config(
                config, agent=agent, workflow=workflow, rollout_schedule=schedule
            )
        )
        return 0
    asyncio.run(train(config, agent, workflow, stop))
    return 0
