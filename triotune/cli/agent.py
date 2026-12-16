"""Assemble AgentRL training through the public PPO and workflow APIs."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Mapping
from dataclasses import asdict

from ..agentrl import AgentConfig, AgentRolloutWorkflow, AgentTrainingLoop
from ..agentrl.training.opd import AgentOPDTrainingLoop
from ..api.cli_args import OPDConfig
from ..trainer.opd_trainer import OPDTrainer
from ..trainer.rl_trainer import PPOTrainer
from ..trainer.rollout_pipeline import RolloutSchedule
from ..utils.exception_compat import add_exception_note
from .config import render_config, report_training_paths
from .rl import (
    SCHEDULE_FIELDS,
    add_train_parser,
    factory_spec,
    import_factory,
    resolve_resume,
    resolve_settings,
    validate_stop,
)
from ..utils.cli.train_data import load_training_data

OPTIONS = {
    "workflow": (str, ("workflow", "factory")),
    "max_concurrency": (int, ("agent", "max_concurrency")),
    "trace": (str, ("agent", "log_path")),
    **{
        name: (kind, ("agent", "limits", name))
        for kind, names in (
            (int, ("max_turns", "max_tokens_per_turn", "max_generated_tokens", "max_context_tokens")),
            (float, ("sampling_timeout", "tool_timeout", "episode_timeout")),
        )
        for name in names
    },
}



def add_parser(subparsers, algorithm):
    """Register the Agent command and its action parsers."""
    actions = subparsers.add_parser("agent", help="Run Agent workflows.").add_subparsers(
        dest="action", required=True
    )
    add_train_parser(actions, run, agent=True, options=OPTIONS, algorithm=algorithm)
    from . import probe

    probe.add_parser(actions)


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


async def build_workflow(spec, config, tokenizer):
    """Construct a workflow with the stable config/tokenizer factory signature."""
    factory, kwargs = import_factory(spec, config=config, tokenizer=tokenizer)
    workflow = factory(**kwargs)
    if inspect.isawaitable(workflow):
        workflow = await workflow
    if not isinstance(workflow, AgentRolloutWorkflow):
        error = TypeError("workflow.factory must return an AgentRolloutWorkflow.")
        close = getattr(workflow, "aclose", None) or getattr(workflow, "close", None)
        if callable(close):
            try:
                result = close()
                if inspect.isawaitable(result):
                    await result
            except BaseException as cleanup_error:
                add_exception_note(
                    error, f"Invalid workflow cleanup also failed: {cleanup_error}"
                )
        raise error
    return workflow


async def train(config, agent, workflow_spec, stop):
    bundle = load_training_data(config, algorithm="ppo", agent=True)
    trainer = PPOTrainer(
        args=config, train_dataset=bundle.train, eval_dataset=bundle.validation
    )
    workflow = None
    try:
        workflow = await build_workflow(
            workflow_spec, agent, _TrainerTokenizer(trainer)
        )
        legacy_identity = (
            trainer._checkpoint.loaded is not None
            and "workflow" not in trainer._checkpoint.loaded["loop"]["identity"]
        )
        loop = AgentTrainingLoop(
            trainer,
            workflow,
            config=agent,
            workflow_identity=None if legacy_identity else workflow_spec,
        )
    except BaseException as error:
        if workflow is not None:
            try:
                await workflow.close()
            except Exception as cleanup_error:  # noqa: BLE001 -- preserve the construction failure
                add_exception_note(
                    error, f"Agent workflow cleanup also failed: {cleanup_error}"
                )
        try:
            await trainer.close(
                state="crashed", error=str(error), finalize_artifacts=False
            )
        except BaseException as cleanup_error:
            add_exception_note(
                error, f"Agent trainer cleanup also failed: {cleanup_error}"
            )
        raise
    await loop.train(stop_after_step=stop)


async def _train_opd(config, agent, workflow_spec, stop, opd_options, identity):
    bundle = load_training_data(config, algorithm="opd", agent=True)
    # Bind the full factory signature before the OPD trainer opens SDK clients.
    import_factory(workflow_spec, config=agent, tokenizer=None)
    trainer = OPDTrainer(
        args=config, train_dataset=bundle.train, eval_dataset=bundle.validation,
        defer_checkpoint_loop_binding=True, **opd_options["trainer"],
    )
    workflow = None
    try:
        workflow = await build_workflow(
            workflow_spec, agent, _TrainerTokenizer(trainer)
        )
        loop = AgentOPDTrainingLoop(
            trainer, workflow, config=agent, teacher_group=opd_options["teacher_group"],
            workflow_identity=identity,
        )
    except BaseException as error:
        if workflow is not None:
            try:
                await workflow.close()
            except BaseException as cleanup_error:
                add_exception_note(
                    error, f"Agent workflow cleanup also failed: {cleanup_error}"
                )
        try:
            await trainer.close(
                state="crashed", error=str(error), finalize_artifacts=False
            )
        except BaseException as cleanup_error:
            add_exception_note(
                error, f"Agent OPD trainer cleanup also failed: {cleanup_error}"
            )
        metrics_path = getattr(trainer._metrics_api, "history_path", None)
        trainer._artifacts.fail_safely(
            error, trainer.state, metrics_path=metrics_path
        )
        trainer._run_reporter.failed(
            error,
            trainer.state,
            metrics_path=metrics_path,
            artifact_paths=trainer._artifacts.display_paths(include_result=True),
        )
        raise
    await loop.train(stop_after_step=stop)


def _run_opd(namespace, config, agent_settings, workflow, opd_options):
    """Dispatch synchronous Agent OPD and validate its workflow before SDK work."""
    if isinstance(agent_settings, Mapping) and agent_settings.get("async_rollouts") is True:
        raise ValueError("Agent OPD requires synchronous fresh rollouts; disable agent.async_rollouts.")
    agent = AgentConfig.from_dict(agent_settings)
    loaded = resolve_resume(config, "agent_opd", algorithm="opd")
    identity = workflow
    if loaded:
        previous = loaded["loop"]["identity"]
        current = agent.to_dict()
        current.pop("log_path", None)
        # Manifests store tuples as JSON arrays.
        from ..utils.checkpoint import _json_bytes

        if any(key not in previous or _json_bytes(previous[key]) != _json_bytes(value)
               for key, value in current.items()):
            raise ValueError("Checkpoint Agent OPD configuration does not match.")
        if previous["teacher_group"] != opd_options["teacher_group"]:
            raise ValueError("Checkpoint Agent OPD teacher group does not match.")
        identity = workflow if "workflow" in previous else None
        if identity is not None and previous["workflow"] != identity:
            raise ValueError("Checkpoint Agent OPD workflow factory or settings do not match.")
    stop = namespace.stop_after_step
    validate_stop(config, loaded, stop)
    if namespace.print_config:
        print(render_config(
            config, algorithm="opd", agent=agent, workflow=workflow,
            rollout_schedule=RolloutSchedule.resolve(False, 1, 0),
            **(opd_options["display"] | {"teacher_group": opd_options["teacher_group"]}),
        ))
        return 0
    report_training_paths(namespace, config)
    asyncio.run(_train_opd(config, agent, workflow, stop, opd_options, identity))
    return 0


def run(namespace):
    config, agent_settings, workflow_settings, opd_options = resolve_settings(
        namespace, agent=True, options=OPTIONS
    )
    workflow = factory_spec(workflow_settings, "workflow")
    if {"config", "tokenizer"} & workflow["settings"].keys():
        raise ValueError("workflow.settings cannot override config or tokenizer.")
    if isinstance(config, OPDConfig):
        return _run_opd(namespace, config, agent_settings, workflow, opd_options)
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
    report_training_paths(namespace, config)
    asyncio.run(train(config, agent, workflow, stop))
    return 0
