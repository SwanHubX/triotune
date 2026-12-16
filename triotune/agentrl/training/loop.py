"""Orchestrate agent sampling and evaluation around the existing PPO trainer.

The workflow supplies execution records and validated trajectories; PPOTrainer
owns advantage preparation, actor/critic optimization, reporting, and saved
model state. This module orders those operations so sampling uses a fixed
policy, updates consume completed batches, and later collection sees refreshed
weights. It adds no new policy-loss or reward mathematics.
"""

from __future__ import annotations

import asyncio
import inspect
import itertools
import math
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import asdict, dataclass, replace
from numbers import Real
from time import perf_counter
from typing import TYPE_CHECKING, Any

from tqdm import tqdm

from ...trainer.ppo.rollout import filter_informative_groups
from ...trainer.rl_trainer import PPOTrainer
from ...trainer.rollout_pipeline import (
    CollectionInterval,
    RolloutSchedule,
    RolloutTiming,
    run_rollout_pipeline,
)
from ...utils.checkpoint import training_limit
from ...utils.dataloader import (
    EpochProgress,
    ReplayableEpochRows,
    iter_batches,
    iter_replayable_batches,
    num_batches,
    planned_update_total,
    validate_iterable_replay,
)
from ...utils.exception_compat import add_exception_note
from ...utils.lifecycle import FirstUpdateStatus, RunReporter
from ...utils.terminal import (
    AGENT_EVAL_FIELDS,
    AGENT_PPO_TRAIN_FIELDS,
    write_progress_metrics,
    write_step_progress,
)
from ..config import AgentConfig
from ..diagnostics.logging import JsonlEpisodeLogger
from ..rollout.workflow import AgentRolloutBatch, AgentRolloutWorkflow
from ..runtime.sampling import (
    SamplingSnapshot,
    create_sampling_snapshot,
    validate_training_snapshot,
)
from ..types import (
    AgentBatchAdvantageProvider,
    AgentBatchAdvantages,
    AgentContractError,
)
from .evaluation import evaluation_metrics, paired_task_metrics, paired_task_summary


@dataclass(slots=True)
class _CollectionPosition:
    cursor: int
    seed_offset: int
    exhausted: bool = False


@dataclass(frozen=True, slots=True)
class _CollectedAgentBatch:
    batch: AgentRolloutBatch
    snapshot: SamplingSnapshot
    start_cursor: int
    end_cursor: int
    seed_start: int
    seed_end: int
    exhausted: bool


def filter_agent_groups(trajectories):
    """Keep groups with outcome variance or any explicit process signal.

    Equal terminal rewards do not make a process-reward episode uninformative.
    Process rewards are consumed independently of scalar reward normalization.
    """
    informative = {
        t.comparison_group_id for t in filter_informative_groups(trajectories)
    }
    informative.update(
        t.comparison_group_id
        for t in trajectories
        if (t.token_rewards is not None and any(t.token_rewards))
    )
    informative.update(
        t.comparison_group_id
        for t in trajectories
        if t.token_advantages is not None and any(t.token_advantages)
    )
    return [t for t in trajectories if t.comparison_group_id in informative]


if TYPE_CHECKING:
    from ...trainer.ppo.trajectory import PPOState


class AgentTrainingLoop:
    """Train from fixed snapshots with optional bounded collection overlap.

    The default path finishes collection before updating. Asynchronous mode
    overlaps completed-snapshot sampling with one serialized PPO update and
    validates the resulting policy age before consumption. The supplied trainer
    still owns all model clients, optimizers, checkpoints, and reporting.
    """

    def __init__(
        self,
        trainer: PPOTrainer,
        workflow: AgentRolloutWorkflow,
        *,
        snapshot_factory: Callable[[], Awaitable[SamplingSnapshot]] | None = None,
        config: AgentConfig | None = None,
        batch_advantage_provider: AgentBatchAdvantageProvider | None = None,
        workflow_identity: Mapping[str, Any] | None = None,
    ):
        """Bind the trainer, execution workflow, and optional snapshot provider.

        The default provider exports the trainer's current actor. A replacement
        can configure stop markers or wrap another sampling backend, but must
        preserve the fixed-policy contract throughout a collected batch.
        Calls that share this trainer's optimizer state must be serialized.
        """
        self.trainer, self.workflow = trainer, workflow
        self.config = config or AgentConfig()
        self._schedule = RolloutSchedule.resolve(
            self.config.async_rollouts,
            self.config.rollout_prefetch_capacity,
            self.config.max_policy_staleness,
        )
        self._shared_async = self._schedule.prefetch_capacity == 1
        if self.config.async_rollouts:
            PPOTrainer._validate_async_actor(
                trainer.args.actor, option="agent.async_rollouts"
            )
        self._update_incomplete = False
        reporting_agent = replace(
            self.config,
            limits=self.workflow.runner.limits,
        )
        self._reporting_agent = reporting_agent
        self._run_reporter = RunReporter(
            f"agent-{trainer.args.algorithm_name}",
            trainer.args,
            model=trainer.model,
            lora_rank=trainer.lora_rank,
            train_dataset=trainer.train_dataset,
            eval_dataset=trainer.eval_dataset,
            reference_model=trainer.reference_model or trainer.model,
            critic_enabled=trainer.args.use_critic,
            agent_config=reporting_agent,
            artifacts=trainer._artifacts,
        )
        self._custom_snapshot_factory = snapshot_factory is not None
        self.snapshot_factory = snapshot_factory or self._snapshot
        if batch_advantage_provider is not None and not callable(
            getattr(batch_advantage_provider, "advantages", None)
        ):
            raise TypeError("batch_advantage_provider must implement advantages().")
        validate_trainer = getattr(batch_advantage_provider, "validate_trainer", None)
        if callable(validate_trainer):
            # Algorithm-specific providers can reject trainer settings that
            # would otherwise be silently ignored by a replacement advantage.
            # Validation is synchronous and side-effect free at construction.
            validate_trainer(trainer)
        self.batch_advantage_provider = batch_advantage_provider
        self._last_eval_step: int | None = None
        self._seed_offset = 0
        self.last_eval_batch: AgentRolloutBatch | None = None
        self._baseline_episodes = None
        self.update_history: list[dict[str, Any]] = []
        self.last_train_batch: AgentRolloutBatch | None = None
        self.last_train_snapshot: SamplingSnapshot | None = None
        if trainer._checkpoint.enabled:
            if self._schedule.prefetch_capacity > 1 or snapshot_factory is not None:
                raise ValueError(
                    "Complete agent checkpoints require synchronous or single-slot rollouts "
                    "and the trainer snapshot factory."
                )
            identity = self.config.to_dict()
            identity.pop("log_path", None)
            identity["executor"] = (
                f"{type(workflow.runner).__module__}.{type(workflow.runner).__qualname__}"
            )
            provider_identity = getattr(
                batch_advantage_provider, "checkpoint_identity", None
            )
            if batch_advantage_provider is not None:
                identity["batch_advantage_provider"] = {
                    "type": f"{type(batch_advantage_provider).__module__}."
                    f"{type(batch_advantage_provider).__qualname__}",
                    "settings": (
                        provider_identity() if callable(provider_identity) else None
                    ),
                }
            anchor_observer = getattr(workflow.runner, "anchor_observer", None)
            if anchor_observer is not None:
                identity["anchor_observer"] = (
                    f"{type(anchor_observer).__module__}."
                    f"{type(anchor_observer).__qualname__}"
                )
            identity["limits"] = asdict(workflow.runner.limits)
            identity["rollout_schedule"] = asdict(self._schedule)
            if workflow_identity is not None:
                identity["workflow"] = dict(workflow_identity)
            trainer._checkpoint.bind_loop("agent", identity=identity, owner=self)
        elif self.config.async_rollouts:
            # Agent finalization owns sampler exports at prefetch boundaries
            # even when the run does not write complete training manifests.
            trainer._checkpoint.loop_owner = self
        self._config_identity = self.config.to_dict()

    def checkpoint_state(self):
        """Keep sampler/evaluation progress without persisting completed turns."""
        return {
            "seed_offset": self._seed_offset,
            "last_eval_step": self._last_eval_step,
            "baseline": self._baseline_episodes,
            "updates": self.update_history,
        }

    def restore_checkpoint_state(self, state):
        """Rejoin candidate seed ranges and paired evaluation after optimizer load."""
        if self._shared_async:
            saved = self.trainer._checkpoint.loaded["state"]
            stride = (
                self.trainer.args.num_generations
                * self.workflow.runner.limits.max_turns
            )
            updates = state.get("updates")
            if (
                type(state.get("seed_offset")) is not int
                or state["seed_offset"] != saved["data_cursor"] * stride
                or not isinstance(updates, list)
                or not updates
                or not isinstance(updates[-1], dict)
                or updates[-1].get("step") != saved["global_step"]
            ):
                raise ValueError(
                    "Checkpoint Agent cursor, seed offset or update history is inconsistent."
                )
        self._seed_offset = state["seed_offset"]
        self._last_eval_step = state["last_eval_step"]
        self._baseline_episodes = state["baseline"]
        self.update_history = state["updates"]

    async def _snapshot(self, *, temperature=1.0, top_p=1.0):
        return await create_sampling_snapshot(
            self.trainer,
            stop=self.config.stop,
            temperature=temperature,
            top_p=top_p,
        )

    async def _ensure_artifacts(self, *, training: bool = False):
        """Bind one AgentRL run and preserve any caller-supplied audit sink."""

        configured_logger_path = getattr(self.workflow.logger, "path", None)
        await self.trainer._ensure_run_started(
            algorithm=f"agent-{self.trainer.args.algorithm_name}",
            agent_config=self._reporting_agent,
            episode_path=(
                str(configured_logger_path)
                if configured_logger_path is not None
                else None
            ),
            create_episodes=(
                self.workflow.logger is None or configured_logger_path is not None
            ),
            config_overrides={"rollout_schedule": asdict(self._schedule)},
        )
        artifact_paths = self.trainer._artifacts.paths
        if (
            training
            and artifact_paths is not None
            and artifact_paths.episodes is not None
        ):
            artifact_paths.episodes.touch(exist_ok=True)
        if self.workflow.logger is None and artifact_paths is not None:
            self.workflow.logger = JsonlEpisodeLogger(artifact_paths.episodes)
        episodes_path = getattr(self.workflow.logger, "path", None)
        self.trainer._artifacts.register_local(
            "episodes", episodes_path, kind="episodes"
        )
        return episodes_path

    async def evaluate(
        self, dataset: Iterable[Mapping[str, Any]] | None = None
    ) -> dict[str, float]:
        """Evaluate the current policy through the same agent and scorer.

        The supplied dataset overrides trainer.eval_dataset for this call.
        Collection records model and system failures without rejecting the
        evaluation batch. Metrics are published, but no optimizer operation or
        checkpoint save is performed. Standalone callers close the trainer
        themselves after they finish evaluation.
        """
        trainer, config = self.trainer, self.trainer.args
        dataset = trainer.eval_dataset if dataset is None else dataset
        if dataset is None:
            raise ValueError("Agent evaluation requires an eval dataset.")
        await self._ensure_artifacts()
        n_samples = self.config.evaluation.num_generations or config.num_generations
        if max(self.config.evaluation.pass_ks) > n_samples:
            raise ValueError("Evaluation pass_k must not exceed num_generations.")
        snapshot = (
            await self.snapshot_factory()
            if self._custom_snapshot_factory
            else await self._snapshot(
                temperature=self.config.evaluation.temperature,
                top_p=self.config.evaluation.top_p,
            )
        )
        # Hold one policy fixed across all evaluation batches so the aggregate
        # describes a single model state, even when the dataset is streamed.
        episodes, trajectories, exports, groups, branch_groups = [], [], [], {}, {}
        row_offset, dropped = 0, 0
        task_ids = set()
        batch_size = config.eval_batch_size or config.batch_size
        batches = iter_batches(dataset, batch_size, max_batches=config.eval_max_batches)
        with tqdm(
            total=num_batches(dataset, batch_size, max_batches=config.eval_max_batches),
            desc="Agent eval",
            unit="batch",
            leave=True,
            dynamic_ncols=True,
        ) as progress:
            for batch_rows in batches:
                # Stable identities survive batching and policy refresh. Reject
                # duplicate explicit IDs rather than merging unrelated tasks.
                batch_rows = [dict(row) for row in batch_rows]
                for index, row in enumerate(batch_rows):
                    row.setdefault("task_id", f"eval-row-{row_offset + index}")
                    identity = str(row["task_id"])
                    if identity in task_ids:
                        raise ValueError("Evaluation task_id values must be unique.")
                    task_ids.add(identity)
                batch = await self.workflow.collect(
                    batch_rows,
                    snapshot,
                    n_samples=n_samples,
                    seed=self.config.evaluation.seed
                    + row_offset * n_samples * self.workflow.runner.limits.max_turns,
                    is_eval=True,
                    strict=False,
                )
                episodes.extend(batch.episodes)
                trajectories.extend(batch.trajectories)
                exports.extend(batch.exports)
                groups.update(batch.groups)
                branch_groups.update(batch.branch_groups)
                dropped += batch.dropped_groups
                row_offset += len(batch_rows)
                progress.update(1)
        if not episodes:
            raise ValueError("Agent evaluation dataset is empty.")
        self.last_eval_batch = AgentRolloutBatch(
            episodes,
            trajectories,
            dropped,
            exports=exports,
            groups=groups,
            branch_groups=branch_groups,
        )
        metrics = self.last_eval_batch.metrics(prefix="eval/agent")
        metrics.update(
            evaluation_metrics(episodes, pass_ks=self.config.evaluation.pass_ks)
        )
        if self._baseline_episodes is None:
            self._baseline_episodes = paired_task_summary(episodes)
        else:
            metrics.update(paired_task_metrics(self._baseline_episodes, episodes))
        trainer._eval_sample_input_tokens += int(
            metrics["eval/agent/sample_input_tokens"]
        )
        trainer._eval_sample_output_tokens += int(
            metrics["eval/agent/sample_output_tokens"]
        )
        metrics["usage/eval_sample_input_tokens_total"] = float(
            trainer._eval_sample_input_tokens
        )
        metrics["usage/eval_sample_output_tokens_total"] = float(
            trainer._eval_sample_output_tokens
        )
        write_progress_metrics(progress, metrics, AGENT_EVAL_FIELDS)
        await trainer.publish_metrics(metrics)
        self._last_eval_step = trainer.state.global_step
        return metrics

    def _seed(self, n_rows: int) -> int | None:
        """Reserve disjoint per-turn seed ranges across collection calls.

        Advance by the actual number of rows, which may differ between training,
        evaluation, partial batches, and dynamic-sampling refill requests.
        """
        seed = self.trainer.args.seed
        offset = self._seed_offset
        self._seed_offset += (
            n_rows
            * self.trainer.args.num_generations
            * self.workflow.runner.limits.max_turns
        )
        return None if seed is None else seed + offset

    async def _collect(
        self,
        rows,
        snapshot: SamplingSnapshot | None = None,
        *,
        position: _CollectionPosition | None = None,
    ) -> AgentRolloutBatch:
        """Collect prompt groups and optionally refill uninformative groups.

        The source iterator is consumed once. Dynamic sampling reuses the
        outcome/process group filter and keeps a single policy snapshot
        during all refill requests. Episode diagnostics include rejected groups
        even though their trajectories do not enter the optimizer batch.
        """
        config = self.trainer.args
        snapshot = snapshot or await self.snapshot_factory()
        validate_training_snapshot(snapshot)
        episodes, accepted, exports, groups, branch_groups = [], [], [], {}, {}
        if position is None:
            self.last_train_snapshot = snapshot
        group_count, empty_batches, dropped, refills = 0, 0, 0, 0
        collection_count = 0
        raw_rows = 0
        while group_count < config.batch_size:
            requested = config.batch_size - group_count
            batch_rows = list(itertools.islice(rows, requested))
            if position is not None:
                position.cursor += len(batch_rows)
                position.exhausted = len(batch_rows) < requested
            if not batch_rows:
                break
            raw_rows += len(batch_rows)
            if collection_count:
                if refills >= self.config.max_refill_batches:
                    raise RuntimeError(
                        "Agent collection exceeded max_refill_batches before filling a batch."
                    )
                refills += 1
            collection_count += 1
            if position is None:
                seed = self._seed(len(batch_rows))
            else:
                seed = (
                    None if config.seed is None else config.seed + position.seed_offset
                )
                position.seed_offset += (
                    len(batch_rows)
                    * config.num_generations
                    * self.workflow.runner.limits.max_turns
                )
            batch = await self.workflow.collect(
                batch_rows,
                snapshot,
                n_samples=config.num_generations,
                seed=seed,
                strict=self.config.on_system_failure == "raise",
            )
            episodes.extend(batch.episodes)
            generated = batch.trajectories
            dropped += batch.dropped_groups
            if config.dynamic_sampling:
                generated = filter_agent_groups(generated)
            accepted.extend(generated)
            accepted_ids = {t.rollout_id for t in generated}
            exports.extend(
                e for e in batch.exports if e.logical_rollout_id in accepted_ids
            )
            groups.update(batch.groups)
            branch_groups.update(batch.branch_groups)
            group_count += len({t.reward_group_id or t.group_id for t in generated})
            empty_batches = 0 if generated else empty_batches + 1
            if empty_batches >= config.max_empty_batches:
                raise RuntimeError(
                    "Agent dynamic sampling found too many uninformative groups."
                )
        self._last_collection_rows = raw_rows
        return AgentRolloutBatch(
            episodes,
            accepted,
            dropped,
            refills,
            exports,
            groups,
            branch_groups,
        )

    async def _update(
        self,
        batch,
        snapshot,
        progress,
        *,
        max_staleness=0,
        completed_epochs=None,
    ):
        """Consume one completed batch and record its exact sampling provenance."""
        validate_training_snapshot(snapshot)
        self.last_train_snapshot = snapshot
        metrics, optimizer_steps, _, _ = await self._consume(batch, max_staleness)
        await self._finish_update(
            batch,
            snapshot,
            metrics,
            optimizer_steps,
            progress,
            completed_epochs=completed_epochs,
        )

    async def _consume(self, batch, max_staleness):
        trainer = self.trainer
        if self.batch_advantage_provider is not None:
            await self._add_batch_advantages(batch)
        previous_optimizer_steps = trainer.state.optimizer_steps
        started = perf_counter()
        metrics = await trainer.step(batch.trajectories, max_staleness=max_staleness)
        return (
            metrics,
            trainer.state.optimizer_steps - previous_optimizer_steps,
            started,
            perf_counter(),
        )

    async def _finish_update(
        self,
        batch,
        snapshot,
        metrics,
        optimizer_steps,
        progress,
        *,
        collected: _CollectedAgentBatch | None = None,
        timing: RolloutTiming | None = None,
        completed_epochs: int | None = None,
    ):
        trainer = self.trainer
        entry = {
            "step": trainer.state.global_step,
            "snapshot_ids": sorted({e.snapshot_id for e in batch.episodes}),
            "policy_versions": sorted({str(e.policy_version) for e in batch.episodes}),
            "optimizer_steps": optimizer_steps,
            "action_tokens": sum(
                sum(t.effective_action_weights) for t in batch.trajectories
            ),
            "context_tokens": sum(
                len(t.loss_mask) - sum(t.loss_mask) for t in batch.trajectories
            ),
            "metrics": dict(metrics),
        }
        batch_metrics = batch.metrics()
        input_total = trainer._sample_input_tokens + int(
            batch_metrics["agent/sample_input_tokens"]
        )
        output_total = trainer._sample_output_tokens + int(
            batch_metrics["agent/sample_output_tokens"]
        )
        batch_metrics["usage/sample_input_tokens_total"] = float(input_total)
        batch_metrics["usage/sample_output_tokens_total"] = float(output_total)
        if completed_epochs is not None:
            batch_metrics["train/epoch"] = float(completed_epochs)
        elif hasattr(trainer.train_dataset, "__len__") and len(trainer.train_dataset) > 0:
            cursor = collected.end_cursor if collected is not None else trainer.state.data_cursor
            batch_metrics["train/epoch"] = cursor / len(trainer.train_dataset)
        if timing is not None:
            age = float(entry["step"] - 1 - snapshot.policy_version)
            batch_metrics.update(timing.metrics(staleness_mean=age, staleness_max=age))
            batch_metrics.update(self.workflow.activity_metrics())
        await trainer.publish_metrics(batch_metrics)
        progress.update(1)
        write_step_progress(
            progress,
            {**metrics, **batch_metrics},
            AGENT_PPO_TRAIN_FIELDS,
            log_callback=self._run_reporter.log_step,
        )
        if collected is not None:
            entry.update(
                start_cursor=collected.start_cursor,
                end_cursor=collected.end_cursor,
                seed_start=collected.seed_start,
                seed_end=collected.seed_end,
            )
            trainer.state.data_cursor = collected.end_cursor
            self._seed_offset = collected.seed_end
        trainer._sample_input_tokens, trainer._sample_output_tokens = (
            input_total,
            output_total,
        )
        self.last_train_batch, self.last_train_snapshot = batch, snapshot
        self.update_history.append(entry)
        sampler_due = trainer._sampler_checkpoint.due(trainer.state.global_step)
        if collected is not None and not sampler_due:
            trainer._checkpoint.defer_publication(False)
            trainer._checkpoint.publish(trainer)
        evaluation_due = self._periodic_evaluation_due(trainer.state.global_step)
        if evaluation_due:
            await self.evaluate()
        if collected is None:
            trainer._checkpoint.publish(trainer)
        if sampler_due:
            await trainer.save_sampler_checkpoint_async()
        if collected is not None and (evaluation_due or sampler_due):
            trainer._checkpoint.defer_publication(False)
            trainer._checkpoint.publish(trainer)

    async def _add_batch_advantages(self, batch: AgentRolloutBatch) -> None:
        """Validate and attach one provider's batch-level advantages.

        AgentRL changes only ``token_advantages`` in the replacement records;
        providers must treat their inputs as read-only. Running this hook
        immediately before ``trainer.step`` gives a provider the complete
        accepted update batch and executes it exactly once even when the actor
        later performs multiple minibatches or epochs. The PyTRIO boundary is
        therefore identical to ordinary PPO/GRPO.
        """

        provider = self.batch_advantage_provider
        if provider is None:
            return
        rows = provider.advantages(tuple(batch.trajectories))
        if inspect.isawaitable(rows):
            rows = await rows
        mode = "add"
        if isinstance(rows, AgentBatchAdvantages):
            mode, rows = rows.mode, rows.values
        if isinstance(rows, (str, bytes)):
            raise AgentContractError(
                "Batch advantages must contain one numeric row per trajectory."
            )
        try:
            rows = list(rows)
        except TypeError as exc:
            raise AgentContractError(
                "Batch advantages must be an iterable of numeric rows."
            ) from exc
        if len(rows) != len(batch.trajectories):
            raise AgentContractError(
                "Batch advantage rows must align with accepted trajectories."
            )

        prepared = []
        for trajectory, values in zip(batch.trajectories, rows, strict=True):
            if isinstance(values, (str, bytes)):
                raise AgentContractError(
                    "Each batch advantage row must be a numeric sequence."
                )
            try:
                values = list(values)
            except TypeError as exc:
                raise AgentContractError(
                    "Each batch advantage row must be an iterable."
                ) from exc
            if len(values) != len(trajectory.completion_tokens):
                raise AgentContractError(
                    "Batch advantages must align with completion tokens."
                )
            if any(
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not math.isfinite(float(value))
                for value in values
            ):
                raise AgentContractError(
                    "Batch advantages must contain only finite numeric values."
                )
            if any(
                not active and float(value) != 0.0
                for value, active in zip(values, trajectory.loss_mask, strict=True)
            ):
                raise AgentContractError(
                    "Batch advantages must be zero at inactive context tokens."
                )
            existing = trajectory.token_advantages or [0.0] * len(values)
            combined = [
                float(base) + float(extra)
                for base, extra in zip(existing, values, strict=True)
            ]
            prepared.append(
                replace(
                    trajectory,
                    token_advantages=combined,
                    token_advantage_mode=(
                        "replace"
                        if mode == "replace"
                        or trajectory.token_advantage_mode == "replace"
                        else "add"
                    ),
                )
            )
        batch.trajectories = prepared

    def _periodic_evaluation_due(self, step):
        trainer = self.trainer
        return (
            trainer.eval_dataset is not None
            and trainer.args.eval_steps > 0
            and step % trainer.args.eval_steps == 0
        )

    def _prefetch_allowed(self, step, limit):
        trainer = self.trainer
        return (
            (limit is None or step < limit)
            and not self._periodic_evaluation_due(step)
            and not (trainer.args.save_every and step % trainer.args.save_every == 0)
            and not trainer._sampler_checkpoint.due(step)
        )

    def _validate_collected(self, collected: _CollectedAgentBatch) -> None:
        batch, snapshot = collected.batch, collected.snapshot
        trainer = self.trainer
        age = trainer.state.global_step - snapshot.policy_version
        if age not in (0, 1):
            raise AgentContractError(
                "Single-slot Agent rollout policy age must be 0 or 1."
            )
        if (
            collected.start_cursor != trainer.state.data_cursor
            or collected.seed_start != self._seed_offset
            or collected.end_cursor <= collected.start_cursor
            or collected.seed_end - collected.seed_start
            != (
                (collected.end_cursor - collected.start_cursor)
                * trainer.args.num_generations
                * self.workflow.runner.limits.max_turns
            )
        ):
            raise AgentContractError(
                "Agent rollout must start at the committed row and seed positions."
            )

        def matches(record):
            return (
                record.snapshot_id == snapshot.snapshot_id
                and type(record.policy_version) is int
                and record.policy_version == snapshot.policy_version
            )

        candidates = {episode.rollout_id: episode for episode in batch.episodes}
        if any(
            not matches(episode)
            or any(not matches(turn.context) for turn in episode.interactions)
            for episode in batch.episodes
        ):
            raise AgentContractError(
                "Agent episodes and turns must match the collection snapshot."
            )
        if any(
            export.logical_rollout_id not in candidates
            or export.group_id != candidates[export.logical_rollout_id].group_id
            or any(not matches(row) for row in export.trajectories)
            for export in batch.exports
        ):
            raise AgentContractError(
                "Agent exports must match their episode and collection snapshot."
            )
        groups: dict[str, set[int]] = {}
        for trajectory in batch.trajectories:
            episode = candidates.get(trajectory.rollout_id)
            group = trajectory.reward_group_id or trajectory.group_id
            state = batch.groups.get(group)
            if (
                not matches(trajectory)
                or episode is None
                or episode.group_id != group
                or not state
                or not state["accepted"]
                or episode.sample_index not in state["usable_candidates"]
            ):
                raise AgentContractError(
                    "Agent trajectories must match their snapshot and accepted candidate group."
                )
            groups.setdefault(group, set()).add(episode.sample_index)
        if not trainer.args.dynamic_sampling and any(
            indexes != set(batch.groups[group]["usable_candidates"])
            for group, indexes in groups.items()
        ):
            raise AgentContractError(
                "Agent rollout must contain every usable candidate in an accepted group."
            )
        if len(groups) > trainer.args.batch_size or (
            not collected.exhausted and len(groups) != trainer.args.batch_size
        ):
            raise AgentContractError("Agent rollout batch does not match batch_size.")

    async def _train_prefetched(
        self,
        rows,
        progress,
        limit,
        *,
        epoch_end_cursor=None,
        completed_epochs=None,
    ):
        trainer = self.trainer
        checkpoint = trainer._checkpoint
        position = _CollectionPosition(trainer.state.data_cursor, self._seed_offset)
        total = epoch_end_cursor
        if total is None and hasattr(trainer.train_dataset, "__len__"):
            total = len(trainer.train_dataset)
        snapshot = None
        update = None

        async def current_snapshot():
            nonlocal snapshot
            version = trainer.state.global_step
            if snapshot is None or snapshot.policy_version != version:
                snapshot = await self.snapshot_factory()
                if (
                    type(snapshot.policy_version) is not int
                    or snapshot.policy_version != version
                ):
                    raise AgentContractError(
                        "An asynchronous Agent snapshot must identify the current policy version."
                    )
            return snapshot

        async def collect(policy):
            start_cursor, seed_start = position.cursor, position.seed_offset
            batch = await self._collect(rows, policy, position=position)
            return _CollectedAgentBatch(
                batch,
                policy,
                start_cursor,
                position.cursor,
                seed_start,
                position.seed_offset,
                position.exhausted
                or position.cursor == total
                or bool(getattr(rows, "exhausted", False)),
            )

        async def consume(collected):
            nonlocal update
            checkpoint.defer_publication(True)
            update = await self._consume(
                collected.batch, self._schedule.max_policy_staleness
            )
            return update[2], update[3]

        async def finish_step(collected, timing):
            metrics, optimizer_steps, _, _ = update
            await self._finish_update(
                collected.batch,
                collected.snapshot,
                metrics,
                optimizer_steps,
                progress,
                collected=collected,
                timing=timing,
                completed_epochs=(
                    None
                    if completed_epochs is None
                    else completed_epochs - 1 + int(collected.exhausted)
                ),
            )

        try:
            empty = await run_rollout_pipeline(
                has_next_update=lambda: (
                    (limit is None or trainer.state.global_step < limit)
                    and trainer.state.data_cursor != total
                ),
                snapshot=current_snapshot,
                collect=collect,
                is_empty=lambda result: not result.batch.trajectories,
                is_exhausted=lambda result: result.exhausted,
                validate_batch=self._validate_collected,
                can_prefetch=lambda result: self._prefetch_allowed(
                    trainer.state.global_step + 1, limit
                ),
                consume=consume,
                finish_step=finish_step,
            )
            if empty is not None and empty.batch.episodes:
                await trainer.publish_metrics(empty.batch.metrics())
            if empty is not None:
                trainer.state.data_cursor = empty.end_cursor
                self._seed_offset = empty.seed_end
            return empty
        finally:
            checkpoint.defer_publication(False)

    async def _train_overlapped(self, rows, progress, limit, *, epoch_end_cursor=None):
        """Keep the Agent multi-slot FIFO and cap lookahead at known boundaries."""
        trainer = self.trainer
        capacity = self._schedule.prefetch_capacity
        pending = []
        snapshot = None
        position = _CollectionPosition(trainer.state.data_cursor, self._seed_offset)
        collection_lock = asyncio.Lock()

        async def current_snapshot():
            nonlocal snapshot
            version = trainer.state.global_step
            if snapshot is None or snapshot.policy_version != version:
                snapshot = await self.snapshot_factory()
                if (
                    type(snapshot.policy_version) is not int
                    or snapshot.policy_version != version
                ):
                    raise AgentContractError(
                        "An asynchronous Agent snapshot must identify the current policy version."
                    )
            return snapshot

        async def collect(policy):
            # Refill can consume extra rows. Reserve each collection's complete
            # cursor/seed range before the next queued collection starts.
            async with collection_lock:
                start_cursor, seed_start = position.cursor, position.seed_offset
                batch = await self._collect(rows, policy, position=position)
                return _CollectedAgentBatch(
                    batch,
                    policy,
                    start_cursor,
                    position.cursor,
                    seed_start,
                    position.seed_offset,
                    position.exhausted or position.cursor == epoch_end_cursor,
                )

        try:
            while limit is None or trainer.state.global_step < limit:
                started = perf_counter()
                wait_seconds = prefetched_seconds = snapshot_seconds = 0.0
                if pending:
                    policy, task, interval = pending[0]
                    collected = await task
                    pending.pop(0)
                    wait_seconds = perf_counter() - started
                    prefetched_seconds = interval.duration()
                else:
                    policy = await current_snapshot()
                    snapshot_seconds = perf_counter() - started
                    collected = await collect(policy)
                batch = collected.batch
                if not batch.trajectories:
                    if batch.episodes:
                        await trainer.publish_metrics(batch.metrics())
                    trainer.state.data_cursor = collected.end_cursor
                    self._seed_offset = collected.seed_end
                    break

                step = trainer.state.global_step
                age = step - policy.policy_version
                if not 0 <= age <= self._schedule.max_policy_staleness:
                    raise AgentContractError(
                        "Stale or future Agent policy cannot enter an update."
                    )
                while (
                    not collected.exhausted
                    and len(pending) < capacity
                    and self._prefetch_allowed(step + len(pending) + 1, limit)
                ):
                    export_started = perf_counter()
                    next_policy = await current_snapshot()
                    snapshot_seconds += perf_counter() - export_started
                    interval = CollectionInterval()
                    task = asyncio.create_task(interval.collect(collect, next_policy))
                    pending.append((next_policy, task, interval))

                (
                    metrics,
                    optimizer_steps,
                    update_start,
                    update_end,
                ) = await self._consume(batch, self._schedule.max_policy_staleness)
                # Concurrent collection intervals can overlap one another. Count
                # only their union within the PPO update interval.
                overlap = 0.0
                covered_until = update_start
                active = sorted(
                    (interval.started, interval.finished or update_end)
                    for _, _, interval in pending
                    if interval.started is not None
                )
                for left, right in active:
                    overlap += max(
                        0.0, min(update_end, right) - max(covered_until, left)
                    )
                    covered_until = max(covered_until, min(update_end, right))
                await self._finish_update(
                    batch,
                    policy,
                    metrics,
                    optimizer_steps,
                    progress,
                    collected=collected,
                    timing=RolloutTiming(
                        started,
                        wait_seconds,
                        snapshot_seconds,
                        overlap,
                        prefetched_seconds,
                        len(pending),
                        update_end - update_start,
                    ),
                )
                if collected.exhausted:
                    break
        finally:
            for _, task, _ in pending:
                task.cancel()
            await asyncio.gather(
                *(task for _, task, _ in pending), return_exceptions=True
            )

    async def train(self, *, stop_after_step: int | None = None) -> PPOState:
        """Run collection, updates, configured evaluations, and final saving.

        Dataset rows are replayed according to the configured epoch or update
        target; max_steps limits policy updates rather than generated turns.
        Periodic checkpointing remains in trainer.step(),
        with a final save here when the current step was not already saved.
        This method owns reporter finalization on success, failure, and
        cancellation, and returns the trainer's existing mutable PPOState.
        """
        trainer, config = self.trainer, self.trainer.args
        episodes_path = None
        first_update = None
        try:
            if trainer.train_dataset is None:
                raise ValueError("Agent training requires a train dataset.")
            if hasattr(trainer.train_dataset, "__len__") and len(trainer.train_dataset) == 0:
                raise ValueError(
                    "No trainable Agent PPO batch can be collected because the training dataset is empty."
                )
            # Reject one-shot eval iterators before consuming a training batch.
            if (
                trainer.eval_dataset is not None
                and iter(trainer.eval_dataset) is trainer.eval_dataset
            ):
                raise ValueError(
                    "Periodic agent evaluation requires a replayable dataset."
                )
            if self._update_incomplete:
                raise RuntimeError(
                    "An asynchronous Agent run failed. Restore its last complete checkpoint in a new loop."
                )
            if self.config.to_dict() != self._config_identity:
                raise ValueError(
                    "Agent configuration changed after loop construction. Create a new loop."
                )
            if (
                stop_after_step is not None
                and self.config.async_rollouts
                and (not self._shared_async or not trainer._checkpoint.enabled)
            ):
                raise ValueError(
                    "Orderly async Agent pauses require single-slot rollouts and complete checkpoints."
                )
            checkpoint = trainer._checkpoint
            stream_replay = validate_iterable_replay(
                trainer.train_dataset,
                epochs=config.epochs,
                max_steps=config.max_steps,
                state=trainer.state,
                checkpoint_enabled=checkpoint.enabled,
                stop_after_step=stop_after_step,
                algorithm="Agent PPO",
            )
            if stream_replay and self.config.async_rollouts and not self._shared_async:
                raise ValueError(
                    "Agent PPO replay of unknown-length iterables supports synchronous or single-slot rollouts."
                )
            initial_step = (
                checkpoint.loaded["state"]["global_step"]
                if checkpoint.loaded and not checkpoint.started
                else trainer.state.global_step
            )
            limit, paused = training_limit(config, initial_step, stop_after_step)
            episodes_path = await self._ensure_artifacts(training=True)
            self._run_reporter.start(
                state_dir=trainer._checkpoint.directory if trainer._checkpoint.enabled else None,
                metrics_path=trainer._metrics.history_path,
                artifact_paths=trainer._artifacts.display_paths(include_result=False),
            )
            checkpoint.begin()
            if self._shared_async and checkpoint.loaded is not None:
                trainer._metrics.log_text(
                    key="checkpoint/resume_data_cursor",
                    data=f"Recollect from committed Agent row {trainer.state.data_cursor} (seed offset {self._seed_offset}).",
                    step=trainer.state.global_step,
                )
            if checkpoint.evaluation_due(trainer, self._last_eval_step):
                await self.evaluate()
            planned_total = planned_update_total(config, trainer.train_dataset)
            if (limit is None or initial_step < limit) and (
                planned_total is None or initial_step < planned_total
            ):
                first_update = FirstUpdateStatus(
                    self._run_reporter, lambda: trainer.state.global_step, initial_step
                )
                first_update.start("Preparing the first agent rollout and training update")
            replayable = (
                hasattr(trainer.train_dataset, "__len__")
                and hasattr(trainer.train_dataset, "__getitem__")
                and len(trainer.train_dataset) > 0
            )
            if stream_replay:
                batches = iter_replayable_batches(
                    trainer.train_dataset,
                    config.batch_size,
                    epochs=config.epochs,
                )
                with tqdm(
                    total=planned_update_total(config, trainer.train_dataset),
                    initial=initial_step,
                    desc="Agent PPO train",
                    unit="step",
                    dynamic_ncols=True,
                    leave=False,
                ) as progress:
                    consecutive_empty_batches = 0
                    epoch_progress = EpochProgress("Agent PPO", trainer.state.global_step)
                    if self.config.async_rollouts:
                        batches = None
                        for epoch_index in itertools.count():
                            if config.epochs is not None and epoch_index >= config.epochs:
                                break
                            epoch_rows = ReplayableEpochRows(
                                trainer.train_dataset, epoch_index
                            )
                            before = trainer.state.global_step
                            await self._train_prefetched(
                                epoch_rows,
                                progress,
                                limit,
                                completed_epochs=epoch_index + 1,
                            )
                            if epoch_rows.exhausted and trainer.state.global_step == before:
                                raise ValueError(
                                    f"Agent PPO task iterable produced no trainable rollout in epoch {epoch_index + 1}."
                                )
                            if limit is not None and trainer.state.global_step >= limit:
                                break
                    else:
                        while limit is None or trainer.state.global_step < limit:
                            item = next(batches, None)
                            if item is None:
                                break
                            cursor_before = trainer.state.data_cursor
                            seed_before = self._seed_offset
                            batch = await self._collect(iter(item.rows))
                            consumed = self._last_collection_rows
                            trainer.state.data_cursor += consumed
                            if not batch.trajectories:
                                epoch_progress.observe(item.completed_epochs, trainer.state.global_step)
                                consecutive_empty_batches += 1
                                if consecutive_empty_batches >= config.max_empty_batches:
                                    raise RuntimeError(
                                        "Agent PPO collected too many consecutive task batches without trainable groups."
                                    )
                                continue
                            consecutive_empty_batches = 0
                            try:
                                await self._update(
                                    batch,
                                    self.last_train_snapshot,
                                    progress,
                                    completed_epochs=item.completed_epochs,
                                )
                            except BaseException:
                                trainer.state.data_cursor = cursor_before
                                self._seed_offset = seed_before
                                raise
                            epoch_progress.observe(item.completed_epochs, trainer.state.global_step)
                limit = trainer.state.global_step
            rows = checkpoint.rows(trainer, speculative=self._shared_async)
            with tqdm(
                total=planned_update_total(config, trainer.train_dataset),
                initial=initial_step,
                desc="Agent PPO train",
                unit="step",
                dynamic_ncols=True,
                leave=False,
            ) as progress:
                consecutive_empty_batches = 0
                epoch_progress = EpochProgress(
                    "Agent PPO",
                    trainer.state.global_step,
                    # A resumed suffix alone cannot establish an empty epoch.
                    (trainer.state.data_cursor + len(trainer.train_dataset) - 1)
                    // len(trainer.train_dataset) if replayable else 0,
                )
                while limit is None or trainer.state.global_step < limit:
                    if replayable:
                        epoch_progress.observe(
                            trainer.state.data_cursor // len(trainer.train_dataset),
                            trainer.state.global_step,
                        )
                        position = trainer.state.data_cursor % len(trainer.train_dataset)
                        epoch_index = trainer.state.data_cursor // len(trainer.train_dataset)
                        rows_for_epoch = (
                            trainer.train_dataset.rows_for_epoch(epoch_index)
                            if callable(getattr(trainer.train_dataset, "rows_for_epoch", None))
                            else trainer.train_dataset
                        )
                        epoch_rows = (
                            rows_for_epoch[index]
                            for index in range(position, len(trainer.train_dataset))
                        )
                        if config.epochs is not None and trainer.state.data_cursor >= config.epochs * len(trainer.train_dataset):
                            break
                        if config.epochs is None and config.max_steps is None and trainer.state.data_cursor >= len(trainer.train_dataset):
                            break
                        if self.config.async_rollouts:
                            epoch_end_cursor = (
                                trainer.state.data_cursor // len(trainer.train_dataset) + 1
                            ) * len(trainer.train_dataset)
                            if config.epochs is not None:
                                epoch_end_cursor = min(
                                    epoch_end_cursor,
                                    config.epochs * len(trainer.train_dataset),
                                )
                            before = trainer.state.data_cursor
                            train_epoch = (
                                self._train_prefetched
                                if self._shared_async
                                else self._train_overlapped
                            )
                            await train_epoch(
                                epoch_rows,
                                progress,
                                limit,
                                epoch_end_cursor=epoch_end_cursor,
                            )
                            if trainer.state.data_cursor == before:
                                break
                            continue
                        cursor_before_collection = trainer.state.data_cursor
                        seed_before_collection = self._seed_offset
                        batch = await self._collect(epoch_rows)
                        consumed = self._last_collection_rows
                        if consumed:
                            trainer.state.data_cursor += consumed
                        if not batch.trajectories:
                            if consumed:
                                consecutive_empty_batches += 1
                                if consecutive_empty_batches >= config.max_empty_batches:
                                    raise RuntimeError(
                                        "Agent PPO collected too many consecutive task batches without trainable groups."
                                    )
                                continue
                            break
                        consecutive_empty_batches = 0
                        try:
                            await self._update(
                                batch, self.last_train_snapshot, progress
                            )
                        except BaseException:
                            trainer.state.data_cursor = cursor_before_collection
                            self._seed_offset = seed_before_collection
                            raise
                        continue
                    if self._shared_async:
                        await self._train_prefetched(rows, progress, limit)
                        break
                    if self.config.async_rollouts:
                        await self._train_overlapped(rows, progress, limit)
                        break
                    batch = await self._collect(rows)
                    if not batch.trajectories:
                        if batch.episodes:
                            await trainer.publish_metrics(batch.metrics())
                        break
                    await self._update(
                        batch,
                        self.last_train_snapshot,
                        progress,
                    )
            if (
                self._shared_async
                and paused
                and trainer.state.global_step < stop_after_step
            ):
                # EOF reached before the requested pause. Finish the run at
                # the last consumed update rather than report a false pause.
                paused = False
            if stream_replay and config.epochs is not None and trainer.state.metrics.get("train/epoch", 0) >= config.epochs:
                paused = False
            elif not stream_replay and config.epochs is not None and trainer.state.data_cursor >= config.epochs * len(trainer.train_dataset):
                paused = False
            if (
                not paused
                and config.epochs is None
                and config.max_steps is not None
                and trainer.state.global_step < config.max_steps
                and not (
                    hasattr(trainer.train_dataset, "__len__")
                    and hasattr(trainer.train_dataset, "__getitem__")
                )
            ):
                raise ValueError(
                    "Agent PPO reached the end of a non-indexed dataset before max_steps: "
                    f"target {trainer.args.max_steps}, completed {trainer.state.global_step}. "
                    "Use a replayable sized task dataset to cycle training rows."
                )
            if (
                trainer.state.global_step == initial_step
                and (not self._shared_async or initial_step == 0)
                and (
                    config.epochs is not None
                    or config.max_steps is None
                    or initial_step < config.max_steps
                )
            ):
                raise ValueError("No trainable agent batch was collected.")
            if checkpoint.needs_train_save(trainer.state.global_step):
                await trainer.save_checkpoint(final=not paused)
            if (
                trainer.eval_dataset is not None
                and not paused
                and config.eval_after_train
                and self._last_eval_step != trainer.state.global_step
            ):
                # A periodic evaluation may already cover the final weights.
                await self.evaluate()
            if not paused and checkpoint.needs_final_export(trainer):
                if not self._shared_async:
                    checkpoint.publish(trainer)
                await trainer.save_sampler_checkpoint_async(final=True)
            trainer._checkpoint.publish(trainer)
        except BaseException as exc:
            if first_update is not None:
                first_update.cancel()
            if self.config.async_rollouts:
                self._update_incomplete = True
            # Preserve cancellation and the original training exception even
            # if reporter cleanup also fails. Error text must be serializable.
            try:
                await trainer.close(
                    state="crashed",
                    error=str(exc),
                    finalize_artifacts=False,
                )
            except Exception as cleanup_error:  # noqa: BLE001 -- retain the original training failure
                add_exception_note(
                    exc, f"Reporter cleanup also failed: {cleanup_error}"
                )
            try:
                await self.workflow.close()
            except Exception as cleanup_error:  # noqa: BLE001 -- retain the original training failure
                add_exception_note(
                    exc, f"Agent resource cleanup also failed: {cleanup_error}"
                )
            trainer._artifacts.fail_safely(
                exc,
                trainer.state,
                metrics_path=(
                    trainer._metrics.history_path
                    if trainer._metrics is not None
                    else None
                ),
                episodes_path=str(episodes_path) if episodes_path is not None else None,
            )
            self._run_reporter.failed(
                exc,
                trainer.state,
                metrics_path=(
                    trainer._metrics.history_path
                    if trainer._metrics is not None
                    else None
                ),
                episodes_path=str(episodes_path) if episodes_path is not None else None,
                artifact_paths=trainer._artifacts.display_paths(include_result=True),
            )
            raise
        else:
            await trainer.close(
                flush=not paused,
                finalize_artifacts=False,
            )
            await self.workflow.close()
            trainer._artifacts.finish(
                trainer.state,
                status="paused" if paused else "success",
                metrics_path=trainer._metrics.history_path,
                episodes_path=str(episodes_path) if episodes_path is not None else None,
                sampler_step=trainer._sampler_checkpoint.saved_step,
            )
            self._run_reporter.complete(
                trainer.state,
                paused=paused,
                metrics_path=trainer._metrics.history_path,
                episodes_path=str(episodes_path) if episodes_path is not None else None,
                artifact_paths=trainer._artifacts.display_paths(include_result=True),
                sampler_step=trainer._sampler_checkpoint.saved_step,
            )
        finally:
            if first_update is not None:
                await first_update.close()
            trainer._checkpoint.end()
        return trainer.state
