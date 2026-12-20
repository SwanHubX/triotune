"""Asynchronous rollout and optimization orchestration for PPO-family trainers.

The algorithm-specific building blocks live under :mod:`trainer.ppo`; this
module owns the lifecycle that connects them to PyTRIO clients.  A trainer can
run actor-only updates, or coordinate an independent PyTRIO critic alongside
the actor update.
"""

from __future__ import annotations

import asyncio
import inspect
import itertools
import math
import sys
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import numpy as np
import pytrio as trio
from tqdm import tqdm

from ..api.cli_args import PPOConfig, _resolve_media_config_context
from ..api.client_api import call_async
from ..api.tokenizer_api import cache_tokenizer_size, load_tokenizer
from ..api.capabilities import validate_operation, validate_image_config_capability
from ..api.media import inspect_local_media_adapter, require_media_dependencies
from ..dataset import dataset_provenance_metadata
from ..utils.artifacts import RunArtifacts
from ..utils.checkpoint import TrainingCheckpoint, save_checkpoint_async, training_limit
from ..utils.dataloader import (
    EpochProgress,
    ReplayableEpochRows,
    is_sized_random_access,
    iter_batches,
    iter_replayable_batches,
    num_batches,
    planned_update_total,
    validate_iterable_replay,
)
from ..utils.exception_compat import add_exception_note
from ..utils.lifecycle import FirstUpdateStatus, RunReporter, first_update_step
from ..utils.metrics import MetricsAPI
from ..utils.sampler_checkpoint import SamplerCheckpoint
from ..utils.terminal import (
    PPO_EVAL_FIELDS,
    PPO_TRAIN_FIELDS,
    write_progress_metrics,
    write_step_progress,
)
from ..utils.token_usage import SampleTokens
from .ppo.actor import PPOActor
from .ppo.advantages import PPOAlgorithmPlan
from .ppo.critic import Critic, PyTRIOCritic, validate_critic_inputs
from .ppo.minibatch import MinibatchPlan, plan_minibatches
from .ppo.rollout import (
    filter_informative_groups,
    gather_cancel_on_error,
    generate_rollouts,
    score_reference,
)
from .ppo.trajectory import PPOState, PreparedBatch, Trajectory, validate_policy_versions
from .rollout_pipeline import RolloutTiming, run_rollout_pipeline

if TYPE_CHECKING:
    from ..agentrl.runtime.sampling import SamplingSnapshot


def _accepts_partitions(method: Callable) -> bool:
    """Recognize explicit or forwarded support for the shared-plan keyword."""
    parameters = inspect.signature(method).parameters
    parameter = parameters.get("partitions")
    return (
        parameter is not None
        and parameter.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
    ) or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values())


@dataclass(frozen=True, slots=True)
class _RolloutSnapshot:
    """Keep the exported sampling client and its behavior-policy version together."""

    client: Any
    policy_version: int
    snapshot_id: str


@dataclass(slots=True)
class _CollectedRollout:
    """Hold collected trajectories and their uncommitted source boundaries."""

    snapshot: _RolloutSnapshot
    trajectories: list[Trajectory]
    usage: SampleTokens
    metrics: dict[str, float]
    seconds: float
    exhausted: bool
    start_cursor: int
    end_cursor: int
    first_group: int
    next_group: int
    completed_epochs: int | None = None


class PPOTrainer:
    """Async PyTRIO trainer with config-selected advantages and policy objectives.

    ``train`` replays training prompts according to the configured epoch or
    update target; ``step`` accepts custom workflows' complete
    trajectories. PPO creates a separate PyTRIO critic by default;
    callers can still inject an alternative Critic. Initialization is lazy.
    ``max_steps``/``save_every`` count rollout updates, not optimizer minibatches.
    ``eval_dataset`` must be replayable when periodic evaluation is enabled;
    evaluation samples the current actor and scores the same task reward without
    reference/critic scoring or any optimizer update.
    """

    # ------------------------------------------------------------------
    # Trainer construction and dependency ownership
    # ------------------------------------------------------------------

    def __init__(
        self,
        model: str | None = None,
        args: PPOConfig | None = None,
        train_dataset: Iterable[Mapping[str, Any]] | None = None,
        reward_fn: Callable | None = None,
        *,
        eval_dataset: Iterable[Mapping[str, Any]] | None = None,
        reference_model: str | None = None,
        critic: Critic | None = None,
        lora_rank: int | None = None,
        training_client=None,
        critic_training_client=None,
        tokenizer=None,
        reference_client=None,
        service_client=None,
        algorithm_plan: PPOAlgorithmPlan | None = None,
        plan: PPOAlgorithmPlan | None = None,
    ) -> None:
        """Create a lazy PPO trainer and validate actor/critic ownership.

        Clients are accepted as dependencies for tests and custom workflows;
        missing clients are created during :meth:`initialize`.
        """
        self.args = _resolve_media_config_context(args or PPOConfig())
        self.args.validate_minibatches()
        configured_model = self.args.model
        if model is None and configured_model is not None:
            model = configured_model.name
        if reference_model is None and self.args.reference is not None:
            reference_model = self.args.reference.name
        if lora_rank is None:
            lora_rank = (
                configured_model.lora_rank if configured_model is not None else 32
            )
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a PyTRIO base-model ID.")
        if reference_model is not None and (
            not isinstance(reference_model, str) or not reference_model.strip()
        ):
            raise ValueError(
                "reference_model must be a non-empty model ID when provided."
            )
        if (
            isinstance(lora_rank, bool)
            or not isinstance(lora_rank, int)
            or lora_rank < 1
        ):
            raise ValueError("lora_rank must be a positive integer.")
        self.model, self.reference_model = (
            model.strip(),
            reference_model.strip() if reference_model is not None else None,
        )
        if (
            critic is not None or critic_training_client is not None
        ) and not self.args.use_critic:
            raise ValueError("A critic requires use_critic=True.")
        if critic is not None and critic_training_client is not None:
            raise ValueError(
                "Supply either critic or critic_training_client, not both."
            )
        if training_client is not None and training_client is critic_training_client:
            raise ValueError("Actor and critic must use independent training clients.")
        self.train_dataset, self.eval_dataset, self.reward_fn, self.critic = (
            train_dataset,
            eval_dataset,
            reward_fn,
            critic,
        )
        self.lora_rank = lora_rank
        self._client, self._tokenizer = training_client, tokenizer
        self._reference, self._service = reference_client, service_client
        self._critic_client = critic_training_client
        if algorithm_plan is not None and plan is not None:
            raise ValueError("Supply either algorithm_plan or plan, not both.")
        configured_plan = getattr(self.args, "algorithm_plan", None)
        if (
            sum(value is not None for value in (algorithm_plan, plan, configured_plan))
            > 1
        ):
            raise ValueError("Supply only one PPO algorithm plan.")
        self.algorithm_plan = algorithm_plan or plan or configured_plan
        self._owns_critic = self.args.use_critic and critic is None
        self._actor = None
        self._sampling = None
        self._next_group = 0
        self._metrics = None
        self._sample_input_tokens = 0
        self._sample_output_tokens = 0
        self._eval_sample_input_tokens = 0
        self._eval_sample_output_tokens = 0
        self._last_eval_step: int | None = None
        self._rollout_metrics: dict[str, float] = {}
        self.state = PPOState()
        self.args.rollout._validate_async_schedule()
        self._checkpoint = TrainingCheckpoint(
            self.args,
            "ppo",
            train_dataset,
            eval_dataset,
            identity={
                "model": self.model,
                "lora_rank": lora_rank,
                "reference": self.reference_model,
            },
        )
        self._sampler_checkpoint = SamplerCheckpoint.from_config(self._checkpoint.config, "ppo")
        self._rollout_schedule = self._checkpoint.rollout_schedule
        self._async_update_failed = False
        self._rollout_input_snapshot = (
            self.args.rollout.async_rollouts,
            self.args.rollout.rollout_prefetch_capacity,
            self.args.rollout.max_policy_staleness,
            self.args.checkpoint.resume_from,
        )
        self._artifacts = RunArtifacts(
            self.args.algorithm_name,
            self.args,
            model=self.model,
            lora_rank=self.lora_rank,
            train_dataset=self.train_dataset,
            eval_dataset=self.eval_dataset,
            metadata={"reference_model": self.reference_model or self.model},
        )
        self._run_reporter = RunReporter(
            self.args.algorithm_name,
            self.args,
            model=self.model,
            lora_rank=self.lora_rank,
            train_dataset=self.train_dataset,
            eval_dataset=self.eval_dataset,
            reference_model=self.reference_model or self.model,
            critic_enabled=self.args.use_critic,
            artifacts=self._artifacts,
        )
        if self._checkpoint.enabled and any(
            value is not None
            for value in (
                critic,
                self.algorithm_plan,
                training_client,
                critic_training_client,
                reference_client,
                tokenizer,
            )
        ):
            raise ValueError(
                "Complete PPO checkpoints require owned PyTRIO clients and built-in algorithm plans."
            )

    # ------------------------------------------------------------------
    # Client initialization and reference-model setup
    # ------------------------------------------------------------------

    @property
    def tokenizer(self):
        """Expose the initialized actor tokenizer for exact AgentRL rendering."""

        if self._tokenizer is None:
            raise RuntimeError(
                "PPOTrainer must be initialized before reading tokenizer."
            )
        return self._tokenizer

    async def initialize(self) -> None:
        """Create clients, tokenizers, reporters, and the actor exactly once."""

        self.args.validate_minibatches()
        if self._actor is not None:
            return

        image_validation = {}
        if self.args.data.media.enabled:
            if self._service is None:
                self._service = trio.ServiceClient(**self._checkpoint.config.session_kwargs())
            roles = [("actor", self.model, "training", ("training", "sampling"))]
            if self.args.use_critic:
                roles.append(("critic", self.model, "training", ("training", "scoring")))
            if self.args.kl_ctl or self.args.reference_kl_coef:
                roles.append(("reference", self.reference_model or self.model, "sampling", ("scoring",)))
            for component, model_id, transport, operations in roles:
                capability = await validate_operation(self._service, model_id, transport)
                image_validation[component] = validate_image_config_capability(
                    self.args,
                    capability,
                    component=component,
                    operations=operations,
                )
            if any("unknown" in operations.values() for operations in image_validation.values()):
                require_media_dependencies(component="actor")
                unknown_validation = {}
                for component, model_id, _, _ in roles:
                    operations = image_validation[component]
                    if "unknown" not in operations.values():
                        continue
                    report = await asyncio.to_thread(
                        inspect_local_media_adapter,
                        model_id,
                        component=component,
                        template_name=self.args.data.template_name,
                        trust_remote_code=getattr(
                            self.args.model, "trust_remote_code", None
                        ),
                    )
                    unknown_validation[component] = {
                        "operations": operations,
                        **report,
                    }
                image_validation = unknown_validation

        # Create the actor client and tokenizer lazily so construction remains
        # side-effect free for configuration and dependency-injection tests.
        with self._artifacts.preparing():
            if self._client is None:
                if self._service is None:
                    self._service = trio.ServiceClient(**self._checkpoint.config.session_kwargs())
                self._client = await self._checkpoint.create_client_async(
                    self._service,
                    base_model=self.model,
                    rank=self.lora_rank,
                    seed=self.args.seed,
                )
            trust_remote_code = getattr(self.args.model, "trust_remote_code", None)
            if self._tokenizer is None:
                # The SDK exposes no asynchronous tokenizer getter, so keep this
                # blocking call off the event loop.
                self._tokenizer = await asyncio.to_thread(
                    load_tokenizer, self._client, trust_remote_code
                )
            if image_validation:
                self._artifacts.metadata["image_validation"] = image_validation
            if trust_remote_code is not None:
                cache_tokenizer_size(self._client, self._tokenizer)

            # The built-in critic is a separate LoRA run with its own optimizer and
            # random seed; an injected critic remains fully owned by the caller.
            if self._owns_critic:
                token_ids = self.args.critic_token_ids
                if token_ids is None:
                    markers = [
                        self._tokenizer.encode(text, add_special_tokens=False)
                        for text in ("1", "0")
                    ]
                    if any(len(ids) != 1 for ids in markers) or markers[0] == markers[1]:
                        raise ValueError(
                            "Set critic_token_ids to two distinct existing single-token markers."
                        )
                    token_ids = (int(markers[0][0]), int(markers[1][0]))
                if self._critic_client is None:
                    if self._service is None:
                        self._service = trio.ServiceClient(**self._checkpoint.config.session_kwargs())
                    self._critic_client = await self._checkpoint.create_client_async(
                        self._service,
                        component="critic",
                        base_model=self.model,
                        rank=self.args.critic_lora_rank or self.lora_rank,
                        seed=None if self.args.seed is None else self.args.seed + 1,
                    )
                if self._critic_client is self._client:
                    raise ValueError(
                        "Actor and critic must use independent training clients."
                    )
                if trust_remote_code is not None:
                    cache_tokenizer_size(self._critic_client, self._tokenizer)
                self.critic = PyTRIOCritic(
                    self._critic_client,
                    self._checkpoint.config,
                    token_ids,
                    total_steps=self._checkpoint.optimizer_horizons["critic"],
                )

            # Actor and critic remain independent training clients, but one PPO
            # experiment owns one metric run with component-specific namespaces.
            name = self.args.run_name or f"{self.model.rsplit('/', 1)[-1]}-ppo-family"
            self._metrics = MetricsAPI.from_config(
                self.args,
                default_name=name,
                metadata={
                    "model": self.model,
                    "lora_rank": self.lora_rank,
                    "components": ["actor", "critic"] if self._owns_critic else ["actor"],
                    "dataset_provenance": dataset_provenance_metadata(
                        self.train_dataset, self.eval_dataset
                    ),
                },
                logging_steps=self.args.logging_steps,
                defer_start=True,
            )
            self._actor = PPOActor(
                self._client,
                self.args,
                self.algorithm_plan,
                total_steps=self._checkpoint.optimizer_horizons["actor"],
            )
            self._checkpoint.restore(self)

    async def _ensure_run_started(
        self,
        *,
        algorithm: str | None = None,
        agent_config: Any | None = None,
        episode_path: str | None = None,
        create_episodes: bool = True,
        config_overrides: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> None:
        """Start artifacts and reporting before the first optimizer update."""

        paths = self._artifacts.start(
            algorithm=algorithm or self.args.algorithm_name,
            agent_config=agent_config,
            episode_path=episode_path,
            create_episodes=create_episodes,
            config_overrides=config_overrides,
        )
        self._checkpoint.bind_run_directory(
            paths.run_dir if paths is not None else None,
            state_dir=paths.state if paths is not None else None,
        )
        await self.initialize()
        if paths is None:
            self._metrics.start()
        else:
            self._metrics.start(log_dir=str(paths.logs))
        self._artifacts.register_local(
            "metrics", self._metrics.history_path, kind="metrics"
        )

    async def _references(self, trajectories):
        """Populate fixed-reference scores for reward or actor-loss KL."""

        if not (self.args.kl_ctl or self.args.reference_kl_coef) or all(
            t.reference_logprobs is not None for t in trajectories
        ):
            return
        if self._reference is None:
            if self._service is None:
                self._service = trio.ServiceClient(**self._checkpoint.config.session_kwargs())
            # A separate base-model client stays fixed and is never refreshed
            # with policy weights. Callers may inject a frozen reference.
            self._reference = await call_async(
                self._service,
                "create_sampling_client",
                base_model=self.reference_model or self.model,
            )
        await score_reference(self._reference, trajectories)

    async def create_sampling_snapshot(
        self,
        *,
        stop=None,
        temperature: float = 1.0,
        top_p: float = 1.0,
    ) -> SamplingSnapshot:
        """Export current actor weights for an entire custom agent batch.

        The returned sampling client is a fixed exported policy. Collection may
        continue from that client while the training client updates newer actor
        weights, but one logical rollout must never switch snapshots mid-run.
        Consumers must enforce policy-version staleness when the completed
        rollout later enters ``step``.
        """
        from ..agentrl.runtime.sampling import PyTRIOAgentSampler, SamplingSnapshot

        await self.initialize()
        self._sampling = await call_async(
            self._client, "save_weights_and_get_sampling_client"
        )
        return SamplingSnapshot(
            f"step-{self.state.global_step}-{uuid4().hex}",
            PyTRIOAgentSampler(
                self._sampling,
                self._tokenizer,
                stop=stop,
                temperature=temperature,
                top_p=top_p,
            ),
            self._tokenizer,
            policy_version=self.state.global_step,
        )

    async def publish_metrics(self, metrics: Mapping[str, float]) -> dict[str, float]:
        """Publish custom workflow metrics through the trainer-owned reporter."""
        await self._ensure_run_started()
        payload = self._metrics.publish(metrics, step=self.state.global_step)
        self.state.metrics.update(payload)
        return payload

    # ------------------------------------------------------------------
    # Rollout-batch preparation and actor/critic optimization
    # ------------------------------------------------------------------

    def _prepare_critic_update(self, batch: PreparedBatch, partitions: MinibatchPlan):
        """Preflight the critic and adapt its update arguments before backward.

        Legacy injected critics can consume a single partition without a new
        keyword. Multiple partitions require explicit plan support; silently
        handing over the full batch would lose the shared update boundaries.
        """
        inputs = (batch.trajectories, batch.returns, batch.masks)
        validate_critic_inputs(*inputs)
        options = {"partitions": partitions}
        if not _accepts_partitions(self.critic.update):
            if len(partitions.partitions) != 1:
                raise ValueError(
                    "Custom critic.update must accept partitions to consume "
                    "the shared comparison-group minibatch plan."
                )
            # Remove masked rows even when the legacy implementation cannot
            # inspect the plan. Keep its original three-argument call contract.
            part = partitions.partitions[0]
            inputs = tuple(part.select(rows) for rows in inputs)
            options = {}

        validator = getattr(self.critic, "validate_update", None)
        if validator is not None:
            # Older optional validators may keep the three-argument signature
            # even after their update method learns to accept a shared plan.
            validation_options = options if _accepts_partitions(validator) else {}
            validator(*inputs, **validation_options)
        return inputs, options

    @first_update_step("Preparing the first policy training update")
    async def step(
        self,
        trajectories: list[Trajectory],
        *,
        max_staleness: int = 0,
        _train_data_cursor: int | None = None,
        _completed_epochs: int | None = None,
    ) -> dict[str, float]:
        """Update one frozen rollout batch.

        The actor and critic consume the same prepared targets.  When both are
        present they use independent clients and can therefore update in
        parallel.  A trainer instance must not receive concurrent ``step``
        calls.
        """
        self.args.validate_minibatches()
        await self._ensure_run_started()
        if not str(self._artifacts.run_algorithm).startswith("agent-"):
            self._run_reporter.start(
                state_dir=self._checkpoint.directory if self._checkpoint.enabled else None,
                metrics_path=self._metrics.history_path,
                artifact_paths=self._artifacts.display_paths(include_result=False),
            )
        self._checkpoint.require_training_loop()
        if not trajectories:
            raise ValueError("An update requires nonempty trajectories.")
        # Validate provenance before reference scoring or critic work. The
        # actor repeats this check as a defense for callers using it directly.
        validate_policy_versions(
            trajectories,
            current_version=self.state.global_step,
            max_staleness=max_staleness,
        )
        policy_ages = [
            self.state.global_step - trajectory.policy_version
            for trajectory in trajectories
            if type(trajectory.policy_version) is int
        ]
        await self.initialize()
        initial_actor_tokens = self._actor.train_tokens
        initial_critic_tokens = int(getattr(self.critic, "train_tokens", 0))
        start = time.perf_counter()
        await self._references(trajectories)
        if self.critic is not None:
            values = await self.critic.compute_values(trajectories)
            if len(values) != len(trajectories):
                raise ValueError("Critic must return one T+1 value row per trajectory.")
            for t, row in zip(trajectories, values, strict=True):
                t.values = list(row)
        batch = await self._actor.prepare(trajectories)
        # Validate both components synchronously before concurrent backward or
        # optim_step calls; cancellation cannot undo an acknowledged update.
        partitions = plan_minibatches(
            batch.trajectories, batch.masks, self.args.ppo_n_minibatches,
        )
        self._actor.validate_update(batch, partitions=partitions)
        if self.critic is not None:
            critic_inputs, critic_options = self._prepare_critic_update(batch, partitions)
        prepared_at = time.perf_counter()
        try:
            if self.critic is None:
                metrics = await self._actor.update(batch, partitions=partitions)
            else:
                # Both optimizers consume frozen targets and use separate
                # clients, so their remote updates can safely run concurrently.
                metrics, critic_stats = await gather_cancel_on_error(
                    [
                        self._actor.update(batch, partitions=partitions),
                        self.critic.update(*critic_inputs, **critic_options),
                    ]
                )
                metrics.update(critic_stats)
        finally:
            # Preserve optimizer counters even if a later remote update fails.
            self.state.optimizer_steps = self._actor.optimizer_steps
            self.state.critic_optimizer_steps = getattr(
                self.critic, "optimizer_steps", 0
            )
            self._sampling = None
        self.state.global_step += 1
        total_actor_tokens = self._actor.train_tokens
        total_critic_tokens = int(getattr(self.critic, "train_tokens", 0))
        actor_tokens = total_actor_tokens - initial_actor_tokens
        critic_tokens = total_critic_tokens - initial_critic_tokens
        # Outcome statistics describe logical candidates; token usage and
        # physical trajectory counts continue to describe actual remote work.
        logical = {
            t.logical_sequence_id if t.rollout_id else ("row", i): t
            for i, t in enumerate(trajectories)
        }
        rewards = [t.reward for t in logical.values()]
        active_logprobs = [
            logprob
            for trajectory in batch.trajectories
            for logprob, active in zip(
                trajectory.logprobs, trajectory.loss_mask, strict=True
            )
            if active
        ]
        active_advantages = [
            value
            for row, mask in zip(batch.advantages, batch.masks, strict=True)
            for value, active in zip(row, mask, strict=True)
            if active
        ]
        active_returns = [
            value
            for row, mask in zip(batch.returns, batch.masks, strict=True)
            for value, active in zip(row, mask, strict=True)
            if active
        ]
        lengths = [len(t.completion_tokens) for t in trajectories]
        reward_components = {
            name: [
                trajectory.reward_components[name]
                for trajectory in logical.values()
                if name in trajectory.reward_components
            ]
            for name in {
                name
                for trajectory in logical.values()
                for name in trajectory.reward_components
            }
        }
        reference_differences = [
            behavior - reference
            for trajectory in batch.trajectories
            if trajectory.reference_logprobs is not None
            for behavior, reference, active in zip(
                trajectory.logprobs,
                trajectory.reference_logprobs,
                trajectory.loss_mask,
                strict=True,
            )
            if active
        ]
        overlong_penalties = []
        if self.args.overlong_tokens:
            logical_lengths = {}
            for index, trajectory in enumerate(trajectories):
                key = (
                    trajectory.logical_sequence_id
                    if trajectory.rollout_id
                    else ("row", index)
                )
                logical_lengths[key] = logical_lengths.get(key, 0) + sum(
                    trajectory.loss_mask
                )
            for length in logical_lengths.values():
                excess = max(
                    0,
                    length - (self.args.max_tokens - self.args.overlong_tokens),
                )
                overlong_penalties.append(
                    min(1.0, excess / self.args.overlong_tokens)
                    * self.args.overlong_penalty_factor
                )
        metrics.update(
            {
                "reward/mean": float(np.mean(rewards)),
                "reward/std": float(np.std(rewards)),
                "reward/min": float(np.min(rewards)),
                "reward/max": float(np.max(rewards)),
                "policy/entropy_sampled": float(-np.mean(active_logprobs)),
                "advantage/mean": float(np.mean(active_advantages)),
                "advantage/std": float(np.std(active_advantages)),
                "return/mean": float(np.mean(active_returns)),
                "return/std": float(np.std(active_returns)),
                "rollout/completion_length_mean": float(np.mean(lengths)),
                "rollout/completion_length_min": float(np.min(lengths)),
                "rollout/completion_length_max": float(np.max(lengths)),
                "rollout/truncated_fraction": float(
                    np.mean([t.truncated for t in trajectories])
                ),
                "train/trajectories": float(len(trajectories)),
                "train/logical_rollouts": float(
                    len(
                        {t.rollout_id or ("row", i) for i, t in enumerate(trajectories)}
                    )
                ),
                "train/logical_sequences": float(len(logical)),
                "train/action_tokens": float(
                    sum(sum(t.effective_action_weights) for t in batch.trajectories)
                ),
                "train/prompt_groups": float(len({t.group_id for t in trajectories})),
                "train/reward_groups": float(
                    len({t.comparison_group_id for t in trajectories})
                ),
                "train/policy_staleness_max": float(max(policy_ages, default=0)),
                "train/policy_staleness_mean": float(
                    np.mean(policy_ages) if policy_ages else 0.0
                ),
                "train/optimizer_steps": float(self.state.optimizer_steps),
                "train/learning_rate": metrics.pop("optim/lr", self.args.learning_rate),
                "usage/actor_train_tokens": float(actor_tokens),
                "usage/actor_train_tokens_total": float(total_actor_tokens),
                "usage/critic_train_tokens": float(critic_tokens),
                "usage/critic_train_tokens_total": float(total_critic_tokens),
                "usage/train_tokens": float(actor_tokens + critic_tokens),
                "usage/train_tokens_total": float(
                    total_actor_tokens + total_critic_tokens
                ),
                "time/prepare": prepared_at - start,
                "time/update": time.perf_counter() - prepared_at,
            }
        )
        if reference_differences:
            sampled_kl = float(np.mean(reference_differences))
            estimated_kl = [
                difference
                if self.args.kl_estimator == "k1"
                else 0.5 * difference**2
                if self.args.kl_estimator == "k2"
                else math.expm1(min(700.0, -difference)) + difference
                for difference in reference_differences
            ]
            metrics["policy/reference_kl_sampled"] = sampled_kl
            if self.args.kl_ctl:
                metrics["reward/kl_penalty_mean"] = float(
                    np.mean(
                        [
                            -self.args.kl_ctl * max(-10.0, min(10.0, value))
                            for value in estimated_kl
                        ]
                    )
                )
        if overlong_penalties:
            metrics.update(
                {
                    "reward/overlong_penalty_mean": float(np.mean(overlong_penalties)),
                    "rollout/overlong_fraction": float(
                        np.mean([value > 0 for value in overlong_penalties])
                    ),
                }
            )
        if set(rewards) <= {0.0, 1.0}:
            metrics["reward/success_rate"] = float(np.mean(rewards))
        for name, values in reward_components.items():
            metrics[f"reward/{name}/mean"] = float(np.mean(values))
        if "success" in reward_components:
            metrics["reward/success_rate"] = float(
                np.mean(reward_components["success"])
            )
        metrics.update(self._rollout_metrics)
        self._rollout_metrics = {}
        if _completed_epochs is not None:
            metrics["train/epoch"] = float(_completed_epochs)
        elif (
            self._checkpoint.in_train_loop
            and self.train_dataset is not None
            and hasattr(self.train_dataset, "__len__")
            and len(self.train_dataset) > 0
        ):
            cursor = (
                self.state.data_cursor
                if _train_data_cursor is None
                else _train_data_cursor
            )
            metrics["train/epoch"] = cursor / len(self.train_dataset)
        action_weight = metrics["train/action_tokens"]
        loss_weight = (
            action_weight
            if self.args.loss_aggregation == "token_mean"
            else metrics["train/trajectories"]
            if self.args.loss_aggregation in {"seq_mean", "constant"}
            else metrics["train/prompt_groups"]
        )
        weights = {
            name: action_weight
            for name in metrics
            if name.startswith(("policy/", "advantage/", "return/"))
            or (
                name.startswith("critic/")
                and name
                not in {
                    "critic/grad_norm",
                    "critic/learning_rate",
                    "critic/optimizer_steps",
                    "critic/minibatches_configured",
                    "critic/active_trajectories",
                    "critic/active_prompt_groups",
                    "critic/minibatches",
                    "critic/optimizer_steps_this_batch",
                }
            )
        }
        weights["train/loss"] = loss_weight
        weights.update(
            {
                name: metrics["train/trajectories"]
                for name in metrics
                if name.startswith(("reward/", "rollout/completion_length"))
                or name == "rollout/truncated_fraction"
            }
        )
        self.state.metrics = self._metrics.record(
            metrics,
            step=self.state.global_step,
            weights=weights,
        )
        if self.args.save_every and self.state.global_step % self.args.save_every == 0:
            await self.save_checkpoint()
        if self._checkpoint.loop_owner is None and self._sampler_checkpoint.due(
            self.state.global_step
        ):
            await self.save_sampler_checkpoint_async()
        self._artifacts.snapshot(
            self.state, metrics_path=self._metrics.history_path
        )
        if not str(self._artifacts.run_algorithm).startswith("agent-"):
            self._run_reporter.log_step(
                step=self.state.global_step,
                total=self.args.max_steps,
                metrics=self.state.metrics,
                terminal=not self._checkpoint.in_train_loop,
            )
        return self.state.metrics

    # ------------------------------------------------------------------
    # Checkpointing and run finalization
    # ------------------------------------------------------------------

    async def save_sampler_checkpoint_async(self, *, final: bool = False) -> str | None:
        """Export actor weights for Playground; never export the critic."""
        if not self._sampler_checkpoint.due(self.state.global_step, final=True):
            return self.state.sampler_checkpoint_path
        await self.initialize()
        path = await self._sampler_checkpoint.save_async(
            self._client, self.state, self._metrics, final=final
        )
        self._checkpoint.publish(self)
        return path

    async def save_checkpoint(self, *, final: bool = False) -> str:
        """Save owned actor and critic states and return the actor checkpoint."""
        await self.initialize()

        async def actor_save():
            self.state.checkpoint_path = await save_checkpoint_async(
                self._client, "ppo", self.state.global_step, config=self._checkpoint.config, final=final
            )

        async def critic_save():
            self.state.critic_checkpoint_path = await self.critic.save_checkpoint(
                self.state.global_step, final=final
            )

        jobs = [actor_save()]
        if self._owns_critic:
            jobs.append(critic_save())
        await gather_cancel_on_error(jobs)
        self._metrics.log_text(
            key="checkpoint/actor_path",
            data=self.state.checkpoint_path,
            step=self.state.global_step,
        )
        if self.state.critic_checkpoint_path is not None:
            self._metrics.log_text(
                key="checkpoint/critic_path",
                data=self.state.critic_checkpoint_path,
                step=self.state.global_step,
            )
        self._checkpoint.remote_saved(self)
        return self.state.checkpoint_path

    async def close(
        self,
        *,
        state="success",
        error=None,
        flush=True,
        finalize_artifacts=True,
    ) -> None:
        """Finish the experiment reporter; injected critics retain ownership."""

        self._artifacts.release_reservation()
        if self._metrics is not None:
            # Reporter shutdown remains on the main thread because some
            # backends restore process-level signal handlers when they finish.
            self._metrics.finish(state=state, error=error, flush=flush)
        if not finalize_artifacts:
            return
        if state == "success":
            self._artifacts.finish(
                self.state,
                metrics_path=(
                    self._metrics.history_path if self._metrics is not None else None
                ),
                sampler_step=self._sampler_checkpoint.saved_step,
            )
            self._run_reporter.complete(
                self.state,
                metrics_path=(
                    self._metrics.history_path if self._metrics is not None else None
                ),
                artifact_paths=self._artifacts.display_paths(include_result=True),
                sampler_step=self._sampler_checkpoint.saved_step,
            )

    # ------------------------------------------------------------------
    # Dataset-driven rollout collection and training entry point
    # ------------------------------------------------------------------

    async def _collect(self, rows):
        """Generate and filter rollouts until one complete batch is available."""

        if self._sampling is None:
            self._sampling = await call_async(
                self._client, "save_weights_and_get_sampling_client"
            )
        trajectories, metrics, _, _, raw_rows = await self._collect_rollout_groups(
            rows, self._record_sample_usage
        )
        self._last_collected_rows = raw_rows
        if metrics:
            self._rollout_metrics = metrics
        return trajectories

    async def _export_rollout_snapshot(self) -> _RolloutSnapshot:
        """Export the actor between updates and bind the version to its client."""

        version = self.state.global_step
        client = await call_async(self._client, "save_weights_and_get_sampling_client")
        snapshot_id = getattr(client, "sampling_run_cuid", None)
        if not isinstance(snapshot_id, str) or not snapshot_id:
            snapshot_id = f"step-{version}"
        return _RolloutSnapshot(
            client, version, snapshot_id
        )

    async def _collect_prefetched(
        self,
        rows,
        snapshot: _RolloutSnapshot,
        *,
        start_cursor: int,
        first_group: int,
    ) -> _CollectedRollout:
        """Collect from a fixed snapshot with batch-local metrics and usage."""

        started = time.perf_counter()
        input_tokens = output_tokens = 0

        def record_usage(usage: SampleTokens) -> None:
            nonlocal input_tokens, output_tokens
            input_tokens += usage.input_tokens
            output_tokens += usage.output_tokens

        trajectories, metrics, exhausted, next_group, raw_rows = (
            await self._collect_rollout_groups(
                rows,
                record_usage,
                snapshot=snapshot,
                first_group=first_group,
            )
        )
        end_cursor = start_cursor + raw_rows
        exhausted = exhausted or bool(getattr(rows, "exhausted", False))
        if is_sized_random_access(self.train_dataset) and len(self.train_dataset):
            exhausted = exhausted or end_cursor % len(self.train_dataset) == 0
        return _CollectedRollout(
            snapshot,
            trajectories,
            SampleTokens(input_tokens, output_tokens),
            metrics,
            time.perf_counter() - started,
            exhausted,
            start_cursor,
            end_cursor,
            first_group,
            next_group,
        )

    async def _collect_rollout_groups(
        self,
        rows,
        record_usage,
        *,
        snapshot: _RolloutSnapshot | None = None,
        first_group: int | None = None,
    ) -> tuple[list[Trajectory], dict[str, float], bool, int, int]:
        """Assemble complete prompt groups and refill using the same sampler."""

        accepted, empty = [], 0
        sampled_groups = rejected_groups = refill_count = 0
        group_count = 0
        exhausted = False
        next_group = self._next_group if first_group is None else first_group
        raw_rows = 0
        while group_count < self.args.batch_size:
            remaining = self.args.batch_size - group_count
            source = list(itertools.islice(rows, remaining))
            if not source:
                exhausted = True
                break
            batch_first_group = next_group
            generated = await generate_rollouts(
                self._sampling if snapshot is None else snapshot.client,
                self._tokenizer,
                source,
                self.reward_fn,
                self.args,
                first_group=batch_first_group,
                sample_usage_callback=record_usage,
            )
            next_group += len(source)
            raw_rows += len(source)
            if snapshot is None:
                # The synchronous wrapper owns the sampler and update boundary.
                version = self.state.global_step
                snapshot_id = getattr(
                    self._sampling, "sampling_run_cuid", f"step-{version}"
                )
                self._next_group = next_group
            else:
                version = snapshot.policy_version
                snapshot_id = snapshot.snapshot_id
            for trajectory in generated:
                trajectory.policy_version = version
                trajectory.snapshot_id = snapshot_id
            sampled_groups += len(source)
            if self.args.dynamic_sampling:
                filtered = filter_informative_groups(generated)
                rejected_groups += len(source) - len(
                    {trajectory.group_id for trajectory in filtered}
                )
                generated = filtered
                if (
                    len({trajectory.group_id for trajectory in accepted + generated})
                    < self.args.batch_size
                ):
                    refill_count += 1
            accepted.extend(generated)
            group_count = len({t.group_id for t in accepted})
            empty = empty + 1 if not generated else 0
            if empty >= self.args.max_empty_batches:
                raise RuntimeError(
                    "Dynamic sampling found too many consecutive uninformative batches."
                )
            if snapshot is not None and len(source) < remaining:
                exhausted = True
                break
        metrics = {}
        if self.args.dynamic_sampling:
            metrics = {
                "rollout/degenerate_group_fraction": (
                    rejected_groups / sampled_groups if sampled_groups else 0.0
                ),
                "rollout/rejected_groups": float(rejected_groups),
                "rollout/refill_count": float(refill_count),
            }
        return accepted, metrics, exhausted, next_group, raw_rows

    def _record_sample_usage(self, usage: SampleTokens) -> None:
        """Accumulate authoritative PyTRIO sampling usage across refill calls."""

        self._sample_input_tokens += usage.input_tokens
        self._sample_output_tokens += usage.output_tokens

    # ------------------------------------------------------------------
    # Reward evaluation shared by every PPO-family preset
    # ------------------------------------------------------------------

    def _evaluation_batches(
        self, dataset: Iterable[Mapping[str, Any]]
    ) -> Iterable[list[Mapping[str, Any]]]:
        """Yield validation prompts under the shared evaluation limits."""

        batch_size = self.args.eval_batch_size or self.args.batch_size
        yield from iter_batches(
            dataset,
            batch_size,
            max_batches=self.args.eval_max_batches,
        )

    def _publish_evaluation(self, metrics: Mapping[str, float]) -> dict[str, float]:
        """Store validation metrics without advancing any training counter."""

        values = {str(name): float(value) for name, value in metrics.items()}
        self._last_eval_step = self.state.global_step
        self.state.metrics.update(values)
        self._metrics.publish(values, step=self.state.global_step)
        return values

    async def evaluate(
        self,
        eval_dataset: Iterable[Mapping[str, Any]] | None = None,
    ) -> dict[str, float]:
        """Sample the current actor and aggregate task reward without updates.

        The method is algorithm-agnostic: PPO, GRPO, CISPO and every other
        preset share the same prompt rendering, rollout and reward contract.
        Evaluation deliberately skips reference scoring, critic values,
        advantage construction, backward and optimizer calls.
        """

        dataset = eval_dataset if eval_dataset is not None else self.eval_dataset
        if dataset is None:
            raise ValueError("eval_dataset is required for evaluate().")
        if not callable(self.reward_fn):
            raise ValueError("evaluate() requires reward_fn.")
        await self.initialize()
        sampler = await call_async(self._client, "save_weights_and_get_sampling_client")
        started = time.perf_counter()
        trajectories: list[Trajectory] = []
        prompt_count = 0
        batch_count = 0
        sample_input_tokens = 0
        sample_output_tokens = 0

        def record_usage(usage: SampleTokens) -> None:
            nonlocal sample_input_tokens, sample_output_tokens
            sample_input_tokens += usage.input_tokens
            sample_output_tokens += usage.output_tokens

        batch_size = self.args.eval_batch_size or self.args.batch_size
        progress = tqdm(
            self._evaluation_batches(dataset),
            total=num_batches(
                dataset,
                batch_size,
                max_batches=self.args.eval_max_batches,
            ),
            desc="PPO eval",
            unit="batch",
            dynamic_ncols=True,
        )
        for rows in progress:
            batch = await generate_rollouts(
                sampler,
                self._tokenizer,
                rows,
                self.reward_fn,
                self.args,
                first_group=prompt_count,
                sample_usage_callback=record_usage,
            )
            trajectories.extend(batch)
            prompt_count += len(rows)
            batch_count += 1
        if not trajectories:
            raise ValueError("eval_dataset must contain at least one prompt.")

        rewards = np.asarray([item.reward for item in trajectories], dtype=np.float64)
        lengths = np.asarray(
            [len(item.completion_tokens) for item in trajectories],
            dtype=np.float64,
        )
        self._eval_sample_input_tokens += sample_input_tokens
        self._eval_sample_output_tokens += sample_output_tokens
        metrics = {
            "eval/reward_mean": float(np.mean(rewards)),
            "eval/reward_std": float(np.std(rewards)),
            "eval/reward_min": float(np.min(rewards)),
            "eval/reward_max": float(np.max(rewards)),
            "eval/prompts": float(prompt_count),
            "eval/trajectories": float(len(trajectories)),
            "eval/batches": float(batch_count),
            "eval/completion_tokens": float(np.sum(lengths)),
            "eval/completion_length_mean": float(np.mean(lengths)),
            "eval/completion_length_min": float(np.min(lengths)),
            "eval/completion_length_max": float(np.max(lengths)),
            "eval/truncated_fraction": float(
                np.mean([item.truncated for item in trajectories])
            ),
            "usage/eval_sample_input_tokens": float(sample_input_tokens),
            "usage/eval_sample_output_tokens": float(sample_output_tokens),
            "usage/eval_sample_input_tokens_total": float(
                self._eval_sample_input_tokens
            ),
            "usage/eval_sample_output_tokens_total": float(
                self._eval_sample_output_tokens
            ),
            "time/eval": time.perf_counter() - started,
        }
        components = {
            name: [
                trajectory.reward_components[name]
                for trajectory in trajectories
                if name in trajectory.reward_components
            ]
            for name in {
                name
                for trajectory in trajectories
                for name in trajectory.reward_components
            }
        }
        if set(rewards.tolist()) <= {0.0, 1.0}:
            metrics["eval/success_rate"] = float(np.mean(rewards))
        for name, values in components.items():
            metrics[f"eval/reward_{name}_mean"] = float(np.mean(values))
        if "success" in components:
            metrics["eval/success_rate"] = float(np.mean(components["success"]))
        write_progress_metrics(progress, metrics, PPO_EVAL_FIELDS)
        return self._publish_evaluation(metrics)

    def _periodic_evaluation_due(self, step: int) -> bool:
        """Use the same evaluation boundary for prefetch and step finalization."""

        return (
            self.eval_dataset is not None
            and self.args.eval_steps > 0
            and step % self.args.eval_steps == 0
            and self._last_eval_step != step
        )

    async def _finish_train_step(
        self,
        progress,
        *,
        usage: SampleTokens,
        rollout_time: float,
        started: float,
        timing: RolloutTiming | None = None,
        publish_before_evaluation: bool = False,
    ) -> None:
        """Publish usage and progress, then run the scheduled evaluation."""

        self.state.metrics.update(
            self._metrics.publish(
                {
                    "usage/sample_input_tokens": float(usage.input_tokens),
                    "usage/sample_output_tokens": float(usage.output_tokens),
                    "usage/sample_input_tokens_total": float(self._sample_input_tokens),
                    "usage/sample_output_tokens_total": float(self._sample_output_tokens),
                },
                step=self.state.global_step,
            )
        )
        progress.update(1)
        write_step_progress(
            progress,
            self.state.metrics,
            PPO_TRAIN_FIELDS,
            log_callback=self._run_reporter.log_step,
        )
        metrics = {
            "time/rollout": rollout_time,
            "time/step": time.perf_counter() - started,
        }
        if timing is not None:
            metrics.update(
                timing.metrics(
                    staleness_mean=self.state.metrics["train/policy_staleness_mean"],
                    staleness_max=self.state.metrics["train/policy_staleness_max"],
                )
            )
            metrics.update(
                {
                    "pipeline/rollout_wait_seconds": timing.wait_seconds,
                    "pipeline/update_overlap_seconds": timing.overlap_seconds,
                    "pipeline/prefetch_queue_depth": float(timing.queue_depth),
                    "pipeline/snapshot_export_seconds": timing.snapshot_seconds,
                    "pipeline/prefetched_rollout_seconds": timing.prefetched_seconds,
                }
            )
        self.state.metrics.update(
            self._metrics.publish(metrics, step=self.state.global_step)
        )
        if publish_before_evaluation:
            self._checkpoint.publish(self)
        if self._periodic_evaluation_due(self.state.global_step):
            await self.evaluate()
            self._checkpoint.publish(self)

    async def _train_prefetched(
        self,
        rows,
        progress,
        limit: int | None,
        *,
        completed_epochs: int | None = None,
    ) -> None:
        """Collect the next batch during updates outside eval and save boundaries."""

        snapshot: _RolloutSnapshot | None = None
        read_cursor = self.state.data_cursor
        read_group = self._next_group

        async def current_snapshot() -> _RolloutSnapshot:
            nonlocal snapshot
            if snapshot is None or snapshot.policy_version != self.state.global_step:
                snapshot = await self._export_rollout_snapshot()
            return snapshot

        async def collect(policy: _RolloutSnapshot) -> _CollectedRollout:
            nonlocal read_cursor, read_group
            batch = await self._collect_prefetched(
                rows,
                policy,
                start_cursor=read_cursor,
                first_group=read_group,
            )
            if completed_epochs is not None and rows.exhausted:
                batch.completed_epochs = completed_epochs
            read_cursor, read_group = batch.end_cursor, batch.next_group
            return batch

        def can_prefetch(batch: _CollectedRollout) -> bool:
            step = self.state.global_step + 1
            return (
                (limit is None or step < limit)
                and not batch.exhausted
                and not self._periodic_evaluation_due(step)
                and not (self.args.save_every and step % self.args.save_every == 0)
                and not (
                    self._checkpoint.loop_owner is None
                    and self._sampler_checkpoint.due(step)
                )
            )

        def validate_batch(batch: _CollectedRollout) -> None:
            policy = batch.snapshot
            if type(policy.policy_version) is not int:
                raise ValueError("Rollout snapshot policy_version must be an integer.")
            age = self.state.global_step - policy.policy_version
            if age not in {0, 1}:
                raise ValueError("Rollout snapshot age must be zero or one update.")
            if batch.start_cursor != self.state.data_cursor:
                raise ValueError("Rollout batch does not start at the committed data cursor.")
            if batch.first_group != self._next_group:
                raise ValueError("Rollout batch does not start at the committed group ID.")
            if batch.end_cursor - batch.start_cursor != batch.next_group - batch.first_group:
                raise ValueError("Rollout row and group ranges are inconsistent.")
            if not batch.trajectories:
                return
            validate_policy_versions(
                batch.trajectories,
                current_version=self.state.global_step,
                max_staleness=self._rollout_schedule[2],
            )
            if any(
                type(item.policy_version) is not int
                or item.policy_version != policy.policy_version
                or item.snapshot_id != policy.snapshot_id
                for item in batch.trajectories
            ):
                raise ValueError(
                    "Rollout trajectories must match their sampling snapshot."
                )
            group_sizes: dict[str, int] = {}
            for item in batch.trajectories:
                group_sizes[item.group_id] = group_sizes.get(item.group_id, 0) + 1
            if any(size != self.args.num_generations for size in group_sizes.values()):
                raise ValueError("Every accepted rollout group must be complete.")
            if len(group_sizes) > self.args.batch_size:
                raise ValueError("Rollout batch contains more groups than batch_size.")
            if not batch.exhausted and len(group_sizes) != self.args.batch_size:
                raise ValueError("A non-final rollout batch must fill batch_size groups.")

        def commit_batch(batch: _CollectedRollout) -> None:
            if batch.start_cursor != self.state.data_cursor:
                raise ValueError("Rollout batch does not start at the committed data cursor.")
            if batch.first_group != self._next_group:
                raise ValueError("Rollout batch does not start at the committed group ID.")
            if batch.end_cursor - batch.start_cursor != batch.next_group - batch.first_group:
                raise ValueError("Rollout row and group ranges are inconsistent.")
            self.state.data_cursor = batch.end_cursor
            self._next_group = batch.next_group
            self._record_sample_usage(batch.usage)

        async def consume(batch: _CollectedRollout) -> tuple[float, float]:
            validate_batch(batch)
            self._rollout_metrics = batch.metrics
            started = time.perf_counter()
            self._checkpoint.defer_publication(True)
            try:
                await self.step(
                    batch.trajectories,
                    max_staleness=self._rollout_schedule[2],
                    _train_data_cursor=batch.end_cursor,
                    _completed_epochs=batch.completed_epochs,
                )
                finished = time.perf_counter()
                commit_batch(batch)
            except BaseException:
                self._async_update_failed = True
                raise
            finally:
                self._rollout_metrics = {}
            self._checkpoint.defer_publication(False)
            return started, finished

        async def finish_step(batch: _CollectedRollout, timing: RolloutTiming) -> None:
            if (
                self._checkpoint.saved_step == self.state.global_step
                and timing.queue_depth != 0
            ):
                raise RuntimeError(
                    "A checkpoint boundary cannot publish with a rollout pending."
                )
            await self._finish_train_step(
                progress,
                usage=batch.usage,
                rollout_time=batch.seconds,
                started=timing.started,
                timing=timing,
                publish_before_evaluation=True,
            )

        self._checkpoint.defer_publication(True)
        try:
            empty = await run_rollout_pipeline(
                has_next_update=lambda: limit is None or self.state.global_step < limit,
                snapshot=current_snapshot,
                collect=collect,
                is_empty=lambda batch: not batch.trajectories,
                is_exhausted=lambda batch: batch.exhausted,
                validate_batch=validate_batch,
                can_prefetch=can_prefetch,
                consume=consume,
                finish_step=finish_step,
            )
            if empty is not None:
                commit_batch(empty)
                if self._checkpoint.saved_step == self.state.global_step:
                    self._checkpoint.defer_publication(False)
                    self._checkpoint.publish(self)
        finally:
            self._checkpoint.defer_publication(False)

    def _validate_train_rollouts(self, stop_after_step: int | None) -> None:
        """Check that ordinary training can consume one-step-old rollouts."""

        self.args.validate_minibatches()
        if self._async_update_failed:
            raise RuntimeError(
                "An asynchronous PPO update failed; create a new trainer from "
                "the last published checkpoint before training again."
            )
        rollout = self.args.rollout
        rollout._validate_async_schedule()
        current_inputs = (
            rollout.async_rollouts,
            rollout.rollout_prefetch_capacity,
            rollout.max_policy_staleness,
            self.args.checkpoint.resume_from,
        )
        if current_inputs != self._rollout_input_snapshot:
            raise ValueError(
                "Rollout scheduling or resume_from changed after trainer construction; "
                "create a new PPOTrainer."
            )
        if self._rollout_schedule[0]:
            self._validate_async_actor(self.args.actor)

    @staticmethod
    def _validate_async_actor(actor, *, option: str = "rollout.async_rollouts") -> None:
        if actor.use_decoupled_loss:
            if actor.rejection_lower is None and actor.rejection_upper is None:
                raise ValueError(
                    f"{option} with use_decoupled_loss requires "
                    "rejection_lower or rejection_upper."
                )
        elif actor.recompute_logprob:
            raise ValueError(
                f"{option} requires recompute_logprob=False "
                "when use_decoupled_loss is disabled."
            )

    async def train(self, *, stop_after_step: int | None = None) -> PPOState:
        """Collect rollout batches until the configured training target."""
        if self.train_dataset is None or not callable(self.reward_fn):
            raise ValueError(
                "train() requires train_dataset and reward_fn; use step() for custom trajectories."
            )
        if hasattr(self.train_dataset, "__len__") and len(self.train_dataset) == 0:
            raise ValueError(
                "No trainable PPO rollout batch can be collected because the training dataset is empty."
            )
        self._validate_train_rollouts(stop_after_step)
        stream_replay = validate_iterable_replay(
            self.train_dataset,
            epochs=self.args.epochs,
            max_steps=self.args.max_steps,
            state=self.state,
            checkpoint_enabled=self._checkpoint.enabled,
            stop_after_step=stop_after_step,
            algorithm="PPO",
        )
        self._checkpoint.bind_loop()
        started = time.perf_counter()
        progress = None
        first_update = None
        try:
            async_rollouts, prefetch_capacity, max_staleness = (
                self._rollout_schedule
            )
            await self._ensure_run_started(
                config_overrides={
                    "rollout": {
                        "async_rollouts": async_rollouts,
                        "rollout_prefetch_capacity": prefetch_capacity,
                        "max_policy_staleness": max_staleness,
                    }
                }
            )
            self._metrics.publish(
                {
                    "rollout/async_rollouts": float(async_rollouts),
                    "rollout/prefetch_capacity": float(prefetch_capacity),
                    "rollout/max_policy_staleness": float(max_staleness),
                },
                step=self.state.global_step,
            )
            self._run_reporter.start(
                state_dir=self._checkpoint.directory if self._checkpoint.enabled else None,
                metrics_path=self._metrics.history_path,
                artifact_paths=self._artifacts.display_paths(include_result=False),
            )
            limit, paused = training_limit(
                self.args, self.state.global_step, stop_after_step
            )
            self._checkpoint.begin()
            self._checkpoint.in_train_loop = True
            if self._checkpoint.loaded is not None:
                saved = self._checkpoint.loaded["state"]
                self._metrics.log_text(
                    key="checkpoint/resume_manifest",
                    data=self.args.checkpoint.resume_from,
                    step=saved["global_step"],
                )
                self._metrics.log_text(
                    key="checkpoint/resume_saved_step",
                    data=saved["global_step"],
                    step=saved["global_step"],
                )
                self._metrics.log_text(
                    key="checkpoint/resume_data_cursor",
                    data=saved["data_cursor"],
                    step=saved["global_step"],
                )
            initial_step = self.state.global_step
            epoch_progress = EpochProgress(
                "PPO",
                initial_step,
                # A resumed suffix alone cannot establish an empty epoch.
                (self.state.data_cursor + len(self.train_dataset) - 1) // len(self.train_dataset)
                if is_sized_random_access(self.train_dataset) and len(self.train_dataset)
                else 0,
            )
            progress = tqdm(
                total=planned_update_total(self.args, self.train_dataset),
                initial=initial_step,
                desc="PPO train",
                unit="step",
                dynamic_ncols=True,
                leave=False,
            )
            if self._checkpoint.evaluation_due(self, self._last_eval_step):
                await self.evaluate()
            planned_total = planned_update_total(self.args, self.train_dataset)
            if (limit is None or initial_step < limit) and (
                planned_total is None or initial_step < planned_total
            ):
                first_update = FirstUpdateStatus(
                    self._run_reporter, lambda: self.state.global_step, initial_step
                )
                first_update.start("Preparing the first rollout and training update")
            if async_rollouts:
                replayable = (
                    hasattr(self.train_dataset, "__len__")
                    and hasattr(self.train_dataset, "__getitem__")
                    and len(self.train_dataset) > 0
                )
                if stream_replay:
                    if self.args.epochs is None:
                        epoch_limit = None
                    else:
                        epoch_limit = self.args.epochs
                    for epoch_index in itertools.count():
                        if epoch_limit is not None and epoch_index >= epoch_limit:
                            break
                        epoch_rows = ReplayableEpochRows(
                            self.train_dataset, epoch_index
                        )
                        before = self.state.global_step
                        await self._train_prefetched(
                            epoch_rows,
                            progress,
                            limit,
                            completed_epochs=epoch_index + 1,
                        )
                        if epoch_rows.exhausted and self.state.global_step == before:
                            raise ValueError(
                                f"PPO training iterable produced no trainable rollout in epoch {epoch_index + 1}."
                            )
                        if limit is not None and self.state.global_step >= limit:
                            break
                else:
                    while (
                        (limit is None or self.state.global_step < limit)
                        and (
                            self.args.epochs is None
                            or self.state.data_cursor
                            < self.args.epochs * len(self.train_dataset)
                        )
                        and (
                            self.args.epochs is not None
                            or self.args.max_steps is not None
                            or not replayable
                            or self.state.data_cursor < len(self.train_dataset)
                        )
                    ):
                        before = self.state.data_cursor
                        if replayable:
                            position = before % len(self.train_dataset)
                            epoch_index = before // len(self.train_dataset)
                            epoch_rows = (
                                self.train_dataset.rows_for_epoch(epoch_index)
                                if callable(getattr(self.train_dataset, "rows_for_epoch", None))
                                else self.train_dataset
                            )
                            rows = (
                                epoch_rows[index]
                                for index in range(position, len(self.train_dataset))
                            )
                        else:
                            rows = self._checkpoint.rows(self, speculative=True)
                        await self._train_prefetched(rows, progress, limit)
                        if not replayable:
                            break
                        epoch_progress.observe(
                            self.state.data_cursor // len(self.train_dataset),
                            self.state.global_step,
                        )
                        if self.state.data_cursor == before:
                            break
            else:
                replayable = (
                    hasattr(self.train_dataset, "__len__")
                    and hasattr(self.train_dataset, "__getitem__")
                    and len(self.train_dataset) > 0
                )
                read_cursor = self.state.data_cursor
                one_pass_rows = (
                    self._checkpoint.rows(self)
                    if not replayable and not stream_replay
                    else None
                )
                consecutive_empty_rollouts = 0
                stream_batches = (
                    iter_replayable_batches(
                        self.train_dataset,
                        self.args.batch_size,
                        epochs=self.args.epochs,
                    )
                    if stream_replay
                    else None
                )
                while (
                    (limit is None or self.state.global_step < limit)
                    and (stream_replay or (
                        not replayable
                        or self.args.epochs is None
                        or read_cursor < self.args.epochs * len(self.train_dataset)
                    ))
                    and (stream_replay or (
                        not replayable
                        or self.args.epochs is not None
                        or self.args.max_steps is not None
                        or read_cursor < len(self.train_dataset)
                    ))
                ):
                    start = time.perf_counter()
                    initial_sample_input = self._sample_input_tokens
                    initial_sample_output = self._sample_output_tokens
                    completed_epochs = None
                    if stream_replay:
                        item = next(stream_batches, None)
                        if item is None:
                            break
                        rows = item.rows
                        row_end_cursor = item.end_cursor
                        completed_epochs = item.completed_epochs
                    elif replayable:
                        position = read_cursor % len(self.train_dataset)
                        epoch_index = read_cursor // len(self.train_dataset)
                        epoch_rows = (
                            self.train_dataset.rows_for_epoch(epoch_index)
                            if callable(getattr(self.train_dataset, "rows_for_epoch", None))
                            else self.train_dataset
                        )
                        rows = (
                            epoch_rows[index]
                            for index in range(position, len(self.train_dataset))
                        )
                    else:
                        rows = one_pass_rows
                    trajectories = await self._collect(iter(rows))
                    rollout_time = time.perf_counter() - start
                    if not trajectories:
                        if (replayable or stream_replay) and self._last_collected_rows:
                            read_cursor = (
                                row_end_cursor
                                if stream_replay
                                else read_cursor + self._last_collected_rows
                            )
                            self.state.data_cursor = read_cursor
                            epoch_progress.observe(
                                completed_epochs if stream_replay else read_cursor // len(self.train_dataset),
                                self.state.global_step,
                            )
                            consecutive_empty_rollouts += 1
                            if consecutive_empty_rollouts >= self.args.max_empty_batches:
                                raise RuntimeError(
                                    "PPO collected too many consecutive rollout batches without a trainable group."
                                )
                            continue
                        break
                    consecutive_empty_rollouts = 0
                    if not stream_replay:
                        row_end_cursor = (
                            read_cursor + self._last_collected_rows
                            if replayable
                            else self.state.data_cursor
                        )
                    previous_cursor = self.state.data_cursor
                    self.state.data_cursor = row_end_cursor
                    try:
                        await self.step(
                            trajectories, _completed_epochs=completed_epochs
                        )
                    except BaseException:
                        self.state.data_cursor = previous_cursor
                        raise
                    read_cursor = row_end_cursor
                    if replayable or stream_replay:
                        epoch_progress.observe(
                            completed_epochs if stream_replay else read_cursor // len(self.train_dataset),
                            self.state.global_step,
                        )
                    await self._finish_train_step(
                        progress,
                        usage=SampleTokens(
                            self._sample_input_tokens - initial_sample_input,
                            self._sample_output_tokens - initial_sample_output,
                        ),
                        rollout_time=rollout_time,
                        started=start,
                    )
            if (
                not paused
                and self.args.epochs is None
                and self.args.max_steps is not None
                and self.state.global_step < self.args.max_steps
                and not (
                    hasattr(self.train_dataset, "__len__")
                    and hasattr(self.train_dataset, "__getitem__")
                )
            ):
                raise ValueError(
                    "PPO reached the end of a non-indexed dataset before max_steps: "
                    f"target {self.args.max_steps}, completed {self.state.global_step}. "
                    "Use a replayable sized dataset to cycle training rows."
                )
            if not self.state.global_step:
                raise ValueError("No trainable rollout batch was collected.")
            if stream_replay and self.args.epochs is not None and self.state.metrics.get("train/epoch", 0) >= self.args.epochs:
                paused = False
            elif not stream_replay and self.args.epochs is not None and self.state.data_cursor >= self.args.epochs * len(self.train_dataset):
                paused = False
            if self._checkpoint.needs_train_save(self.state.global_step):
                await self.save_checkpoint(final=not paused)
            if (
                self.eval_dataset is not None
                and not paused
                and self.args.eval_after_train
                and self._last_eval_step != self.state.global_step
            ):
                await self.evaluate()
            elapsed = time.perf_counter() - started
            summary = {
                "time/train_runtime": elapsed,
                "time/train_steps_per_second": (self.state.global_step - initial_step)
                / elapsed,
                "usage/train_tokens_total": self.state.metrics.get(
                    "usage/train_tokens_total", 0.0
                ),
                "usage/actor_train_tokens_total": self.state.metrics.get(
                    "usage/actor_train_tokens_total", 0.0
                ),
                "usage/critic_train_tokens_total": self.state.metrics.get(
                    "usage/critic_train_tokens_total", 0.0
                ),
                "usage/sample_input_tokens_total": float(self._sample_input_tokens),
                "usage/sample_output_tokens_total": float(self._sample_output_tokens),
            }
            self.state.metrics.update(summary)
            self._metrics.publish(
                summary,
                step=self.state.global_step,
            )
            if not paused and self._checkpoint.needs_final_export(self):
                await self.save_sampler_checkpoint_async(final=True)
            self._checkpoint.publish(self)
            await self.close(flush=not paused, finalize_artifacts=False)
        except BaseException as error:
            if first_update is not None:
                first_update.cancel()
            try:
                await self.close(
                    state="crashed",
                    error=str(error),
                    finalize_artifacts=False,
                )
            except Exception as cleanup_error:
                add_exception_note(
                    error, f"Reporter cleanup also failed: {cleanup_error}"
                )
            if progress is not None:
                progress.close()
            self._artifacts.fail_safely(
                error,
                self.state,
                metrics_path=(
                    self._metrics.history_path if self._metrics is not None else None
                ),
            )
            self._run_reporter.failed(
                error,
                self.state,
                metrics_path=(
                    self._metrics.history_path if self._metrics is not None else None
                ),
                artifact_paths=self._artifacts.display_paths(include_result=True),
            )
            raise
        finally:
            if first_update is not None:
                await first_update.close()
            self._checkpoint.end()
            if progress is not None:
                progress.close()
        self._artifacts.finish(
            self.state,
            status="paused" if paused else "success",
            metrics_path=self._metrics.history_path,
            sampler_step=self._sampler_checkpoint.saved_step,
        )
        self._run_reporter.complete(
            self.state,
            paused=paused,
            metrics_path=self._metrics.history_path,
            artifact_paths=self._artifacts.display_paths(include_result=True),
            sampler_step=self._sampler_checkpoint.saved_step,
        )
        return self.state


# Keep ``triotune.trainer.ppo.trainer`` as an identity-preserving alias
# for integrations that patch or pickle the historical module path.
_ppo_module = __import__(f"{__package__}.ppo", fromlist=["*"])
_ppo_module.PPOTrainer = PPOTrainer

sys.modules[f"{__package__}.ppo.trainer"] = sys.modules[__name__]
del _ppo_module
