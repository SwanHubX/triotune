"""Composable execution plan for one OPD rollout-and-target transaction."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from ...api.loss_api import Objective
from ...api.capabilities import partition_sampling_requests, validate_client_request
from ...api.client_api import sdk_object
from ...utils.asyncio_compat import gather_cancel_on_error
from .contracts import OPDPrompt, OPDRollout, OPDTeacherTarget, OPDTrainingSample, OPSDScoredRollout, OPSDPrompt
from .loss import SampledReverseKLLoss
from .rollout import OPDRolloutPhase
from .targets import OPDTargetBuilder
from .teacher_phase import OPDTeacherPhase, OPSDTeacherPhase
from .datum import build_opsd_datum
from .loss import opsd_advantages
from ...api.loss_api import BuiltinPyTrioObjective, LossSpec
from ...utils.updates import run_update_async

# ---------------------------------------------------------------------------
# Replaceable phase protocols
# ---------------------------------------------------------------------------


class RolloutPhase(Protocol):
    """Extension contract for student rollout generation."""

    async def sample_prompt(
        self,
        *,
        sampler: Any,
        prompt: OPDPrompt,
        prompt_index: int,
        behavior_policy_version: int,
        config: Any,
        seed_offset: int,
        sampling_params_factory: Any = None,
        model_input_factory: Any = None,
    ) -> list[OPDRollout]: ...


class TeacherPhase(Protocol):
    """Extension contract for scoring an already sampled completion."""

    async def score(
        self,
        *,
        teacher_clients: Mapping[str, Any],
        teacher_weights: Mapping[str, float],
        rollout: OPDRollout,
        model_input_factory: Any = None,
    ) -> OPDTeacherTarget: ...


class TargetBuilder(Protocol):
    """Extension contract for teacher-target aggregation and datum creation."""

    def build(self, target: OPDTeacherTarget) -> OPDTrainingSample: ...


# ---------------------------------------------------------------------------
# Immutable phase composition and batch transaction
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class OPDExecutionPlan:
    """Bind OPD phases and loss once before the first remote operation.

    The default plan is pure on-policy distillation:

    ``student rollout -> routed teacher scoring -> reverse-KL target -> IS loss``.

    It intentionally has no reward, critic, GAE, reference-policy, or mixed-RL
    branch.  Researchers can replace a phase or objective by constructing a new
    plan, while ``OPDTrainer`` keeps dataset and optimizer lifecycle unchanged.
    """

    rollout_phase: RolloutPhase
    teacher_phase: TeacherPhase
    target_builder: TargetBuilder
    objective: Objective

    def __post_init__(self) -> None:
        # Protocol annotations aid static typing, while this small runtime check
        # gives configuration-driven experiments an early, actionable failure.
        required = (
            (self.rollout_phase, "sample_prompt"),
            (self.teacher_phase, "score"),
            (self.target_builder, "build"),
            (self.objective, "forward_backward_async"),
        )
        for component, method in required:
            if not callable(getattr(component, method, None)):
                raise TypeError(f"OPD component must implement {method}().")

    @classmethod
    def from_config(cls, config: Any) -> "OPDExecutionPlan":
        """Create the default immutable plan from validated OPD config."""

        # Capture objective-defining values now. Later config mutation may tune
        # scheduling, but it cannot silently change the bound distillation loss.
        loss = SampledReverseKLLoss(
            coefficient=config.kl_coef,
            discount_factor=config.discount_factor,
            importance_ratio_cap=config.importance_ratio_cap,
        )
        return cls(
            rollout_phase=OPDRolloutPhase(),
            teacher_phase=OPDTeacherPhase(),
            target_builder=OPDTargetBuilder(loss),
            objective=loss.objective,
        )

    async def materialize(
        self,
        prompts: Sequence[OPDPrompt],
        *,
        sampler: Any,
        teacher_clients: Mapping[str, Any],
        teacher_groups: Mapping[str, Mapping[str, float]],
        config: Any,
        behavior_policy_version: int,
        seed_offset: int,
        sampling_params_factory: Any = None,
        model_input_factory: Any = None,
    ) -> list[OPDTrainingSample]:
        """Run bounded rollout/scoring and return samples in stable input order.

        Student and teacher calls may overlap across prompts, matching the
        current PyTRIO implementation.  The phase interfaces do not assume that
        overlap, so a future separated inference/training scheduler can invoke
        the same phases serially without changing loss or target code.
        """

        if not prompts:
            raise ValueError("OPD execution requires at least one prompt.")
        prompt_batches = [list(enumerate(prompts))]
        if isinstance(self.rollout_phase, OPDRolloutPhase):
            # Validate the complete student sampling batch before starting any
            # remote work. Per-call checks still run in the adapter, while this
            # aggregate check enforces the request-volume limit for the batch.
            sampling_requests = []
            for prompt_index, prompt in enumerate(prompts):
                max_tokens = config.max_completion_length
                if config.max_length is not None:
                    max_tokens = min(max_tokens, config.max_length - len(prompt.tokens))
                if max_tokens < 1:
                    raise ValueError(
                        f"OPD prompt {prompt_index} leaves no completion tokens "
                        "inside the configured max_length."
                    )
                seed = config.seed
                if seed is not None:
                    seed += seed_offset + prompt_index
                params = sdk_object(
                    "SamplingParams",
                    {
                        "max_tokens": max_tokens,
                        "temperature": 1.0,
                        "top_p": 1.0,
                        "top_k": -1,
                        "seed": seed,
                        "stop": config.stop,
                    },
                    sampling_params_factory,
                )
                prompt_input = (
                    model_input_factory(prompt.tokens)
                    if model_input_factory is not None
                    else prompt.tokens
                )
                request = (prompt_input, params, config.num_generations)
                await validate_client_request(
                    sampler,
                    "sample",
                    (),
                    {
                        "prompt": prompt_input,
                        "num_samples": config.num_generations,
                        "sampling_params": params,
                    },
                )
                sampling_requests.append(request)
            request_batches = partition_sampling_requests(sampling_requests)
            prompt_batches = []
            offset = 0
            for batch in request_batches:
                prompt_batches.append(
                    list(enumerate(prompts[offset : offset + len(batch)], start=offset))
                )
                offset += len(batch)
        # Sampling and scoring have independent service limits. Separate
        # semaphores allow one prompt's teacher scoring to overlap another
        # prompt's rollout without exceeding either remote concurrency budget.
        sampling_slots = asyncio.Semaphore(config.max_concurrent_sampling)
        scoring_slots = asyncio.Semaphore(config.max_concurrent_scoring)
        results: list[list[OPDTrainingSample] | None] = [None] * len(prompts)

        async def process_prompt(
            prompt_index: int, prompt: OPDPrompt
        ) -> list[OPDTrainingSample]:
            async with sampling_slots:
                rollouts = await self.rollout_phase.sample_prompt(
                    sampler=sampler,
                    prompt=prompt,
                    prompt_index=prompt_index,
                    behavior_policy_version=behavior_policy_version,
                    config=config,
                    seed_offset=seed_offset,
                    sampling_params_factory=sampling_params_factory,
                    model_input_factory=model_input_factory,
                )

            async def score(rollout: OPDRollout) -> OPDTrainingSample:
                # Only the remote teacher call occupies a scoring slot. Target
                # construction is local and should not reduce scoring capacity.
                teacher_weights = teacher_groups.get(rollout.teacher_group)
                if teacher_weights is None:
                    raise ValueError(
                        f"Unknown teacher group {rollout.teacher_group!r}."
                    )
                async with scoring_slots:
                    target = await self.teacher_phase.score(
                        teacher_clients=teacher_clients,
                        teacher_weights=teacher_weights,
                        rollout=rollout,
                        model_input_factory=model_input_factory,
                    )
                return self.target_builder.build(target)

            # A TaskGroup drains or cancels sibling teacher requests if any one
            # completion fails, so no partial prompt group reaches the update.
            return await gather_cancel_on_error(
                *(score(rollout) for rollout in rollouts)
            )

        async def worker(pending) -> None:
            # ``next`` contains no await, so cooperative workers cannot consume
            # the same prompt.  Each result is written to its original index.
            for prompt_index, prompt in pending:
                results[prompt_index] = await process_prompt(prompt_index, prompt)

        for prompt_batch in prompt_batches:
            workers = min(
                len(prompt_batch),
                config.max_concurrent_sampling + config.max_concurrent_scoring,
            )
            pending = iter(prompt_batch)
            # Bound local task creation as well as remote operations. This matters
            # when a caller provides a batch much larger than both concurrency caps.
            await gather_cancel_on_error(
                *(worker(pending) for _ in range(workers))
            )
        if any(result is None for result in results):
            raise RuntimeError("OPD execution did not finish every prompt.")
        # Flatten only after every worker finishes; indexing above preserves
        # prompt order even when remote requests complete out of order.
        return [
            sample
            for prompt_samples in results
            if prompt_samples is not None
            for sample in prompt_samples
        ]

    async def materialize_rollouts(
        self,
        rollouts: Sequence[OPDRollout],
        *,
        teacher_clients: Mapping[str, Any],
        teacher_groups: Mapping[str, Mapping[str, float]],
        config: Any,
        model_input_factory: Any = None,
    ) -> list[OPDTrainingSample]:
        """Score existing on-policy rollouts without generating replacements.

        Agent environments already own student generation because every turn
        depends on an external observation.  Re-sampling inside the ordinary
        prompt rollout phase would lose that observation and would attach the
        behavior probability to a different action.  This entry point accepts
        the original token IDs and behavior log-probabilities captured by the
        agent runner, asks the fixed teacher to score those exact actions, and
        returns training samples in input order.

        A failure cancels sibling requests before any optimizer call.  The
        method intentionally performs no policy update; ``OPDTrainer`` remains
        the sole owner of optimizer state and failure recovery.
        """

        if not rollouts:
            raise ValueError("Agent OPD execution requires at least one rollout.")
        for rollout in rollouts:
            if not isinstance(rollout, OPDRollout):
                raise TypeError("Agent OPD rollouts must be OPDRollout records.")

        scoring_slots = asyncio.Semaphore(config.max_concurrent_scoring)
        pending = iter(enumerate(rollouts))
        results: list[OPDTrainingSample | None] = [None] * len(rollouts)

        async def score(index: int, rollout: OPDRollout) -> None:
            teacher_weights = teacher_groups.get(rollout.teacher_group)
            if teacher_weights is None:
                raise ValueError(f"Unknown teacher group {rollout.teacher_group!r}.")
            async with scoring_slots:
                target = await self.teacher_phase.score(
                    teacher_clients=teacher_clients,
                    teacher_weights=teacher_weights,
                    rollout=rollout,
                    model_input_factory=model_input_factory,
                )
            results[index] = self.target_builder.build(target)

        async def worker() -> None:
            # ``next`` executes without an await, so cooperative workers cannot
            # claim the same item even when scoring completion order differs.
            for index, rollout in pending:
                await score(index, rollout)

        await gather_cancel_on_error(
            *(
                worker()
                for _ in range(min(len(rollouts), config.max_concurrent_scoring))
            )
        )
        if any(result is None for result in results):
            raise RuntimeError("Agent OPD scoring did not finish every rollout.")
        return [result for result in results if result is not None]


__all__ = [
    "OPDExecutionPlan",
    "RolloutPhase",
    "TargetBuilder",
    "TeacherPhase",
]


# ---------------------------------------------------------------------------
# OPSD rollout -> teacher score -> advantage -> Datum transaction
# ---------------------------------------------------------------------------


class OPSDExecutionPlan:
    """Compose OPSD rollout, fixed-teacher scoring, and policy update phases."""

    def __init__(self, *, rollout_phase=None, teacher_phase=None):
        from .rollout import OPSDRolloutPhase

        self.rollout_phase = rollout_phase or OPSDRolloutPhase()
        self.teacher_phase = teacher_phase or OPSDTeacherPhase()

    async def materialize(self, prompts: Sequence[OPSDPrompt], *, sampler: Any,
                          teacher_client: Any, config: Any,
                          behavior_policy_version: int = 0, seed_offset: int = 0,
                          sampling_params_factory: Any = None,
                          model_input_factory: Any = None,
                          datum_factory: Any = None) -> list[OPSDScoredRollout]:
        """Run bounded rollout and teacher scoring while preserving row order."""
        if not prompts:
            raise ValueError("OPSD execution requires at least one prompt.")
        sampling_slots = asyncio.Semaphore(config.execution.max_concurrent_sampling)
        scoring_slots = asyncio.Semaphore(config.execution.max_concurrent_scoring)
        results: list[list[OPSDScoredRollout] | None] = [None] * len(prompts)

        async def process(index, prompt):
            async with sampling_slots:
                rollouts = await self.rollout_phase.sample_prompt(
                    sampler=sampler, prompt=prompt, prompt_index=index,
                    behavior_policy_version=behavior_policy_version, config=config,
                    seed_offset=seed_offset,
                    sampling_params_factory=sampling_params_factory,
                    model_input_factory=model_input_factory,
                )
            async def score(rollout):
                async with scoring_slots:
                    teacher_scores = await self.teacher_phase.score(
                        teacher_client=teacher_client, rollout=rollout,
                        model_input_factory=model_input_factory,
                    )
                advantages = opsd_advantages(
                    rollout.behavior_logprobs, teacher_scores,
                    kl_coef=config.objective.kl_coef,
                )
                datum = build_opsd_datum(
                    rollout.prompt.student_tokens, rollout.completion_tokens,
                    rollout.behavior_logprobs, advantages,
                    model_input_factory=model_input_factory, datum_factory=datum_factory,
                )
                return OPSDScoredRollout(rollout, teacher_scores, advantages, datum)
            return await gather_cancel_on_error(*(score(item) for item in rollouts))

        async def worker(indices):
            for index in indices:
                results[index] = await process(index, prompts[index])
        workers = min(len(prompts), config.execution.max_concurrent_sampling + config.execution.max_concurrent_scoring)
        await gather_cancel_on_error(*(worker(range(index, len(prompts), workers)) for index in range(workers)))
        if any(result is None for result in results):
            raise RuntimeError("OPSD execution did not finish every prompt.")
        return [sample for group in results if group is not None for sample in group]

    # -----------------------------------------------------------------------
    # OPSD PyTRIO policy objective and optimizer update
    # -----------------------------------------------------------------------

    async def update(self, training_client: Any, samples: list[OPSDScoredRollout], *,
                     config: Any, optimizer_params: Any) -> Any:
        """Submit importance sampling or optional CISPO and then optim_step."""
        if not samples:
            raise ValueError("OPSD update requires at least one scored rollout.")
        if config.objective.loss_type == "cispo":
            cap = config.objective.importance_ratio_cap or 4.0
            spec = LossSpec("cispo", {"clip_low_threshold": 0.0,
                                      "clip_high_threshold": float(cap)})
        else:
            spec = LossSpec("importance_sampling")
        return await run_update_async(
            training_client, BuiltinPyTrioObjective(spec),
            [sample.datum for sample in samples], optimizer_params,
        )


__all__.append("OPSDExecutionPlan")
