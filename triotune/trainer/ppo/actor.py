"""PPO actor optimization and PyTRIO updates.

Advantage preparation lives in :mod:`trainer.ppo.advantages`; this module
keeps prompt-group minibatching and remote actor updates.
"""

import math
from collections.abc import Mapping
from dataclasses import replace

import numpy as np

from ...api.cli_args import PPOConfig
from ...api.client_api import call_async, optimizer_params
from ...utils.scheduler import optimizer_horizons
from ...utils.token_usage import compute_train_tokens
from ...utils.training_scores import training_logprobs
from .advantages import PPOAlgorithmPlan, prepare_advantages
from .datum import batch_datums, build_datum, completion_logprobs
from .loss import make_loss_fn
from .minibatch import MinibatchPlan, partition_batches, plan_minibatches
from .trajectory import PreparedBatch, Trajectory, validate_policy_versions


def _native_policy_metrics(result, batch: PreparedBatch, config: PPOConfig):
    """Recover policy-drift diagnostics from a built-in PPO response."""

    outputs = getattr(result, "loss_fn_outputs", None)
    if outputs is None or outputs == []:
        return {}
    if not isinstance(outputs, list) or len(outputs) != len(batch.trajectories):
        raise ValueError("PPO native forward output count must match trajectories.")
    deltas = []
    for output, trajectory, proximal, mask in zip(
        outputs,
        batch.trajectories,
        batch.proximal_logprobs,
        batch.masks,
        strict=True,
    ):
        if not isinstance(output, Mapping):
            raise ValueError("PPO native forward output requires training logprobs.")
        if "logprobs" not in output:
            raise ValueError("PPO native forward output requires training logprobs.")
        start = len(trajectory.prompt_tokens) - 1
        targets = [-100] * start + [
            token if active else -100
            for token, active in zip(trajectory.completion_tokens, mask, strict=True)
        ]
        values = training_logprobs(output["logprobs"], targets, source="PPO native forward")
        current = values[start:]
        if len(current) != len(mask):
            return {}
        deltas.extend(
            float(now) - float(old)
            for now, old, active in zip(current, proximal, mask, strict=True)
            if active
        )
    if not deltas:
        return {}
    delta = np.asarray(deltas, dtype=np.float64)
    ratio = np.exp(np.clip(delta, -700, 700))
    low = 1 - config.eps_clip
    high = 1 + (
        config.eps_clip if config.eps_clip_higher is None else config.eps_clip_higher
    )
    return {
        "policy/ratio": float(np.mean(ratio)),
        "policy/ratio_std": float(np.std(ratio)),
        "policy/ratio_p95": float(np.quantile(ratio, 0.95)),
        "policy/ratio_max": float(np.max(ratio)),
        "policy/update_approx_kl": float(np.mean(ratio - 1 - delta)),
        "policy/clip_fraction": float(np.mean((ratio < low) | (ratio > high))),
        "policy/clip_fraction_low": float(np.mean(ratio < low)),
        "policy/clip_fraction_high": float(np.mean(ratio > high)),
        "_delta": delta.tolist(),
        "_ratio": ratio.tolist(),
        "_clipped": ((ratio < low) | (ratio > high)).astype(float).tolist(),
        "_rejected": np.zeros_like(ratio).tolist(),
    }


# ---------------------------------------------------------------------------
# Prompt-group batching and remote actor optimization
# ---------------------------------------------------------------------------


def minibatches(batch: PreparedBatch, count: int):
    """Keep prompt groups intact, including variable response counts.

    A minibatch is an optimizer update; advantages/proximal policy stay frozen
    across every minibatch and update epoch of the collected rollout batch.
    """
    plan = plan_minibatches(batch.trajectories, batch.masks, count)
    yield from partition_batches(batch, plan)


class PPOActor:
    """Prepare frozen policy targets and execute actor updates through PyTRIO."""

    def __init__(self, client, config: PPOConfig, plan: PPOAlgorithmPlan | None = None, *, total_steps: int | None = None):
        """Bind one remote training client and its immutable PPO configuration."""

        self.client, self.config = client, config
        self.plan = plan or getattr(config, "algorithm_plan", None)
        self.optimizer_steps = 0
        self._lr_total_steps = total_steps
        # A constant schedule needs no horizon. Do not resolve its peer's decay
        # schedule here: only the trainer has the dataset needed to infer it.
        if total_steps is None and config.optimizer.scheduler.type != "constant":
            self._lr_total_steps = optimizer_horizons(config)["actor"]
        self.train_tokens = 0
        self.datum_provenance: tuple[dict, ...] = ()
        self.datum_prefix_groups: tuple[dict, ...] = ()

    async def prepare(self, trajectories: list[Trajectory]) -> PreparedBatch:
        """Recompute optional proximal scores and freeze one actor update batch."""

        if not trajectories:
            raise ValueError("An update requires nonempty trajectories.")
        config = self.config
        # Revalidate caller-owned arrays and prevent accidental cross-prompt
        # grouping before making any remote gradient/optimizer request.
        prompts = {}
        for t in trajectories:
            t.__post_init__()
            # group_id is the physical tokenized-prompt identity. Reward groups
            # may intentionally span compacted causal segments with different
            # prompts, but those rows remain separate PyTRIO datums.
            previous = prompts.setdefault(t.group_id, t.prompt_tokens)
            if previous != t.prompt_tokens:
                raise ValueError(
                    "One PPO group must identify one identical tokenized prompt."
                )
        validate_policy_versions(trajectories)
        proximal = None
        if config.recompute_logprob or config.use_decoupled_loss:
            datums = [build_datum(t) for t in trajectories]
            result = await call_async(
                self.client,
                "forward",
                datums,
                loss_fn="cross_entropy",
                auto_shift=False,
            )
            self.train_tokens += compute_train_tokens(datums)
            proximal = completion_logprobs(result, trajectories)
        if proximal is not None and not config.use_decoupled_loss:
            # Match AReaL: ordinary recomputation replaces old logprobs for
            # both KL rewards and the frozen PPO ratio denominator.
            trajectories = [
                replace(t, logprobs=lp)
                for t, lp in zip(trajectories, proximal, strict=True)
            ]
        batch = prepare_advantages(trajectories, config, self.plan)
        if proximal is not None:
            batch.proximal_logprobs = proximal
        return batch

    def validate_update(
        self,
        batch: PreparedBatch,
        *,
        partitions: MinibatchPlan | None = None,
    ) -> list[PreparedBatch]:
        """Preflight frozen targets and materialize the shared partition views.

        The trainer calls this before starting either optimizer. Direct actor
        updates repeat the same checks so they cannot bypass input validation.
        """

        self.config.validate_minibatches()
        size = len(batch.trajectories)
        if any(
            len(rows) != size
            for rows in (
                batch.advantages,
                batch.returns,
                batch.masks,
                batch.proximal_logprobs,
            )
        ) or (batch.loss_weights and len(batch.loss_weights) != size):
            raise ValueError("Actor update inputs must align with trajectories.")
        for i, trajectory in enumerate(batch.trajectories):
            trajectory.__post_init__()
            n = len(trajectory.completion_tokens)
            for rows in (batch.advantages, batch.returns, batch.proximal_logprobs):
                if len(rows[i]) != n or any(not math.isfinite(x) for x in rows[i]):
                    raise ValueError(
                        "Actor frozen targets must be finite and token aligned."
                    )
            if self.config.reference_kl_coef and trajectory.reference_logprobs is None:
                raise ValueError(
                    "Independent reference KL requires fixed reference logprobs."
                )
        if any(not math.isfinite(x) or x < 0 for x in batch.loss_weights):
            raise ValueError("Actor loss_weights must be finite and nonnegative.")
        # The shared planner validates masks and membership for both components.
        partitions = plan_minibatches(
            batch.trajectories,
            batch.masks,
            self.config.ppo_n_minibatches,
            plan=partitions,
        )
        return list(partition_batches(batch, partitions))

    async def update(
        self,
        batch: PreparedBatch,
        *,
        partitions: MinibatchPlan | None = None,
    ) -> dict[str, float]:
        """Run configured minibatches and epochs using PyTRIO loss callbacks."""

        config = self.config
        chunks = self.validate_update(batch, partitions=partitions)
        # Derive batch metrics from acknowledged optimizer calls. The planned
        # partition count must never advance the durable scheduler cursor.
        initial_optimizer_steps = self.optimizer_steps
        metrics = []
        diagnostics = []
        native_backend = (
            config.loss_backend == "native"
            and not (
                self.plan
                and (
                    self.plan.loss_weight_policy is not None
                    or self.plan.objective is not None
                )
            )
            and all(
                all(
                    weight == 1.0
                    for weight, active in zip(
                        trajectory.effective_action_weights,
                        mask,
                        strict=True,
                    )
                    if active
                )
                for trajectory, mask in zip(
                    batch.trajectories, batch.masks, strict=True
                )
            )
        )
        for _ in range(config.update_epochs):
            for chunk in chunks:
                data = batch_datums(chunk, native=native_backend)
                self.datum_provenance = data.provenance
                self.datum_prefix_groups = data.prefix_groups
                if native_backend:
                    result = await call_async(
                        self.client,
                        "forward_backward",
                        data,
                        loss_fn="ppo",
                        loss_fn_config={
                            "clip_low_threshold": 1 - config.eps_clip,
                            "clip_high_threshold": 1
                            + (
                                config.eps_clip
                                if config.eps_clip_higher is None
                                else config.eps_clip_higher
                            ),
                        },
                        auto_shift=False,
                    )
                else:
                    objective = self.plan.objective if self.plan else None
                    factory = (
                        getattr(objective, "make_loss", objective)
                        if objective is not None
                        else make_loss_fn
                    )
                    if not callable(factory):
                        factory = make_loss_fn
                    result = await call_async(
                        self.client,
                        "forward_backward_custom",
                        data,
                        loss_fn=factory(chunk, config, diagnostics),
                    )
                # PyTRIO custom loss submits a forward, then a forward_backward.
                passes = 1 if native_backend else 2
                self.train_tokens += passes * compute_train_tokens(data)
                # The custom SDK path needs its current forward result to build
                # backward weights. Do not mutate policy weights between them.
                adam = optimizer_params(config, step=self.optimizer_steps + 1, total_steps=self._lr_total_steps)
                optimizer = await call_async(self.client, "optim_step", adam)
                self.optimizer_steps += 1
                row = dict(result.metrics)
                row["optim/lr"] = adam.learning_rate
                if native_backend:
                    native = _native_policy_metrics(result, chunk, config)
                    diagnostics.append(
                        {
                            "delta": native.pop("_delta", []),
                            "ratio": native.pop("_ratio", []),
                            "clipped": native.pop("_clipped", []),
                            "rejected": native.pop("_rejected", []),
                        }
                    )
                    row.update(native)
                for name in ("grad_norm", "gradient_norm", "optim/grad_norm"):
                    value = getattr(optimizer, "metrics", {}).get(name)
                    if isinstance(value, (int, float)) and np.isfinite(value):
                        row["optim/grad_norm"] = float(value)
                        break
                if "train/loss" in row:
                    # The SDK may also return the CE surrogate's raw `loss`.
                    # MetricsAPI maps that name to train/loss, so exclude it
                    # rather than overwrite the actual nonlinear objective.
                    row.pop("loss", None)
                    row.pop("scalar/loss", None)
                    row.pop("trainer/loss", None)
                row.setdefault(
                    "train/action_tokens",
                    float(sum(sum(mask) for mask in chunk.masks)),
                )
                row.setdefault(
                    "train/max_shared_prefix_tokens",
                    float(
                        max(
                            (group["prefix_length"] for group in data.prefix_groups),
                            default=0,
                        )
                    ),
                )
                row["_loss_weight"] = float(
                    (
                        sum(
                            weight * sum(trajectory.effective_action_weights)
                            for trajectory, weight, mask in zip(
                                chunk.trajectories,
                                chunk.loss_weights or [1.0] * len(chunk.masks),
                                chunk.masks,
                                strict=True,
                            )
                        )
                        if config.loss_aggregation == "token_mean"
                        else sum(
                            weight
                            for weight, mask in zip(
                                chunk.loss_weights or [1.0] * len(chunk.masks),
                                chunk.masks,
                                strict=True,
                            )
                            if any(mask)
                        )
                    )
                    if self.plan and self.plan.loss_weight_policy is not None
                    else sum(
                        sum(trajectory.effective_action_weights)
                        for trajectory in chunk.trajectories
                    )
                    if config.loss_aggregation == "token_mean"
                    else len(
                        {
                            t.logical_sequence_id if t.rollout_id else ("row", i)
                            for i, (t, mask) in enumerate(
                                zip(chunk.trajectories, chunk.masks, strict=True)
                            )
                            if any(mask)
                        }
                    )
                    if config.loss_aggregation in {"seq_mean", "constant"}
                    else 1.0
                )
                metrics.append(row)
        keys = {
            key
            for row in metrics
            for key, value in row.items()
            if not key.startswith("_")
            and isinstance(value, (int, float))
            and np.isfinite(value)
        }
        aggregated = {}
        for key in keys:
            rows = [row for row in metrics if key in row]
            if key == "train/loss":
                weights = np.asarray(
                    [row["_loss_weight"] for row in rows], dtype=np.float64
                )
                aggregated[key] = float(
                    np.average([row[key] for row in rows], weights=weights)
                )
            elif key.startswith("policy/"):
                weights = np.asarray(
                    [row["train/action_tokens"] for row in rows], dtype=np.float64
                )
                aggregated[key] = float(
                    np.average([row[key] for row in rows], weights=weights)
                )
            else:
                aggregated[key] = float(np.mean([row[key] for row in rows]))
        ratios = np.asarray(
            [value for item in diagnostics for value in item["ratio"]],
            dtype=np.float64,
        )
        deltas = np.asarray(
            [value for item in diagnostics for value in item["delta"]],
            dtype=np.float64,
        )
        if ratios.size:
            clipped = [value for item in diagnostics for value in item["clipped"]]
            rejected = [value for item in diagnostics for value in item["rejected"]]
            low = 1 - config.eps_clip
            high = 1 + (
                config.eps_clip
                if config.eps_clip_higher is None
                else config.eps_clip_higher
            )
            aggregated.update(
                {
                    "policy/ratio": float(np.mean(ratios)),
                    "policy/ratio_std": float(np.std(ratios)),
                    "policy/ratio_p95": float(np.quantile(ratios, 0.95)),
                    "policy/ratio_max": float(np.max(ratios)),
                    "policy/update_approx_kl": float(np.mean(ratios - 1 - deltas)),
                    "policy/clip_fraction": float(np.mean(clipped)),
                    "policy/clip_fraction_low": float(np.mean(ratios < low)),
                    "policy/clip_fraction_high": float(np.mean(ratios > high)),
                    "policy/rejected_fraction": float(np.mean(rejected)),
                }
            )
        # One rollout can contain several scheduled updates. Publish the last
        # applied LR rather than averaging distinct optimizer requests.
        aggregated["optim/lr"] = metrics[-1]["optim/lr"]
        aggregated.update(
            {
                "actor/minibatches_configured": float(config.ppo_n_minibatches),
                "actor/active_prompt_groups": float(len({
                    t.comparison_group_id
                    for chunk in chunks for t in chunk.trajectories
                })),
                "actor/minibatches": float(len(chunks)),
                "actor/active_trajectories": float(
                    sum(len(chunk.trajectories) for chunk in chunks)
                ),
                "actor/optimizer_steps_this_batch": float(
                    self.optimizer_steps - initial_optimizer_steps
                ),
            }
        )
        return aggregated
