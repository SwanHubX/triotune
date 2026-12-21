"""PPO critic algorithm and its PyTRIO logprob-based value implementation.

The critic reuses two existing vocabulary markers instead of requiring a new
value head.  It builds causal marker targets, reads an unbounded scalar value
from their logprob difference, and sends clipped value-loss gradients through
PyTRIO's custom loss bridge.  The actor and critic remain independent remote
training clients, while both consume the same frozen rollout targets.
"""

import math
import time
from typing import Protocol

import numpy as np

from ...api.client_api import call_async, optimizer_params
from ...utils.checkpoint import save_checkpoint_async
from ...utils.datums import materialize_datum
from ...utils.scheduler import optimizer_horizons
from ...utils.token_usage import compute_train_tokens
from ...utils.training_scores import masked_training_logprobs, training_logprobs
from .datum import IGNORE_INDEX, TrainingDatums
from .minibatch import MinibatchPlan, plan_minibatches
from .trajectory import Trajectory

# ---------------------------------------------------------------------------
# Marker-based value readout and clipped value objective
# ---------------------------------------------------------------------------


def critic_datums(trajectories, token_ids):
    """Build positive/negative marker targets on the real causal contexts.

    Marker labels start at the final prompt position and continue through the
    completion plus one bootstrap position.  The marker is never inserted into
    the model input, so each predicted value sees only its preceding context.
    """

    rows = []
    for trajectory in trajectories:
        tokens = trajectory.prompt_tokens + trajectory.completion_tokens
        for marker in token_ids:
            labels = [IGNORE_INDEX] * (len(trajectory.prompt_tokens) - 1) + [marker] * (
                len(trajectory.completion_tokens) + 1
            )
            rows.append(
                materialize_datum(
                    tokens, {"target_tokens": np.asarray(labels, dtype=np.int32)}
                )
            )
    return TrainingDatums(rows, [t for t in trajectories for _ in token_ids])


def values_from_logprobs(logprobs, trajectories, config):
    """Convert marker logprob pairs into one value row per trajectory."""

    if len(logprobs) != 2 * len(trajectories):
        raise ValueError(
            "Critic needs positive and negative logprobs for every trajectory."
        )
    values = []
    for index, trajectory in enumerate(trajectories):
        positive, negative = [
            row.reshape(-1) for row in logprobs[2 * index : 2 * index + 2]
        ]
        expected = len(trajectory.prompt_tokens) + len(trajectory.completion_tokens)
        if len(positive) != expected or len(negative) != expected:
            raise ValueError(
                "Critic logprobs must align with full prompt+completion inputs."
            )
        start = len(trajectory.prompt_tokens) - 1
        targets = [-100] * start + [0] * (expected - start)

        def validated(row):
            if hasattr(row, "detach"):
                return masked_training_logprobs(row, targets, source="Critic marker")[start:]
            return np.asarray(training_logprobs(row, targets, source="Critic marker"))[start:]

        positive, negative = validated(positive), validated(negative)
        values.append(
            config.critic_value_scale * (positive - negative)
            + config.critic_value_bias
        )
    return values


def value_loss(values, old_values, returns, mask, *, clip: float = 0.2, weights=None):
    """Compute clipped value regression over weighted active action states.

    Counterfactual branches can repeat an identical sampled prefix with
    normalized action weights. Applying the same weights to critic regression
    prevents that shared state from receiving one full value update per branch.
    Linear rollouts omit ``weights`` and retain the original arithmetic mean.
    """

    import torch

    if not math.isfinite(clip) or clip < 0:
        raise ValueError("Value clip must be finite and nonnegative.")
    if not (values.shape == old_values.shape == returns.shape == mask.shape):
        raise ValueError("Value predictions, targets and masks must align.")
    valid = mask.bool()
    if not valid.any():
        raise ValueError("Value loss requires active tokens.")
    values, old_values, returns = values[valid], old_values[valid], returns[valid]
    if not all(torch.isfinite(row).all() for row in (values, old_values, returns)):
        raise ValueError("Active value predictions and targets must be finite.")
    bounded = old_values.detach() + (values - old_values.detach()).clamp(-clip, clip)
    losses = (
        0.5
        * torch.maximum(
            (values - returns.detach()).square(),
            (bounded - returns.detach()).square(),
        )
    )
    if weights is None:
        return losses.mean()
    if weights.shape != mask.shape or not torch.isfinite(weights).all():
        raise ValueError("Value-loss weights must be finite and mask aligned.")
    active_weights = weights[valid]
    if (active_weights <= 0).any():
        raise ValueError("Active value-loss weights must be positive.")
    return (losses * active_weights).sum() / active_weights.sum()


def validate_critic_inputs(trajectories, returns, masks):
    """Validate every frozen row before either optimizer can start."""
    if (
        len(trajectories) != len(returns)
        or len(returns) != len(masks)
        or not trajectories
    ):
        raise ValueError("Critic trajectories, returns and masks must align.")
    for trajectory, ret, mask in zip(trajectories, returns, masks, strict=True):
        trajectory.__post_init__()
        if (
            trajectory.values is None
            or len(ret) != len(trajectory.completion_tokens)
            or len(mask) != len(ret)
        ):
            raise ValueError("Critic needs frozen T+1 values, T returns and T masks.")
        if any(not math.isfinite(x) for x in ret) or any(
            not isinstance(x, bool) for x in mask
        ):
            raise ValueError("Critic returns must be finite and masks boolean.")
    active = [i for i, mask in enumerate(masks) if any(mask)]
    if not active:
        raise ValueError("Critic update has no active trajectories: all masks are zero.")
    return active


def make_value_loss_fn(trajectories, returns, masks, config, token_ids):
    """Bind frozen returns and old values for every critic update epoch."""

    validate_critic_inputs(trajectories, returns, masks)
    old = [v for t in trajectories for v in t.values[:-1]]
    targets = [v for row in returns for v in row]
    valid = [v for row in masks for v in row]
    action_weights = [v for t in trajectories for v in t.effective_action_weights]
    expected_targets = [
        datum.loss_fn_inputs["target_tokens"].data
        for datum in critic_datums(trajectories, token_ids)
    ]

    def loss(datums, logprobs):
        import torch

        if len(datums) != len(expected_targets) or any(
            list(datum.loss_fn_inputs["target_tokens"].data) != labels
            for datum, labels in zip(datums, expected_targets, strict=True)
        ):
            raise ValueError("Critic datum ordering or marker targets changed.")
        rows = values_from_logprobs(logprobs, trajectories, config)
        prediction = torch.cat([row[:-1] for row in rows])
        mask = torch.tensor(valid, device=prediction.device, dtype=torch.bool)
        weights = prediction.new_tensor(action_weights)
        previous, target = prediction.new_tensor(old), prediction.new_tensor(targets)
        if not torch.isfinite(prediction).all():
            raise FloatingPointError("Critic values are nonfinite.")
        objective = value_loss(
            prediction,
            previous,
            target,
            mask,
            clip=config.critic_eps_clip,
            weights=weights,
        )
        # Keep a differentiable dependency for every marker datum, including
        # rows whose action positions are fully masked by the rollout.
        objective = objective + sum(lp.reshape(-1)[:0].sum() for lp in logprobs)
        if not torch.isfinite(objective):
            raise FloatingPointError("Critic loss is nonfinite.")
        with torch.no_grad():
            bounded = previous + (prediction - previous).clamp(
                -config.critic_eps_clip, config.critic_eps_clip
            )
            clip_mask = (bounded - target).square() > (prediction - target).square()
            target_values = target[mask]
            prediction_values = prediction.detach()[mask]
            target_variance = target_values.var(unbiased=False)
            explained_variance = (
                1
                - (target_values - prediction_values).var(unbiased=False)
                / target_variance
                if target_variance > 0
                else target_variance.new_tensor(0.0)
            )
        return objective, {
            "critic/loss": objective.detach().item(),
            "critic/value_mean": prediction_values.mean().item(),
            "critic/value_std": prediction_values.std(unbiased=False).item(),
            "critic/return_mean": target_values.mean().item(),
            "critic/return_std": target_values.std(unbiased=False).item(),
            "critic/explained_variance": explained_variance.item(),
            "critic/clip_fraction": clip_mask[mask].float().mean().item(),
            "critic/action_tokens": float(mask.sum().item()),
        }

    return loss


class Critic(Protocol):
    """Value provider consuming trainer-owned partitions without splitting rows."""

    async def compute_values(self, trajectories: list[Trajectory]) -> list[list[float]]:
        """Return T+1 values per completion, including bootstrap."""
        ...

    async def update(
        self,
        trajectories: list[Trajectory],
        returns: list[list[float]],
        masks: list[list[bool]],
        *,
        partitions: MinibatchPlan,
    ) -> dict[str, float]:
        """Fit frozen returns; an injected implementation owns its lifecycle."""
        ...


class PyTRIOCritic:
    """Separate LM/LoRA/Adam run, sharing the actor's base model/tokenizer.

    The two marker scores are computed on actual causal trajectory contexts,
    not sampled numerical answers. Their difference is an unbounded value.
    """

    def __init__(self, client, config, token_ids, *, metrics=None, total_steps=None):
        """Bind an independent PyTRIO client and two value marker token IDs."""

        self.client, self.config, self.token_ids = client, config, tuple(token_ids)
        if (
            len(self.token_ids) != 2
            or self.token_ids[0] == self.token_ids[1]
            or any(
                isinstance(t, bool) or not isinstance(t, int) or t < 0
                for t in self.token_ids
            )
        ):
            raise ValueError("Critic needs two distinct positive/negative marker IDs.")
        # The critic owns a complete optimizer module instead of inheriting all
        # actor Adam settings except for a legacy learning-rate override.
        self._optimizer_config = config.critic.optimizer
        self.metrics = metrics
        self.global_step = 0
        self.optimizer_steps = 0
        self._lr_total_steps = total_steps
        # None is a valid horizon for a constant schedule, including when the
        # actor independently uses dataset-dependent decay.
        if total_steps is None and self._optimizer_config.scheduler.type != "constant":
            self._lr_total_steps = optimizer_horizons(config).get("critic")
        self.train_tokens = 0
        self.checkpoint_path = None
        self.datum_provenance: tuple[dict, ...] = ()

    async def compute_values(self, trajectories):
        """Read one causal T+1 value row per trajectory from remote logprobs."""

        if not trajectories:
            raise ValueError("Critic scoring requires trajectories.")
        for t in trajectories:
            t.__post_init__()
        data = critic_datums(trajectories, self.token_ids)
        self.datum_provenance = data.provenance
        result = await call_async(
            self.client,
            "forward",
            data,
            loss_fn="cross_entropy",
            auto_shift=False,
        )
        self.train_tokens += compute_train_tokens(data)
        logprobs = [
            np.asarray(training_logprobs(
                output.get("logprobs"), datum.loss_fn_inputs["target_tokens"].data,
                source="Critic forward",
            ), dtype=np.float64)
            for output, datum in zip(result.loss_fn_outputs, data, strict=True)
        ]
        return [
            row.tolist()
            for row in values_from_logprobs(logprobs, trajectories, self.config)
        ]

    def validate_update(
        self,
        trajectories,
        returns,
        masks,
        *,
        partitions: MinibatchPlan | None = None,
    ) -> MinibatchPlan:
        """Validate frozen values and the trainer's plan without remote work.

        A standalone critic builds the same group-based plan as the actor. A
        trainer-owned critic only validates and reuses the supplied boundaries.
        """

        self.config.validate_minibatches()
        validate_critic_inputs(trajectories, returns, masks)
        return plan_minibatches(
            trajectories,
            masks,
            self.config.ppo_n_minibatches,
            plan=partitions,
        )

    async def update(
        self,
        trajectories,
        returns,
        masks,
        *,
        partitions: MinibatchPlan | None = None,
    ) -> dict[str, float]:
        """Fit frozen returns with clipped value regression on the remote client."""

        start = time.perf_counter()
        partitions = self.validate_update(
            trajectories, returns, masks, partitions=partitions,
        )
        # Keep the scheduler cursor tied to acknowledged optimizer calls, even
        # if a later request fails before the rollout update completes.
        initial_optimizer_steps = self.optimizer_steps
        chunks = []
        for part in partitions.partitions:
            ts, ret, mask = [
                part.select(rows) for rows in (trajectories, returns, masks)
            ]
            chunks.append(
                (
                    critic_datums(ts, self.token_ids),
                    make_value_loss_fn(ts, ret, mask, self.config, self.token_ids),
                )
            )
        # Bind old values and returns once, before any optimizer changes the
        # critic. Every epoch reuses these callbacks and their frozen targets.
        rows = []
        for _ in range(self.config.critic_update_epochs):
            for data, loss_fn in chunks:
                self.datum_provenance = data.provenance
                result = await call_async(
                    self.client, "forward_backward_custom", data, loss_fn=loss_fn
                )
                # Custom loss submits a forward, then a forward_backward.
                self.train_tokens += 2 * compute_train_tokens(data)
                adam = optimizer_params(self._optimizer_config, step=self.optimizer_steps + 1, total_steps=self._lr_total_steps)
                optimizer = await call_async(self.client, "optim_step", adam)
                self.optimizer_steps += 1
                row = {
                    key: float(value)
                    for key, value in result.metrics.items()
                    if key.startswith("critic/")
                    and isinstance(value, (int, float))
                    and np.isfinite(value)
                }
                for name in ("grad_norm", "gradient_norm", "optim/grad_norm"):
                    value = getattr(optimizer, "metrics", {}).get(name)
                    if isinstance(value, (int, float)) and np.isfinite(value):
                        row["critic/grad_norm"] = float(value)
                        break
                rows.append(row)
        self.global_step += 1
        metrics = {}
        for key in {k for row in rows for k in row}:
            present = [row for row in rows if key in row]
            if key.startswith("critic/") and key not in {
                "critic/grad_norm",
                "critic/action_tokens",
            }:
                weights = [row["critic/action_tokens"] for row in present]
                metrics[key] = float(
                    np.average([row[key] for row in present], weights=weights)
                )
            else:
                metrics[key] = float(np.mean([row[key] for row in present]))
        for stem in ("critic/value", "critic/return"):
            mean_name, std_name = stem + "_mean", stem + "_std"
            present = [row for row in rows if mean_name in row and std_name in row]
            if present:
                weights = [row["critic/action_tokens"] for row in present]
                second_moment = np.average(
                    [row[std_name] ** 2 + row[mean_name] ** 2 for row in present],
                    weights=weights,
                )
                metrics[std_name] = float(
                    np.sqrt(max(0.0, second_moment - metrics[mean_name] ** 2))
                )
        old_values = np.asarray(
            [
                value
                for trajectory, mask in zip(trajectories, masks, strict=True)
                for value, active in zip(trajectory.values[:-1], mask, strict=True)
                if active
            ],
            dtype=np.float64,
        )
        target_values = np.asarray(
            [
                value
                for row, mask in zip(returns, masks, strict=True)
                for value, active in zip(row, mask, strict=True)
                if active
            ],
            dtype=np.float64,
        )
        target_variance = float(np.var(target_values))
        metrics["critic/explained_variance"] = (
            1.0 - float(np.var(target_values - old_values)) / target_variance
            if target_variance > 0
            else 0.0
        )
        metrics.update(
            {
                "critic/optimizer_steps": float(self.optimizer_steps),
                "critic/minibatches_configured": float(
                    partitions.configured_count
                ),
                "critic/active_prompt_groups": float(partitions.active_groups),
                "critic/active_trajectories": float(partitions.active_trajectories),
                "critic/minibatches": float(len(chunks)),
                "critic/optimizer_steps_this_batch": float(
                    self.optimizer_steps - initial_optimizer_steps
                ),
                "critic/learning_rate": adam.learning_rate,
                "critic/action_tokens": float(sum(sum(mask) for mask in masks)),
                "time/critic_update": time.perf_counter() - start,
            }
        )
        if self.metrics is not None:
            self.metrics.record(metrics, step=self.global_step)
        return metrics

    async def save_checkpoint(self, step, *, final=False):
        """Persist the critic adapter and publish its checkpoint when enabled."""

        self.checkpoint_path = await save_checkpoint_async(
            self.client, "ppo-critic", step, config=self.config, final=final
        )
        if self.metrics is not None:
            self.metrics.log_text(
                key="checkpoint/path", data=self.checkpoint_path, step=step
            )
        return self.checkpoint_path

    def finish(self, *, state="success", error=None):
        """Finish the optional critic metrics reporter."""

        if self.metrics is not None:
            self.metrics.finish(state=state, error=error)
