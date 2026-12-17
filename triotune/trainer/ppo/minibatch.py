"""Plan PPO optimizer updates once, keeping comparison groups intact.

The trainer owns the plan; actor and critic reuse its immutable row indices.
A partition is one optimizer update per component epoch, not a microbatch for
gradient accumulation. Targets remain owned by the original prepared batch.
"""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import TypeVar

from .trajectory import PreparedBatch, Trajectory


_Row = TypeVar("_Row")


@dataclass(frozen=True)
class MinibatchPartition:
    """Whole active groups and their row indices in the original rollout batch."""

    group_ids: tuple[str, ...]
    indices: tuple[int, ...]

    def select(self, rows: Sequence[_Row]) -> list[_Row]:
        """Select aligned rows while retaining the original frozen row objects."""
        return [rows[index] for index in self.indices]


@dataclass(frozen=True)
class MinibatchPlan:
    """A stable schedule shared by independently optimized actor and critic.

    The configured count is an upper bound. The number of partitions records
    the actual update count after filtering and tail-batch reduction.
    """

    configured_count: int
    partitions: tuple[MinibatchPartition, ...]

    @property
    def active_groups(self) -> int:
        return sum(len(part.group_ids) for part in self.partitions)

    @property
    def active_trajectories(self) -> int:
        return sum(len(part.indices) for part in self.partitions)

    def validate(
        self,
        trajectories: Sequence[Trajectory],
        masks: Sequence[Sequence[bool]],
        count: int,
    ) -> None:
        """Reject stale membership before either optimizer submits gradients.

        Inputs remain caller-owned even though the plan is immutable. Check
        against their current masks so a reused plan cannot train masked rows,
        omit active responses, split a group, or repeat an optimizer partition.
        """
        groups = _active_groups(trajectories, masks, count)
        if (
            self.configured_count != count
            or len(self.partitions) != min(count, len(groups))
        ):
            raise ValueError("PPO partition count differs from the shared configuration.")
        seen = []
        for part in self.partitions:
            if not part.group_ids or not part.indices:
                raise ValueError("PPO partitions must be nonempty.")
            if any(group not in groups for group in part.group_ids):
                raise ValueError("PPO partition contains an unknown comparison group.")
            expected = tuple(i for group in part.group_ids for i in groups[group])
            if any(type(i) is not int for i in part.indices) or part.indices != expected:
                raise ValueError(
                    "PPO partition members must preserve complete active groups."
                )
            seen.extend(part.group_ids)
        # Ordered coverage also rejects duplicate groups across partitions.
        if seen != list(groups):
            raise ValueError("PPO partitions must cover each active comparison group once.")


def _active_groups(
    trajectories: Sequence[Trajectory],
    masks: Sequence[Sequence[bool]],
    count: int,
) -> dict[str, list[int]]:
    """Index final training masks in first-seen comparison-group order."""
    if type(count) is not int or count < 1:
        raise ValueError("ppo_n_minibatches must be a positive integer.")
    if len(trajectories) != len(masks):
        raise ValueError("PPO trajectories and masks must align.")
    groups: dict[str, list[int]] = {}
    for index, (trajectory, mask) in enumerate(zip(trajectories, masks, strict=True)):
        if len(mask) != len(trajectory.completion_tokens) or any(
            type(x) is not bool for x in mask
        ):
            raise ValueError("PPO masks must be token aligned and boolean.")
        if any(mask):
            # Use semantic comparison identity, which can span several physical
            # prompt fragments in an Agent rollout. Fully masked rows are absent.
            groups.setdefault(trajectory.comparison_group_id, []).append(index)
    if not groups:
        raise ValueError(
            "PPO update has no active prompt groups: "
            "all masks are zero or the batch is empty."
        )
    return groups


def plan_minibatches(
    trajectories: Sequence[Trajectory],
    masks: Sequence[Sequence[bool]],
    count: int,
    *,
    plan: MinibatchPlan | None = None,
) -> MinibatchPlan:
    """Reuse a validated plan or build balanced, nonempty group partitions.

    Direct component calls can build their own plan. Trainer-owned updates pass
    the same plan to both components; validation never changes its boundaries.
    """
    if plan is not None:
        plan.validate(trajectories, masks, count)
        return plan

    groups = _active_groups(trajectories, masks, count)
    group_ids = tuple(groups)
    count_actual = min(count, len(groups))
    width, remainder = divmod(len(groups), count_actual)
    partitions = []
    start = 0
    # Assign one extra group to the first remainder partitions. Balancing groups
    # rather than response counts preserves the prompt-level update contract.
    for index in range(count_actual):
        end = start + width + (index < remainder)
        ids = group_ids[start:end]
        partitions.append(
            MinibatchPartition(ids, tuple(i for group in ids for i in groups[group]))
        )
        start = end
    return MinibatchPlan(count, tuple(partitions))


def partition_batches(
    batch: PreparedBatch, plan: MinibatchPlan,
) -> Iterator[PreparedBatch]:
    """Build row views without recomputing advantages or policy/value targets."""
    count, active_groups = len(plan.partitions), plan.active_groups
    for part in plan.partitions:
        # Averaging K partition losses must retain the full batch's group mean:
        # each partition contributes K * local_groups / total_active_groups.
        yield PreparedBatch(
            trajectories=part.select(batch.trajectories),
            advantages=part.select(batch.advantages),
            returns=part.select(batch.returns),
            masks=part.select(batch.masks),
            proximal_logprobs=part.select(batch.proximal_logprobs),
            prompt_mean_scale=count * len(part.group_ids) / active_groups,
            loss_weights=part.select(batch.loss_weights) if batch.loss_weights else [],
        )
