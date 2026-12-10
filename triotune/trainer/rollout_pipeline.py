"""Overlap one future rollout batch with a serialized training consumer."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from time import perf_counter
from typing import TypeVar

Snapshot = TypeVar("Snapshot")
Batch = TypeVar("Batch")


@dataclass(frozen=True, slots=True)
class RolloutTiming:
    """Wall-clock measurements for one successfully consumed update."""

    started: float
    wait_seconds: float
    snapshot_seconds: float
    overlap_seconds: float
    prefetched_seconds: float
    queue_depth: int


@dataclass(slots=True)
class _CollectionInterval:
    started: float | None = None
    finished: float | None = None

    def overlap(self, start: float, end: float) -> float:
        """Return the active part of this collection within the update."""

        if self.started is None:
            return 0.0
        finished = end if self.finished is None else self.finished
        return max(0.0, min(end, finished) - max(start, self.started))

    def duration(self) -> float:
        """Return the duration of an awaited collection."""

        assert self.started is not None and self.finished is not None
        return self.finished - self.started


async def run_rollout_pipeline(
    *,
    has_next_update: Callable[[], bool],
    snapshot: Callable[[], Awaitable[Snapshot]],
    collect: Callable[[Snapshot], Awaitable[Batch]],
    is_empty: Callable[[Batch], bool],
    is_exhausted: Callable[[Batch], bool],
    validate_batch: Callable[[Batch], None],
    can_prefetch: Callable[[Batch], bool],
    consume: Callable[[Batch], Awaitable[tuple[float, float]]],
    finish_step: Callable[[Batch, RolloutTiming], Awaitable[None]],
) -> Batch | None:
    """Train in launch order and return the empty batch, if the source ran out.

    The future batch owns the only slot until its result has been awaited. The
    consumer returns the update interval and owns all training side effects.
    """

    pending: asyncio.Task[Batch] | None = None
    pending_interval = _CollectionInterval()

    async def collect_timed(policy: Snapshot, interval: _CollectionInterval) -> Batch:
        interval.started = perf_counter()
        try:
            return await collect(policy)
        finally:
            interval.finished = perf_counter()

    try:
        while has_next_update():
            started = perf_counter()
            wait_seconds = snapshot_seconds = prefetched_seconds = 0.0
            if pending is None:
                policy = await snapshot()
                snapshot_seconds = perf_counter() - started
                batch = await collect(policy)
            else:
                batch = await pending
                wait_seconds = perf_counter() - started
                prefetched_seconds = pending_interval.duration()
                pending = None
            if is_empty(batch):
                return batch

            validate_batch(batch)
            exhausted = is_exhausted(batch)
            if not exhausted and can_prefetch(batch):
                export_started = perf_counter()
                policy = await snapshot()
                snapshot_seconds += perf_counter() - export_started
                pending_interval = _CollectionInterval()
                pending = asyncio.create_task(collect_timed(policy, pending_interval))

            update_start, update_end = await consume(batch)
            await finish_step(
                batch,
                RolloutTiming(
                    started=started,
                    wait_seconds=wait_seconds,
                    snapshot_seconds=snapshot_seconds,
                    overlap_seconds=(
                        pending_interval.overlap(update_start, update_end)
                        if pending is not None
                        else 0.0
                    ),
                    prefetched_seconds=prefetched_seconds,
                    queue_depth=int(pending is not None),
                ),
            )
            if exhausted:
                break
    finally:
        if pending is not None:
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)
    return None
