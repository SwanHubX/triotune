"""Exercise the rollout scheduler without creating any model clients."""

import asyncio
import unittest
from time import perf_counter

from triotune.trainer.rollout_pipeline import run_rollout_pipeline


class RolloutPipelineTests(unittest.IsolatedAsyncioTestCase):
    async def test_overlap_fifo_and_exhausted_tail(self):
        updating = asyncio.Event()
        collecting = asyncio.Event()
        snapshots = []
        consumed = []
        timings = []
        validated = []
        batches = iter(("first", "second", "tail"))

        async def snapshot():
            snapshots.append(len(consumed))
            return len(consumed)

        async def collect(version):
            batch = next(batches)
            if batch == "second":
                collecting.set()
                await updating.wait()
            return batch, version

        async def consume(batch):
            started = perf_counter()
            if not consumed:
                updating.set()
                await collecting.wait()
            consumed.append(batch)
            return started, perf_counter()

        async def finish_step(batch, timing):
            timings.append(timing)

        def validate_batch(batch):
            validated.append(batch)

        result = await asyncio.wait_for(
            run_rollout_pipeline(
                has_next_update=lambda: True,
                snapshot=snapshot, collect=collect,
                is_empty=lambda batch: False,
                is_exhausted=lambda batch: batch[0] == "tail",
                validate_batch=validate_batch,
                can_prefetch=lambda batch: True,
                consume=consume, finish_step=finish_step,
            ),
            timeout=2,
        )
        self.assertIsNone(result)
        self.assertEqual(consumed, [("first", 0), ("second", 0), ("tail", 1)])
        self.assertEqual(snapshots, [0, 0, 1])
        self.assertEqual(validated, [("first", 0), ("second", 0), ("tail", 1)])
        self.assertEqual([t.queue_depth for t in timings], [1, 1, 0])
        self.assertGreater(timings[0].overlap_seconds, 0)
        self.assertGreater(timings[1].prefetched_seconds, 0)

    async def test_pending_lifecycle(self):
        for failure in ("collect", "update", "both", "cancel", "empty"):
            with self.subTest(failure=failure):
                collecting = asyncio.Event()
                finished = asyncio.Event()
                calls = 0
                consumed = []

                async def snapshot():
                    return 0

                async def collect(
                    version,
                    *,
                    failure=failure,
                    collecting=collecting,
                    finished=finished,
                ):
                    nonlocal calls
                    calls += 1
                    if calls == 1:
                        return ["current"]
                    collecting.set()
                    try:
                        if failure in ("collect", "both"):
                            raise RuntimeError("collect failed")
                        if failure == "empty":
                            return []
                        await asyncio.Future()
                    finally:
                        finished.set()

                async def consume(
                    batch, *, failure=failure, collecting=collecting, consumed=consumed
                ):
                    started = perf_counter()
                    await collecting.wait()
                    if failure in ("update", "both"):
                        raise ValueError("update failed")
                    consumed.append(batch)
                    return started, perf_counter()

                async def finish_step(batch, timing):
                    pass

                task = asyncio.create_task(run_rollout_pipeline(
                    has_next_update=lambda: True,
                    snapshot=snapshot, collect=collect,
                    is_empty=lambda batch: not batch,
                    is_exhausted=lambda batch: False,
                    validate_batch=lambda batch: None,
                    can_prefetch=lambda batch: True,
                    consume=consume, finish_step=finish_step,
                ))
                await asyncio.wait_for(collecting.wait(), timeout=2)
                if failure == "collect":
                    with self.assertRaisesRegex(RuntimeError, "collect failed"):
                        await asyncio.wait_for(task, timeout=2)
                    self.assertEqual(consumed, [["current"]])
                elif failure in ("update", "both"):
                    with self.assertRaisesRegex(ValueError, "update failed"):
                        await asyncio.wait_for(task, timeout=2)
                elif failure == "cancel":
                    task.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await asyncio.wait_for(task, timeout=2)
                else:
                    self.assertEqual(await asyncio.wait_for(task, timeout=2), [])
                self.assertTrue(finished.is_set())
                self.assertEqual(calls, 2)

    async def test_initial_snapshot_error_propagates(self):
        async def snapshot():
            raise RuntimeError("export failed")

        with self.assertRaisesRegex(RuntimeError, "export failed"):
            await run_rollout_pipeline(
                has_next_update=lambda: True,
                snapshot=snapshot,
                collect=None, is_empty=None, is_exhausted=None,
                validate_batch=None, can_prefetch=None, consume=None, finish_step=None,
            )
