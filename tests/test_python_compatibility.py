"""Behavioral tests for the narrow Python 3.10 compatibility boundary."""

from __future__ import annotations

import asyncio
import unittest

try:
    from builtins import ExceptionGroup
except ImportError:  # Python 3.10 uses the declared backport.
    from exceptiongroup import ExceptionGroup

from triotune.utils.asyncio_compat import (
    TIMEOUT_EXCEPTIONS,
    gather_cancel_on_error,
    timeout,
    wait_for,
)


class AsyncioCompatibilityTests(unittest.IsolatedAsyncioTestCase):
    async def test_gather_retains_input_order(self) -> None:
        async def finish_after(delay: float, value: int) -> int:
            await asyncio.sleep(delay)
            return value

        results = await gather_cancel_on_error(
            finish_after(0.01, 1),
            finish_after(0, 2),
        )

        self.assertEqual(results, [1, 2])

    async def test_gather_cancels_and_drains_siblings_after_failure(self) -> None:
        sibling_started = asyncio.Event()
        sibling_cancelled = asyncio.Event()

        async def fail_after_sibling_starts() -> None:
            await sibling_started.wait()
            raise RuntimeError("transaction failed")

        async def wait_until_cancelled() -> None:
            sibling_started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                sibling_cancelled.set()
                raise

        with self.assertRaises(ExceptionGroup) as raised:
            await gather_cancel_on_error(
                fail_after_sibling_starts(),
                wait_until_cancelled(),
            )

        self.assertTrue(
            any(
                isinstance(error, RuntimeError) and str(error) == "transaction failed"
                for error in raised.exception.exceptions
            )
        )
        # The helper does not return until cancellation cleanup has completed,
        # so callers can safely start the next transaction immediately.
        self.assertTrue(sibling_cancelled.is_set())

    async def test_timeout_converts_its_deadline_to_timeout_error(self) -> None:
        with self.assertRaises(TIMEOUT_EXCEPTIONS):
            async with timeout(0.01):
                await asyncio.Event().wait()

    async def test_wait_for_exposes_the_builtin_timeout_error(self) -> None:
        with self.assertRaises(TimeoutError):
            await wait_for(asyncio.Event().wait(), 0.01)


if __name__ == "__main__":
    unittest.main()
