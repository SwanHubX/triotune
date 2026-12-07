"""Keep the package's asyncio behavior consistent on Python 3.10 and newer.

Python 3.11 added two primitives used by TrioTune: ``asyncio.TaskGroup`` and
``asyncio.timeout``.  Version checks live in this module so orchestration code
can express cancellation and deadline policy without branching on the Python
runtime.  Native standard-library implementations always win when available;
the compatibility paths therefore affect Python 3.10 only.
"""

from __future__ import annotations

import asyncio
import sys
from collections.abc import Awaitable, Coroutine
from typing import Any, TypeVar

if sys.version_info >= (3, 11):
    # Keep the native context manager on every runtime that provides it.  In
    # particular, it owns the subtle distinction between an external task
    # cancellation and cancellation initiated by the deadline itself.
    from asyncio import timeout
else:
    # async-timeout 4 exposes the same ``async with timeout(delay)`` contract
    # on Python 3.10 and converts its own cancellation into TimeoutError.  It
    # is a conditional direct dependency, rather than an incidental aiohttp
    # dependency, because this module imports it as part of the public runtime.
    from async_timeout import timeout
    from exceptiongroup import ExceptionGroup

# ``asyncio.TimeoutError`` became an alias of the built-in ``TimeoutError`` in
# Python 3.11.  They are distinct classes on Python 3.10, where wait_for() and
# async-timeout raise the asyncio class while application deadlines commonly
# raise the built-in class.  Callers that classify deadlines must accept both.
TIMEOUT_EXCEPTIONS = (TimeoutError, asyncio.TimeoutError)


_ResultT = TypeVar("_ResultT")


async def gather_cancel_on_error(
    *coroutines: Coroutine[Any, Any, _ResultT],
) -> list[_ResultT]:
    """Run sibling coroutines as one failure-atomic asynchronous operation.

    Results retain input order even when operations finish out of order.  If a
    child fails, every unfinished sibling is cancelled and awaited before the
    exception escapes.  Draining cancelled children is essential: it prevents
    remote requests from surviving past a failed training transaction and
    avoids unobserved task exceptions during event-loop shutdown.

    Python 3.11 and newer use ``TaskGroup`` directly, preserving native
    ``ExceptionGroup`` and external-cancellation behavior.  Python 3.10 uses
    ``gather`` plus an explicit cancel-and-drain step, then raises the official
    ``exceptiongroup`` backport so callers observe the same ordinary failure
    surface on every supported interpreter.
    """

    if sys.version_info >= (3, 11):
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(coroutine) for coroutine in coroutines]
        return [task.result() for task in tasks]

    tasks = [asyncio.create_task(coroutine) for coroutine in coroutines]
    try:
        return list(await asyncio.gather(*tasks))
    except BaseException as error:
        # BaseException is deliberate.  Parent cancellation and process-level
        # interrupts must not leave child operations running in the background.
        for task in tasks:
            task.cancel()
        # return_exceptions prevents cleanup failures from replacing the
        # original error and gives us every sibling failure that raced with
        # cancellation.  Cancelled siblings are lifecycle outcomes, not root
        # causes, so they are deliberately absent from the exception group.
        outcomes = await asyncio.gather(*tasks, return_exceptions=True)
        if isinstance(error, Exception) and not isinstance(
            error, asyncio.CancelledError
        ):
            failures = [
                outcome
                for outcome in outcomes
                if isinstance(outcome, Exception)
                and not isinstance(outcome, asyncio.CancelledError)
            ]
            raise ExceptionGroup("unhandled errors in a TaskGroup", failures)
        # Preserve external cancellation, KeyboardInterrupt, and SystemExit
        # exactly instead of wrapping process-control signals in a group.
        raise


async def wait_for(awaitable: Awaitable[_ResultT], delay: float | None) -> _ResultT:
    """Apply an asyncio deadline with one exception type across Python versions.

    Python 3.10's ``asyncio.wait_for`` raises ``asyncio.TimeoutError``, which is
    distinct from the built-in ``TimeoutError`` used by TrioTune's public
    contracts.  Python 3.11 merged those classes.  Translating only the legacy
    asyncio exception keeps retry classification and caller-visible behavior
    identical without changing cancellation or successful results.
    """

    try:
        return await asyncio.wait_for(awaitable, delay)
    except asyncio.TimeoutError as error:
        if sys.version_info < (3, 11):
            raise TimeoutError(str(error)) from error
        raise


__all__ = [
    "TIMEOUT_EXCEPTIONS",
    "gather_cancel_on_error",
    "timeout",
    "wait_for",
]
