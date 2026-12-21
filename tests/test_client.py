from __future__ import annotations

import asyncio
from concurrent.futures import Future
import importlib
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from pytrio import SamplingParams
from pytrio.types import EncodedTextChunk, ImageChunk, ModelInput, SampleResponse, SampleSequence
from pytrio.types.future.api_future import APIFuture

from triotune.api.client_api import call, call_async, wait_async


class _BlockingFuture:
    def result(self) -> str:
        time.sleep(0.05)
        return "blocking-result"


class SamplingResponseTests(unittest.IsolatedAsyncioTestCase):
    async def test_sampling_retains_none_positions_and_generated_text_scores(self):
        prompt = ModelInput(chunks=[
            EncodedTextChunk(tokens=[10]),
            ImageChunk(data=b"image", format="png", expected_tokens=3),
            EncodedTextChunk(tokens=[11]),
        ])
        for scores in ([None, None, None, None, -0.5], [None] * 5):
            with self.subTest(scores=scores):
                response = SampleResponse(
                    sequences=[SampleSequence(tokens=[12], logprobs=[-0.25], stop_reason="stop")],
                    prompt_logprobs=scores,
                    topk_prompt_logprobs=[None, None, None, None, [(11, -0.5)]],
                )
                client = SimpleNamespace(
                    sample=Mock(return_value=response),
                    sample_async=AsyncMock(return_value=response),
                )
                params = SamplingParams(max_tokens=1)
                sync = call(client, "sample", prompt=prompt, num_samples=1, sampling_params=params)
                async_ = await call_async(
                    client, "sample", prompt=prompt, num_samples=1, sampling_params=params,
                )
                for result in (sync, async_):
                    self.assertIs(result, response)
                    self.assertEqual(result.prompt_logprobs, scores)
                    self.assertEqual(len(result.prompt_logprobs), len(prompt))
                    self.assertEqual(result.topk_prompt_logprobs[:4], [None] * 4)
                    self.assertEqual(result.sequences[0].tokens, [12])
                    self.assertEqual(result.sequences[0].logprobs, [-0.25])
                self.assertIs(client.sample.call_args.kwargs["prompt"], prompt)
                self.assertIs(client.sample_async.call_args.kwargs["prompt"], prompt)

    async def test_compute_logprobs_keeps_raw_positions_until_scoring(self):
        values = [None, None, None, -0.5, -0.25]
        client = SimpleNamespace(
            compute_logprobs=Mock(return_value=values),
            compute_logprobs_async=AsyncMock(return_value=values),
        )
        self.assertIs(call(client, "compute_logprobs", "input"), values)
        self.assertIs(await call_async(client, "compute_logprobs", "input"), values)
        self.assertEqual(values, [None, None, None, -0.5, -0.25])


class WaitAsyncTests(unittest.IsolatedAsyncioTestCase):
    async def test_call_async_local_deadline_cancels_request(self) -> None:
        cancelled = asyncio.Event()

        class Client:
            async def sample_async(self):
                try:
                    await asyncio.Event().wait()
                finally:
                    cancelled.set()

        with self.assertRaisesRegex(TimeoutError, "sample request deadline exceeded"):
            await call_async(Client(), "sample", timeout=0.01)
        self.assertTrue(cancelled.is_set())

    async def test_sdk_timeout_error_is_not_reclassified_as_local_deadline(self) -> None:
        error = TimeoutError("SDK transport timeout")

        class Client:
            async def sample_async(self):
                raise error

        with self.assertRaises(TimeoutError) as caught:
            await call_async(Client(), "sample", timeout=1)
        self.assertIs(caught.exception, error)
        self.assertEqual(str(caught.exception), "SDK transport timeout")

    async def test_call_async_rejects_invalid_deadlines(self) -> None:
        class Client:
            async def sample_async(self):
                return None

        for value in (0, -1, float("inf"), True):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "finite positive"):
                await call_async(Client(), "sample", timeout=value)

    async def test_async_checkpoint_api_future_does_not_block_event_loop(self) -> None:
        future: Future[str] = Future()
        threading.Timer(0.05, future.set_result, args=("checkpoint",)).start()

        class Client:
            async def save_state_async(self, *, name: str) -> APIFuture[str]:
                self.name = name
                return APIFuture(future)

        loop_progressed = asyncio.Event()

        async def tick() -> None:
            await asyncio.sleep(0.01)
            loop_progressed.set()

        client = Client()
        tick_task = asyncio.create_task(tick())
        result = await call_async(client, "save_state", name="step-1")

        self.assertEqual(result, "checkpoint")
        self.assertEqual(client.name, "step-1")
        self.assertTrue(loop_progressed.is_set())
        await tick_task

    def test_legacy_utils_path_aliases_client_api_module(self) -> None:
        client_api = importlib.import_module("triotune.api.client_api")
        legacy = importlib.import_module("triotune.utils.client")
        self.assertIs(legacy, client_api)

    async def test_resolves_coroutine_returning_native_future(self) -> None:
        async def submit() -> asyncio.Future[str]:
            future = asyncio.get_running_loop().create_future()
            asyncio.get_running_loop().call_soon(future.set_result, "native-result")
            return future

        self.assertEqual(await wait_async(submit()), "native-result")

    async def test_blocking_result_does_not_block_event_loop(self) -> None:
        loop_progressed = asyncio.Event()

        async def tick() -> None:
            await asyncio.sleep(0.01)
            loop_progressed.set()

        tick_task = asyncio.create_task(tick())
        result = await wait_async(_BlockingFuture())

        self.assertEqual(result, "blocking-result")
        self.assertTrue(loop_progressed.is_set())
        await tick_task


if __name__ == "__main__":
    unittest.main()
