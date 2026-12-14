"""Check standalone sampling and failure cleanup without SDK authentication."""

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from triotune.utils.cli.policy_config import ModelSource, SamplingConfig
from triotune.utils.cli.policy_runtime import open_policy, own_workflow, owned_resources


class Sampler:
    sampling_run_cuid = "snapshot"

    def __init__(self):
        self.close = AsyncMock()
        self.sample_async = AsyncMock(return_value=SimpleNamespace(
            sequences=[SimpleNamespace(text="answer", tokens=[1, 2], stop_reason="stop")],
            input_tokens=4, output_tokens=2,
        ))

    def get_tokenizer(self):
        return SimpleNamespace(name_or_path="base")


class Service:
    def __init__(self):
        self.sampler = Sampler()
        self.create_sampling_client_async = AsyncMock(return_value=self.sampler)
        self.close = AsyncMock()


class PolicyRuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def test_workflow_and_environment_resources_close_in_reverse_order(self):
        closed = []

        class Pool:
            async def close(self):
                closed.append("pool")

        class Runner:
            def __init__(self):
                self.pool = Pool()

        class Workflow:
            def __init__(self):
                self.runner = Runner()

            async def close(self):
                closed.append("workflow")

        async with owned_resources() as own:
            own_workflow(Workflow(), own)
        self.assertEqual(closed, ["workflow", "pool"])

    async def test_checkpoint_parameters_and_close(self):
        service = Service()
        model = ModelSource("base", checkpoint="trio://sampler/checkpoint")
        config = SamplingConfig(top_p=.6, max_tokens=5)
        async with open_policy(model, config, service_factory=lambda: service) as session:
            sample = await session.sample_text([9, 8], seed=7)
        service.create_sampling_client_async.assert_awaited_once_with(
            base_model="base", model_path="trio://sampler/checkpoint"
        )
        call = service.sampler.sample_async.call_args.kwargs
        self.assertEqual(call["prompt"].to_ints(), [9, 8])
        self.assertEqual(call["sampling_params"].seed, 7)
        self.assertEqual(call["sampling_params"].top_p, .6)
        self.assertEqual(sample.generations[0].text, "answer")
        self.assertEqual(sample.usage["output_tokens"], 2)
        service.close.assert_awaited_once()
        service.sampler.close.assert_awaited_once()

    async def test_checkpoint_load_failure_does_not_fallback_to_base_model(self):
        service = Service()
        service.create_sampling_client_async.side_effect = ValueError(
            "checkpoint token must stay private"
        )
        model = ModelSource("base", checkpoint="trio://sampler/missing")

        with self.assertRaisesRegex(ValueError, "checkpoint token"):
            async with open_policy(model, SamplingConfig(), service_factory=lambda: service):
                self.fail("A failed sampler checkpoint load must not start a base-model session.")

        service.create_sampling_client_async.assert_awaited_once_with(
            base_model="base", model_path="trio://sampler/missing"
        )
        service.close.assert_awaited_once()
        service.sampler.close.assert_not_awaited()

    async def test_failure_and_cancellation_close_all_acquired_resources(self):
        for failure in (RuntimeError("sampling failed"), asyncio.CancelledError()):
            with self.subTest(failure=failure):
                service = Service()
                service.sampler.sample_async.side_effect = failure
                with self.assertRaises(type(failure)):
                    async with open_policy(
                        ModelSource("base"), SamplingConfig(), service_factory=lambda: service
                    ) as session:
                        await session.sample_text([1], seed=None)
                service.close.assert_awaited_once()
                service.sampler.close.assert_awaited_once()

    async def test_partial_initialization_and_cleanup_error(self):
        service = Service()
        service.create_sampling_client_async.side_effect = ValueError("startup")
        service.close.side_effect = RuntimeError("cleanup")
        with self.assertRaisesRegex(ValueError, "startup") as error:
            async with open_policy(ModelSource("base"), SamplingConfig(), service_factory=lambda: service):
                self.fail("Partial initialization must not yield a session.")
        self.assertIn("cleanup", str(error.exception.__notes__))
        service.sampler.close.assert_not_awaited()

    async def test_cancellation_during_sampler_creation_closes_late_resource(self):
        service = Service()
        started = asyncio.Event()
        release = asyncio.Event()

        async def create_sampler(**_):
            started.set()
            await release.wait()
            return service.sampler

        service.create_sampling_client_async.side_effect = create_sampler
        manager = open_policy(
            ModelSource("base"),
            SamplingConfig(),
            service_factory=lambda: service,
        )
        task = asyncio.create_task(manager.__aenter__())
        await started.wait()
        task.cancel()
        release.set()
        with self.assertRaises(asyncio.CancelledError):
            await task
        service.close.assert_awaited_once()
        service.sampler.close.assert_awaited_once()
