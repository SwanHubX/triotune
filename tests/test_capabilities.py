from __future__ import annotations

import unittest
import time

import pytrio

from triotune.api.capabilities import (
    CapabilityRegistry,
    bind_client,
    normalize_capabilities,
    validate_client_request,
    validate_operation,
    validate_samples_per_prompt,
    validate_training_rank,
)
from triotune.api.cli_args import ModelConfig, PPORolloutConfig
from triotune.utils.cli.policy_config import SamplingConfig


class CapabilityNormalizationTests(unittest.TestCase):
    def test_normalizes_models_and_keeps_empty_fields_unknown(self):
        snapshot = normalize_capabilities({
            "supported_models": [{
                "model_name": "  custom/model ",
                "max_context_length": None,
                "training": {"available": True, "max_seq_len": None},
                "sampling": {},
            }]
        })
        model = snapshot.model("custom/model")
        self.assertIsNotNone(model)
        self.assertIsNone(model.max_context_length)
        self.assertIsNone(model.training.max_seq_len)
        self.assertIsNone(model.sampling.available)
        self.assertIsNone(snapshot.model("missing"))

    def test_explicit_unavailable_rejects_but_unknown_is_allowed(self):
        class Service:
            def get_server_capabilities(self):
                return {"supported_models": [{
                    "model_name": "m",
                    "training": {"available": True},
                    "sampling": {"available": False},
                }]}

        async def run():
            with self.assertRaisesRegex(ValueError, "sampling unavailable"):
                await validate_operation(Service(), "m", "sampling")
            self.assertIsNone(await validate_operation(ServiceWithoutQuery(), "m", "sampling"))

        import asyncio
        asyncio.run(run())

    def test_cache_uses_ttl_and_refreshes_stale_entries(self):
        class Service:
            calls = 0

            def get_server_capabilities(self):
                self.calls += 1
                return {"supported_models": []}

        async def run():
            registry = CapabilityRegistry(ttl_seconds=60)
            service = Service()
            await registry.get(service)
            await registry.get(service)
            self.assertEqual(service.calls, 1)
            registry.invalidate(service)
            await registry.get(service)
            self.assertEqual(service.calls, 2)

        import asyncio
        asyncio.run(run())

    def test_cache_expiration_refetches_capabilities(self):
        class Service:
            calls = 0

            def get_server_capabilities(self):
                self.calls += 1
                return {"supported_models": []}

        async def run():
            registry = CapabilityRegistry(ttl_seconds=0.001)
            service = Service()
            await registry.get(service)
            time.sleep(0.005)
            await registry.get(service)
            self.assertEqual(service.calls, 2)

        import asyncio
        asyncio.run(run())


class CapabilityConstraintTests(unittest.TestCase):
    def test_num_samples_inclusive_boundary(self):
        validate_samples_per_prompt(32)
        with self.assertRaisesRegex(ValueError, "per-prompt limit 32"):
            validate_samples_per_prompt(33)

    def test_rank_uses_exact_deployment_id_and_positive_integer(self):
        validate_training_rank("qwen4-35b-a3b", 64)
        with self.assertRaisesRegex(ValueError, "limit 64"):
            validate_training_rank("qwen4-35b-a3b", 65)
        validate_training_rank("custom/qwen4-35b-a3b-derived", 128)
        with self.assertRaises(ValueError):
            validate_training_rank("custom", True)
        with self.assertRaisesRegex(ValueError, "limit 64"):
            ModelConfig(name="qwen4-35b-a3b", lora_rank=65)

    def test_public_sampling_configs_enforce_the_same_per_prompt_limit(self):
        with self.assertRaisesRegex(ValueError, "per-prompt limit 32"):
            PPORolloutConfig(num_generations=33)
        with self.assertRaisesRegex(ValueError, "per-prompt limit 32"):
            SamplingConfig(num_generations=33)

    def test_wire_request_size_uses_pytrio_request_schema(self):
        from triotune.api.capabilities import sampling_request_bytes

        prompt = pytrio.ModelInput.from_ints([1, 2, 3])
        size = sampling_request_bytes(prompt, pytrio.SamplingParams(max_tokens=8), 2)
        self.assertGreater(size, 0)

    def test_shared_sampler_preflight_checks_candidate_boundary_and_context(self):
        class Service:
            def get_server_capabilities(self):
                return {"supported_models": [{
                    "model_name": "m",
                    "max_context_length": 16,
                    "sampling": {"available": True, "max_seq_len": 16},
                }]}

        class Sampler:
            pass

        import asyncio
        service, sampler = Service(), Sampler()
        bind_client(sampler, service, "m", "sampling")

        async def run():
            with self.assertRaisesRegex(ValueError, "limit 32"):
                await validate_client_request(
                    sampler, "sample", (), {
                        "prompt": pytrio.ModelInput.from_ints([1]),
                        "num_samples": 33,
                        "sampling_params": pytrio.SamplingParams(max_tokens=1),
                    },
                )
            with self.assertRaisesRegex(ValueError, "leaves no generation budget"):
                await validate_client_request(
                    sampler, "sample", (), {
                        "prompt": pytrio.ModelInput.from_ints(list(range(16))),
                        "num_samples": 1,
                        "sampling_params": pytrio.SamplingParams(max_tokens=1),
                    },
                )
            params = pytrio.SamplingParams(max_tokens=10)
            await validate_client_request(
                sampler, "sample", (), {
                    "prompt": pytrio.ModelInput.from_ints(list(range(10))),
                    "num_samples": 1,
                    "sampling_params": params,
                },
            )
            self.assertEqual(params.max_tokens, 6)

        asyncio.run(run())


class ServiceWithoutQuery:
    pass


if __name__ == "__main__":
    unittest.main()
