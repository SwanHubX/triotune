from __future__ import annotations

import unittest
import time

import pytrio

from triotune.api.capabilities import (
    CapabilityRegistry,
    bind_client,
    normalize_capabilities,
    validate_client_request,
    validate_config_context_budget,
    validate_policy_config_capability,
    validate_sampling_batch,
    validate_trainer_config_capability,
    classify_remote_error,
    validate_operation,
    validate_samples_per_prompt,
    validate_sampling_budget,
    validate_training_rank,
)
from triotune.api.cli_args import ModelConfig, PPOConfig, PPORolloutConfig, SFTConfig, SFTDataConfig
from triotune.utils.cli.policy_config import SamplingConfig


class CapabilityNormalizationTests(unittest.TestCase):
    def test_image_support_is_unknown_for_current_sdk_and_custom_models(self):
        from triotune.api.capabilities import validate_image_operation

        for model_id in ("Qwen/Qwen3.5-4B", "custom/private-vision:256k"):
            snapshot = normalize_capabilities({"supported_models": [{
                "model_name": model_id, "training": {"available": True},
                "sampling": {"available": True},
                # Unverified field names must not be interpreted as SDK facts.
                "modalities": {"training": True},
            }]})
            model = snapshot.model(model_id)
            for operation in ("training", "sampling", "scoring"):
                self.assertEqual(validate_image_operation(model, operation, component="actor"), "unknown")
            self.assertEqual(validate_image_operation(None, "training", component="student"), "unknown")

    def test_image_evidence_is_operation_and_session_scoped_and_expires(self):
        from unittest.mock import patch
        from triotune.api import ImageCapability, ImageCapabilityEvidence
        from triotune.api.capabilities import validate_image_operation

        class Service:
            # Match the current PyTRIO SDK field. Deliberately do not expose
            # workspace_id, which used to make this scope change invisible.
            workspace_cuid = "workspace-A"
            deployment_id = "deployment-64k"
            service_version = "v1"
            calls = 0

            def get_server_capabilities(self):
                self.calls += 1
                return {"supported_models": [{"model_name": "custom/model"}]}

        registry = CapabilityRegistry()
        service, other_service = Service(), Service()
        evidence = ImageCapabilityEvidence(
            "custom/model", "training",
            ImageCapability("unsupported", "deployment_doc", "deployment-report", 110, "report-v1"),
            workspace_id="workspace-A", deployment_id="deployment-64k", service_version="v1",
        )
        registry.set_image_evidence(service, [evidence])
        with patch("triotune.api.capabilities.time.time", return_value=100):
            model = registry.get_sync(service).model("custom/model")
            self.assertEqual(validate_image_operation(model, "sampling", component="actor"), "unknown")
            with self.assertRaisesRegex(ValueError, "teacher.*image_training=unsupported.*deployment-report"):
                validate_image_operation(model, "training", component="teacher")
            self.assertEqual(registry.get_sync(other_service).model("custom/model").image_training.status, "unknown")
            service.workspace_cuid = "workspace-B"
            self.assertEqual(registry.get_sync(service).model("custom/model").image_training.status, "unknown")
            self.assertEqual(service.calls, 2)
            service.workspace_cuid = "workspace-A"
            service.deployment_id = "deployment-256k"
            self.assertEqual(registry.get_sync(service).model("custom/model").image_training.status, "unknown")
        service.deployment_id = "deployment-64k"
        with patch("triotune.api.capabilities.time.time", return_value=111):
            self.assertEqual(registry.get_sync(service).model("custom/model").image_training.status, "unknown")
            # A previously returned snapshot cannot keep expired facts live.
            self.assertEqual(validate_image_operation(model, "training", component="actor"), "unknown")

    def test_image_conflicts_and_unknown_roles_do_not_trigger_paid_probes(self):
        import asyncio
        from unittest.mock import patch
        from triotune.api import ImageCapability, ImageCapabilityEvidence
        from triotune.api.capabilities import validate_image_config_capability

        class Service:
            def get_server_capabilities(self):
                return {"supported_models": [{"model_name": "m", "training": {"available": True}}]}

        registry, service = CapabilityRegistry(), Service()
        records = [ImageCapabilityEvidence("m", "scoring", ImageCapability(
            status, "validation", source, 200, "v1"
        )) for status, source in (("supported", "report-1"), ("unsupported", "report-2"))]
        registry.set_image_evidence(service, records)
        with patch("triotune.api.capabilities.time.time", return_value=100):
            model = asyncio.run(registry.get(service)).model("m")
            self.assertEqual(model.image_scoring.status, "unknown")
            self.assertEqual(model.image_scoring.source, "conflicting_evidence")
            registry.set_image_evidence(service, records[1:])
            model = registry.get_sync(service).model("m")
            for component in ("actor", "student", "teacher:one", "teacher:two", "reference", "critic"):
                with self.subTest(component=component):
                    self.assertEqual(validate_image_config_capability(
                        SFTConfig(), model, component=component, operations=("scoring",)), {})
                    with self.assertRaisesRegex(ValueError, component + ".*image_scoring"):
                        validate_image_config_capability(SFTConfig(data={"media": {"enabled": True}}),
                                                        model, component=component, operations=("scoring",))
                    self.assertEqual(validate_image_config_capability(
                        SFTConfig(data={"media": {"enabled": True}}), model,
                        component=component, operations=("training",)), {"training": "unknown"})

    def test_image_enabled_trainer_rejects_only_explicit_training_denial(self):
        from triotune.api import ImageCapability
        from triotune.api.capabilities import ModelCapability

        model = ModelCapability("custom/vision", image_training=ImageCapability(
            "unsupported", "validation", "real-training-report"
        ))
        validate_trainer_config_capability(SFTConfig(), model, model.model_id)
        with self.assertRaisesRegex(ValueError, "critic.*image_training=unsupported"):
            validate_trainer_config_capability(SFTConfig(data={"media": {"enabled": True}}),
                                              model, model.model_id, component="critic")
        validate_trainer_config_capability(SFTConfig(data={"media": {"enabled": True}}), None, "unlisted/custom")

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
        validate_training_rank("Qwen/Qwen4-35B-A3B", 64)
        with self.assertRaisesRegex(ValueError, "limit 64"):
            validate_training_rank("Qwen/Qwen4-35B-A3B", 65)
        validate_training_rank("custom/qwen4-35b-a3b-derived", 128)
        with self.assertRaises(ValueError):
            validate_training_rank("custom", True)
        with self.assertRaisesRegex(ValueError, "limit 64"):
            ModelConfig(name="Qwen/Qwen4-35B-A3B", lora_rank=65)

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

    def test_sampling_budget_uses_known_output_and_context_limits(self):
        model = normalize_capabilities({"supported_models": [{
            "model_name": "m",
            "sampling": {
                "max_seq_len": 8,
                "max_output_tokens": 3,
            },
        }]}).model("m")

        params = {"max_tokens": 7}
        self.assertEqual(validate_sampling_budget(model, list(range(5)), params), 3)
        self.assertEqual(params["max_tokens"], 3)

        params = {"max_tokens": 3}
        self.assertEqual(validate_sampling_budget(model, list(range(5)), params), 3)
        with self.assertRaisesRegex(ValueError, "leaves no generation budget"):
            validate_sampling_budget(model, list(range(8)), {"max_tokens": 1})

        unknown = normalize_capabilities({"supported_models": [{
            "model_name": "unknown",
            "sampling": {},
        }]}).model("unknown")
        params = {"max_tokens": 100}
        self.assertIsNone(validate_sampling_budget(unknown, list(range(1000)), params))
        self.assertEqual(params["max_tokens"], 100)

    def test_request_byte_limit_is_inclusive_and_only_applied_when_known(self):
        from triotune.api.capabilities import sampling_request_bytes, validate_sampling_request

        prompt = pytrio.ModelInput.from_ints([1, 2, 3])
        params = pytrio.SamplingParams(max_tokens=8)
        size = sampling_request_bytes(prompt, params, 1)
        self.assertEqual(
            validate_sampling_request(
                prompt, params, 1, max_request_bytes=size,
            ),
            size,
        )
        with self.assertRaisesRegex(ValueError, f"request is {size} bytes"):
            validate_sampling_request(
                prompt, params, 1, max_request_bytes=size - 1,
            )
        self.assertEqual(
            validate_sampling_request(prompt, params, 1, max_request_bytes=None),
            size,
        )

    def test_aggregate_sampling_request_checks_combined_bytes(self):
        from triotune.api.capabilities import sampling_request_bytes

        prompt = pytrio.ModelInput.from_ints([1, 2, 3])
        params = pytrio.SamplingParams(max_tokens=8)
        size = sampling_request_bytes(prompt, params, 1)
        with self.assertRaisesRegex(ValueError, "contains 2 prompts and 2 candidates"):
            validate_sampling_batch(
                [(prompt, params, 1), (prompt, params, 1)],
                max_request_bytes=size,
            )

    def test_sampling_summary_and_partition_use_aggregate_wire_bytes(self):
        from triotune.api.capabilities import (
            partition_sampling_requests,
            summarize_sampling_requests,
            sampling_request_bytes,
        )

        prompt = pytrio.ModelInput.from_ints([1, 2, 3])
        params = pytrio.SamplingParams(max_tokens=8)
        size = sampling_request_bytes(prompt, params, 1)
        requests = [(prompt, params, 1), (prompt, params, 2)]
        summary = summarize_sampling_requests(requests)
        self.assertEqual((summary.prompt_count, summary.candidate_count), (2, 3))
        self.assertEqual(summary.request_bytes, 2 * size)
        groups = partition_sampling_requests(requests, max_request_bytes=size)
        self.assertEqual([len(group) for group in groups], [1, 1])

    def test_unknown_wire_size_remains_fail_open(self):
        from triotune.api.capabilities import summarize_sampling_requests

        summary = summarize_sampling_requests([(object(), object(), 1)])
        self.assertEqual(summary.prompt_count, 1)
        self.assertIsNone(summary.request_bytes)

    def test_training_data_checks_each_sample_against_model_sequence_limit(self):
        class Service:
            def get_server_capabilities(self):
                return {"supported_models": [{
                    "model_name": "train-model",
                    "training": {"available": True, "max_seq_len": 4},
                }]}

        class Client:
            pass

        import asyncio
        from pytrio import Datum

        service, client = Service(), Client()
        bind_client(client, service, "train-model", "training")
        datum = Datum(
            model_input=pytrio.ModelInput.from_ints([1, 2, 3, 4, 5]),
            loss_fn_inputs={"target_tokens": {"data": [1, 2, 3, 4, 5], "dtype": "int64"}},
        )
        asyncio.run(_check_oversized_training(client, datum))

    def test_async_training_preflight_uses_async_only_capability_endpoint(self):
        class Service:
            async def get_server_capabilities_async(self):
                return {"supported_models": [{
                    "model_name": "async-train-model",
                    "training": {"available": True, "max_seq_len": 2},
                }]}

        class Client:
            submitted = False

            async def forward_backward_async(self, data):
                self.submitted = True

        from pytrio import Datum
        from triotune.api.client_api import call_async

        service, client = Service(), Client()
        bind_client(client, service, "async-train-model", "training")
        datum = Datum(
            model_input=pytrio.ModelInput.from_ints([1, 2, 3]),
            loss_fn_inputs={"target_tokens": {"data": [1, 2, 3], "dtype": "int64"}},
        )

        async def run():
            with self.assertRaisesRegex(ValueError, "max_seq_len 2"):
                await call_async(client, "forward_backward", [datum])

        import asyncio
        asyncio.run(run())
        self.assertFalse(client.submitted)

    def test_sync_sampler_applies_live_context_budget_adjustment(self):
        class Service:
            def get_server_capabilities(self):
                return {"supported_models": [{
                    "model_name": "sync-model",
                    "max_context_length": 8,
                    "sampling": {"available": True},
                }]}

        class Sampler:
            def sample(self, *, prompt, num_samples, sampling_params):
                return sampling_params.max_tokens

        from triotune.api.client_api import call

        service, sampler = Service(), Sampler()
        bind_client(sampler, service, "sync-model", "sampling")
        params = pytrio.SamplingParams(max_tokens=8)
        result = call(
            sampler,
            "sample",
            prompt=pytrio.ModelInput.from_ints([1, 2, 3]),
            num_samples=1,
            sampling_params=params,
        )
        self.assertEqual(result, 5)
        self.assertEqual(params.max_tokens, 5)

    def test_static_and_live_context_budgets_reject_only_known_models(self):
        with self.assertRaisesRegex(ValueError, "exceeds the known 65536-token context"):
            validate_config_context_budget("Qwen/Qwen4-35B-A3B", 65537, name="max_tokens")
        validate_config_context_budget("custom/model", 999999, name="max_tokens")
        capability = normalize_capabilities({"supported_models": [{
            "model_name": "m", "max_context_length": 100,
        }]}).model("m")

        class Config:
            task_type = "text"
            sampling = type("Sampling", (), {"max_tokens": 101})()

        with self.assertRaisesRegex(ValueError, "sampling.max_tokens=101"):
            validate_policy_config_capability(Config(), capability)

        with self.assertRaisesRegex(ValueError, "data.max_length=65537"):
            SFTConfig(
                model=ModelConfig(name="Qwen/Qwen4-35B-A3B"),
                data=SFTDataConfig(max_length=65537),
            )
        with self.assertRaisesRegex(ValueError, "rollout.max_tokens=65537"):
            PPOConfig(
                model=ModelConfig(name="Qwen/Qwen4-35B-A3B"),
                rollout=PPORolloutConfig(max_tokens=65537),
            )

    def test_live_training_context_checks_are_independent_of_rank(self):
        config = type("Config", (), {
            "data": type("Data", (), {"max_length": 20})(),
            "rollout": type("Rollout", (), {"max_tokens": 5})(),
        })()
        capability = normalize_capabilities({"supported_models": [{
            "model_name": "m",
            "max_context_length": 16,
            "training": {"available": True},
        }]}).model("m")
        with self.assertRaisesRegex(ValueError, "data.max_length=20"):
            validate_trainer_config_capability(config, capability, "m")

        capability = normalize_capabilities({"supported_models": [{
            "model_name": "m",
            "max_context_length": 64,
            "training": {"available": True, "max_seq_len": 16},
        }]}).model("m")
        with self.assertRaisesRegex(ValueError, "16-token training sequence limit"):
            validate_trainer_config_capability(config, capability, "m")

    def test_checkpoint_factory_checks_live_context_when_rank_is_omitted(self):
        from types import SimpleNamespace
        from triotune.utils.checkpoint import TrainingCheckpoint

        class Service:
            created = False

            def get_server_capabilities(self):
                return {"supported_models": [{
                    "model_name": "m",
                    "max_context_length": 8,
                    "training": {"available": True},
                }]}

            def create_lora_training_client(self, **kwargs):
                self.created = True
                return object()

        class Checkpoint:
            config = SimpleNamespace(
                data=SimpleNamespace(max_length=9),
                rollout=SimpleNamespace(max_tokens=2),
            )

            @staticmethod
            def _client_request(component, kwargs):
                return "create_lora_training_client", kwargs

            @staticmethod
            def _check_sampler_factory(service, method):
                return None

        service = Service()
        with self.assertRaisesRegex(ValueError, "data.max_length=9"):
            TrainingCheckpoint.create_client(
                Checkpoint(), service, base_model="m"
            )
        self.assertFalse(service.created)

    def test_remote_capacity_classifier_uses_status_and_sdk_error_codes(self):
        from pytrio import PyTrioError

        throttled = PyTrioError("Request rejected", code="RESOURCE_EXHAUSTED", status_code=429)
        self.assertEqual(
            classify_remote_error(throttled),
            {"category": "service_capacity", "retryable": True, "action": "retry_with_backoff"},
        )
        unrelated = PyTrioError("Invalid argument", code="invalid_argument", status_code=400)
        self.assertIsNone(classify_remote_error(unrelated))

    def test_remote_capacity_error_gets_retry_diagnostic(self):
        from pytrio import PyTrioError
        from triotune.api.capabilities import annotate_remote_error

        error = annotate_remote_error(PyTrioError(
            "Too many active runs", code="service.capacity.exhausted", status_code=429,
            details={"workspace": "test"},
        ))
        self.assertTrue(error.triotune_retryable)
        self.assertTrue(error.retryable)
        self.assertEqual(error.triotune_category, "service_capacity")
        self.assertEqual(error.details["triotune"]["action"], "retry_with_backoff")

    def test_capacity_error_from_delayed_future_resolution_is_annotated(self):
        from pytrio import PyTrioError
        from triotune.api.client_api import wait_async

        class Future:
            def __await__(self):
                async def fail():
                    raise PyTrioError(
                        "Rate limit exceeded", code="rate_limited", status_code=429
                    )
                return fail().__await__()

        async def run():
            with self.assertRaises(PyTrioError) as raised:
                await wait_async(Future())
            self.assertTrue(raised.exception.triotune_retryable)
            self.assertEqual(raised.exception.triotune_category, "service_capacity")

        import asyncio
        asyncio.run(run())


async def _check_oversized_training(client, datum):
    with unittest.TestCase().assertRaisesRegex(ValueError, "exceeding model 'train-model' max_seq_len 4"):
        from triotune.api.capabilities import validate_client_request

        await validate_client_request(client, "forward_backward", ([datum],), {})


class ServiceWithoutQuery:
    pass


if __name__ == "__main__":
    unittest.main()
