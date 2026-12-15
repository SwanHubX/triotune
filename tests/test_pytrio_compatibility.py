"""Public SDK surface required by every supported PyTRIO release."""

import inspect
import unittest
from importlib.metadata import version

from triotune.api import SFTConfig

import pytrio


class PyTrioCompatibilityTests(unittest.TestCase):
    def test_opt_in_resource_metadata(self):
        self.assertEqual(SFTConfig().session_kwargs(), {})
        metadata = {"display_name": "session", "description": "test"}
        if tuple(map(int, version("pytrio").split(".")[:3])) < (0, 2, 12):
            with self.assertRaisesRegex(ValueError, "requires PyTRIO"):
                SFTConfig(pytrio={"service_session": metadata})
            return
        self.assertEqual(SFTConfig(pytrio={"service_session": metadata}).session_kwargs(), metadata)
        for owner, methods in (
            (pytrio.ServiceClient, ("create_lora_training_client", "create_training_client_from_state",
                                    "create_training_client_from_state_with_optimizer")),
            (pytrio.TrainingClient, ("save_state", "save_weights_for_sampler")),
        ):
            for method in methods:
                for suffix in ("", "_async"):
                    parameters = inspect.signature(getattr(owner, method + suffix)).parameters
                    self.assertTrue(metadata.keys() <= parameters.keys(), method + suffix)

    def test_public_value_and_client_types_exist(self) -> None:
        for name in (
            "ServiceClient",
            "TrainingClient",
            "SamplingClient",
            "AdamParams",
            "SamplingParams",
        ):
            self.assertIsNotNone(getattr(pytrio, name, None), name)

    def test_service_client_training_factories(self) -> None:
        for name in (
            "create_lora_training_client",
            "create_lora_training_client_async",
            "create_training_client_from_state",
            "create_training_client_from_state_async",
            "create_training_client_from_state_with_optimizer",
            "create_training_client_from_state_with_optimizer_async",
        ):
            self.assertTrue(callable(getattr(pytrio.ServiceClient, name, None)), name)

    def test_training_client_operations(self) -> None:
        for name in (
            "forward",
            "forward_async",
            "forward_backward",
            "forward_backward_async",
            "optim_step",
            "optim_step_async",
            "save_state",
            "save_state_async",
            "save_weights_for_sampler",
            "save_weights_for_sampler_async",
            "get_tokenizer",
        ):
            self.assertTrue(callable(getattr(pytrio.TrainingClient, name, None)), name)


if __name__ == "__main__":
    unittest.main()
