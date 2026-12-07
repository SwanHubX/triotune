"""Public SDK surface required by every supported PyTRIO release."""

import unittest

import pytrio


class PyTrioCompatibilityTests(unittest.TestCase):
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
