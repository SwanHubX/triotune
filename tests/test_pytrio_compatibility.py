"""Public SDK surface required by every supported PyTRIO release."""

import inspect
import unittest
from importlib.metadata import PackageNotFoundError, version
from unittest.mock import patch

from packaging.version import Version

from triotune.api import CheckpointConfig, SFTConfig
from triotune.utils.checkpoint import TrainingCheckpoint

import pytrio


def accepts_keywords(function, names):
    parameters = inspect.signature(function).parameters
    if any(item.kind is inspect.Parameter.VAR_KEYWORD for item in parameters.values()):
        return True
    return all(
        name in parameters and parameters[name].kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
        for name in names
    )


class PyTrioCompatibilityTests(unittest.TestCase):
    def test_revalidate_mutated_metadata_before_client_creation(self):
        supported = Version(version("pytrio")) >= Version("0.2.12")
        for key in ("service_session", "training_run", "train_checkpoint", "sampler_weights", "legacy"):
            with self.subTest(resource=key):
                config = SFTConfig()
                target = config.checkpoint if key == "legacy" else getattr(config.pytrio, key)
                target.description = "added after construction"
                if supported:
                    TrainingCheckpoint(config, "sft", None, None, identity={})
                else:
                    with self.assertRaisesRegex(ValueError, "requires PyTRIO"):
                        TrainingCheckpoint(config, "sft", None, None, identity={})

    def test_opt_in_resource_metadata(self):
        self.assertEqual(SFTConfig().session_kwargs(), {})
        metadata = {"display_name": "session", "description": "test"}
        if Version(version("pytrio")) < Version("0.2.12"):
            with self.assertRaisesRegex(ValueError, "requires PyTRIO"):
                SFTConfig(pytrio={"service_session": metadata})
            return
        self.assertEqual(SFTConfig(pytrio={"service_session": metadata}).session_kwargs(), metadata)
        self.assertTrue(accepts_keywords(pytrio.ServiceClient, metadata))
        for owner, methods in (
            (pytrio.ServiceClient, ("create_lora_training_client", "create_training_client_from_state",
                                    "create_training_client_from_state_with_optimizer")),
            (pytrio.TrainingClient, ("save_state", "save_weights_for_sampler")),
        ):
            for method in methods:
                for suffix in ("", "_async"):
                    self.assertTrue(
                        accepts_keywords(getattr(owner, method + suffix), metadata),
                        method + suffix,
                    )

    def test_version_gate_for_metadata_and_sampler_weights(self):
        cases = {
            "0.2.9": False,
            "0.2.12.dev1": False,
            "0.2.12rc1": False,
            "0.2.12": True,
            "0.2.12.post1": True,
            "0.2.12+internal.1": True,
            "0.2.13.dev0": True,
            "0.2.13a1": True,
            "0.3.0rc1": True,
            "1.0.dev42": True,
        }
        for installed, supported in cases.items():
            for feature, construct in (
                ("pytrio resource metadata", lambda: SFTConfig(
                    pytrio={"service_session": {"display_name": "test"}}
                )),
                ("checkpoint.weights_from", lambda: CheckpointConfig(
                    weights_from="trio://run/sampler_weights/example"
                )),
            ):
                with self.subTest(installed=installed, feature=feature):
                    with patch("triotune.api.cli_args.version", return_value=installed):
                        if supported:
                            construct()
                        else:
                            with self.assertRaises(ValueError) as caught:
                                construct()
                            self.assertIn(feature, str(caught.exception))
                            self.assertIn(installed, str(caught.exception))
                            self.assertIn(">=0.2.12", str(caught.exception))

    def test_missing_and_invalid_versions_have_distinct_diagnostics(self):
        for outcome, expected in (
            (PackageNotFoundError("pytrio"), "metadata was not found"),
            ("not-a-version", "version 'not-a-version' is invalid"),
        ):
            with self.subTest(outcome=outcome):
                with patch("triotune.api.cli_args.version") as lookup:
                    if isinstance(outcome, Exception):
                        lookup.side_effect = outcome
                    else:
                        lookup.return_value = outcome
                    with self.assertRaises(ValueError) as caught:
                        CheckpointConfig(weights_from="trio://run/sampler_weights/example")
                    self.assertIn("checkpoint.weights_from", str(caught.exception))
                    self.assertIn(">=0.2.12", str(caught.exception))
                    self.assertIn(expected, str(caught.exception))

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

    def test_checkpoint_factory_and_save_arguments(self):
        for owner, method, keyword in (
            (pytrio.ServiceClient, "create_lora_training_client", "base_model"),
            (pytrio.ServiceClient, "create_training_client_from_state", "path"),
            (pytrio.ServiceClient, "create_training_client_from_state_with_optimizer", "path"),
            (pytrio.TrainingClient, "save_state", "name"),
            (pytrio.TrainingClient, "save_weights_for_sampler", "name"),
        ):
            for suffix in ("", "_async"):
                with self.subTest(method=method + suffix):
                    self.assertTrue(
                        accepts_keywords(getattr(owner, method + suffix), (keyword,)),
                        method + suffix,
                    )


if __name__ == "__main__":
    unittest.main()
