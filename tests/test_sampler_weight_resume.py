"""Sampler-weight initialization uses PyTRIO's weights-only factory."""

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from triotune.api import CheckpointConfig, PPOConfig, SFTConfig
from triotune.trainer import SFTTrainer
from triotune.utils.checkpoint import TrainingCheckpoint, training_checkpoint_uri


class SamplerWeightConfigurationTests(unittest.TestCase):
    def test_sampler_uri_is_validated_and_cannot_mix_with_manifest_resume(self):
        with patch("triotune.api.cli_args.version", return_value="0.2.12"):
            self.assertEqual(
                CheckpointConfig(weights_from="trio://sampler/step-1").weights_from,
                "trio://sampler/step-1",
            )
        for value in ("weights/step-1", "trio://"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                CheckpointConfig(weights_from=value)
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            CheckpointConfig(
                resume_from="state.json",
                weights_from="trio://sampler/step-1",
            )

    def test_sampler_uri_requires_pytrio_012_before_client_setup(self):
        for installed in ("0.2.9", "0.2.10", "0.2.11", "0.2.12rc1"):
            with (
                self.subTest(installed=installed),
                patch("triotune.api.cli_args.version", return_value=installed),
                self.assertRaisesRegex(ValueError, "requires PyTRIO >=0.2.12"),
            ):
                CheckpointConfig(weights_from="trio://sampler/step-1")

    def test_sampler_uri_version_guard_does_not_affect_train_resume_or_defaults(self):
        with patch("triotune.api.cli_args.version", return_value="0.2.11"):
            self.assertIsNone(CheckpointConfig().weights_from)
            self.assertEqual(
                CheckpointConfig(
                    resume_from="trio://run/weights/sft-step-00000002"
                ).resume_from,
                "trio://run/weights/sft-step-00000002",
            )

    def test_mutating_weights_from_after_config_creation_is_still_guarded(self):
        config = SFTConfig(
            model={"name": "policy", "lora_rank": 8},
            training={"max_steps": 1, "batch_size": 1},
        )
        config.checkpoint.weights_from = "trio://sampler/step-1"
        with (
            patch("triotune.api.cli_args.version", return_value="0.2.11"),
            self.assertRaisesRegex(ValueError, "requires PyTRIO >=0.2.12"),
        ):
            TrainingCheckpoint(
                config,
                "sft",
                [{"input_ids": [1], "labels": [1]}],
                None,
                identity={"model": "policy", "lora_rank": 8},
            )

    def test_train_checkpoint_uri_exposes_algorithm_and_step(self):
        self.assertEqual(
            training_checkpoint_uri(
                "trio://run/weights/ppo-step-00000020"
            ),
            ("ppo", 20),
        )
        with self.assertRaisesRegex(ValueError, "Train checkpoint"):
            training_checkpoint_uri(
                "trio://run/sampler_weights/ppo-sampler-step-00000020"
            )


class TrainCheckpointResumeTests(unittest.TestCase):
    def test_sft_restores_remote_optimizer_step_and_dataset_cursor(self):
        uri = "trio://run/weights/sft-step-00000002"
        service = Mock()
        client = Mock()
        client.get_tokenizer.return_value = object()
        service.create_training_client_from_state_with_optimizer.return_value = client
        rows = [
            {"input_ids": [index], "labels": [index]}
            for index in range(4)
        ]

        with patch("triotune.trainer.sft_trainer.trio.ServiceClient", return_value=service):
            trainer = SFTTrainer(
                args=SFTConfig(
                    model={"name": "policy", "lora_rank": 8},
                    training={"max_steps": 4, "batch_size": 1},
                    checkpoint={"resume_from": uri},
                ),
                train_dataset=rows,
            )

        service.create_training_client_from_state_with_optimizer.assert_called_once_with(
            path=uri
        )
        self.assertEqual(trainer.state.global_step, 2)
        self.assertEqual(trainer.state.optimizer_steps, 2)
        self.assertEqual(trainer.state.data_cursor, 2)
        self.assertEqual(trainer.state.checkpoint_path, uri)

    def test_remote_ppo_resume_rejects_dynamic_sampling_before_client_creation(self):
        uri = "trio://run/weights/ppo-step-00000002"
        config = PPOConfig.for_algorithm(
            "grpo",
            model={"name": "policy", "lora_rank": 8},
            training={"max_steps": 4, "batch_size": 1},
            actor={"dynamic_sampling": True},
            checkpoint={"resume_from": uri},
        )
        with self.assertRaisesRegex(ValueError, "dynamic sampling"):
            TrainingCheckpoint(
                config,
                "ppo",
                [{"messages": "prompt"}],
                None,
                identity={"model": "policy", "lora_rank": 8},
            )


class SamplerWeightClientTests(unittest.TestCase):
    @patch("triotune.api.cli_args.version", return_value="0.2.13.dev0")
    @patch("triotune.utils.checkpoint.version", return_value="0.2.13.dev0")
    def test_missing_sampler_factory_reports_feature_and_version(self, _sdk_version, _config_version):
        config = SFTConfig(checkpoint={"weights_from": "trio://sampler/example"})
        manager = TrainingCheckpoint(config, "sft", [{"id": 0}], None, identity={})
        for asynchronous in (False, True):
            with self.subTest(asynchronous=asynchronous):
                with self.assertRaisesRegex(
                    RuntimeError,
                    r"checkpoint\.weights_from.*create_training_client_from_state.*0\.2\.13\.dev0",
                ):
                    if asynchronous:
                        asyncio.run(manager.create_client_async(SimpleNamespace()))
                    else:
                        manager.create_client(SimpleNamespace())

    @patch("triotune.api.cli_args.version", return_value="0.2.12")
    def test_run_metadata_on_sync_and_async_creation(self, _version):
        run = {"display_name": "new run", "description": "run details"}
        for key, method, uri in (
            (None, "create_lora_training_client", None),
            ("weights_from", "create_training_client_from_state", "trio://sampler/example"),
            ("resume_from", "create_training_client_from_state_with_optimizer",
             "trio://run/weights/sft-trainer-step-00000001"),
        ):
            with self.subTest(method=method):
                config = SFTConfig(
                    checkpoint={key: uri} if key else {},
                    pytrio={"training_run": run, "service_session": {"display_name": "session"}},
                )
                manager = TrainingCheckpoint(config, "sft", [{"id": 0}], None, identity={})
                sync, asynchronous = Mock(return_value=object()), AsyncMock(return_value=object())
                service = SimpleNamespace(**{method: sync, method + "_async": asynchronous})
                manager.create_client(service, base_model="model")
                asyncio.run(manager.create_client_async(service, base_model="model"))
                expected = {"path": uri} if uri else {"base_model": "model"}
                sync.assert_called_once_with(**expected, **run)
                asynchronous.assert_awaited_once_with(**expected, **run)

    def test_sft_initializes_from_sampler_weights_without_optimizer_restore(self):
        uri = "trio://sampler/sft-step-00000020"
        service = Mock()
        client = Mock()
        client.get_tokenizer.return_value = object()
        service.create_training_client_from_state.return_value = client

        with (
            patch("triotune.api.cli_args.version", return_value="0.2.12"),
            patch("triotune.trainer.sft_trainer.trio.ServiceClient", return_value=service),
        ):
            trainer = SFTTrainer(
                args=SFTConfig(
                    model={"name": "policy", "lora_rank": 8},
                    training={"max_steps": 1, "batch_size": 1},
                    checkpoint={"weights_from": uri},
                ),
                train_dataset=[{"input_ids": [1], "labels": [1]}],
            )

        service.create_training_client_from_state.assert_called_once_with(path=uri)
        service.create_training_client_from_state_with_optimizer.assert_not_called()
        self.assertEqual(trainer.state.global_step, 0)
        self.assertEqual(trainer.state.optimizer_steps, 0)

    def test_async_factory_uses_weights_only_path(self):
        uri = "trio://sampler/ppo-step-00000020"
        with patch("triotune.api.cli_args.version", return_value="0.2.12"):
            config = SFTConfig(
                model={"name": "policy", "lora_rank": 8},
                training={"max_steps": 1, "batch_size": 1},
                checkpoint={"weights_from": uri},
            )
        service = SimpleNamespace(
            create_training_client_from_state_async=AsyncMock(return_value=object())
        )
        with patch("triotune.api.cli_args.version", return_value="0.2.12"):
            manager = TrainingCheckpoint(
                config,
                "sft",
                [{"input_ids": [1], "labels": [1]}],
                None,
                identity={"model": "policy", "lora_rank": 8},
            )

        asyncio.run(
            manager.create_client_async(
                service,
                base_model="policy",
                rank=8,
                seed=0,
            )
        )

        service.create_training_client_from_state_async.assert_awaited_once_with(
            path=uri
        )


if __name__ == "__main__":
    unittest.main()
