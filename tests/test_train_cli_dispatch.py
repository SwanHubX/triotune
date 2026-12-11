"""Verify algorithm help, early validation and CLI-to-trainer dispatch."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from test_policy_cli import invoke
from triotune.api.cli_args import DPOConfig, OPDConfig


class TrainDispatchTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name, "rows.jsonl")

    def write_row(self, **row):
        self.path.write_text(json.dumps(row) + "\n", encoding="utf-8")
        return str(self.path)

    def test_dpo_and_opd_dispatch_to_distinct_trainers(self):
        for name, config, options, row in (
            ("dpo", DPOConfig, ("--beta", ".2"), {"prompt": "hi", "chosen": "a", "rejected": "b"}),
            ("opd", OPDConfig, ("--teacher-model", "teacher"), {"prompt": "hi"}),
        ):
            with self.subTest(name=name), patch(f"triotune.cli.rl.{name.upper()}Trainer") as trainer:
                trainer.return_value.train_async = AsyncMock()
                status, _, error = invoke(
                    "rl", "train", "--algorithm", name, "--base-model", "base",
                    "--train-dataset", self.write_row(**row), *options,
                )
                self.assertEqual(status, 0, error)
                self.assertIsInstance(trainer.call_args.kwargs["args"], config)
                trainer.return_value.train_async.assert_awaited_once_with(stop_after_step=None)

    def test_invalid_data_teacher_and_resume_precede_clients(self):
        with patch("pytrio.ServiceClient") as service:
            cases = (
                ("dpo", ("--train-dataset", self.write_row(prompt="hi", chosen="a")), "rejected"),
                ("opd", (), "teacher_model"),
                ("dpo", ("--resume-from", "trio://sampler/example"), "Train checkpoint"),
            )
            for name, args, expected in cases:
                status, _, error = invoke("rl", "train", "--algorithm", name, "--base-model", "base", *args)
                self.assertEqual(status, 1)
                self.assertIn(expected, error)
            service.assert_not_called()

    def test_train_uri_can_be_passed_to_resume_from(self):
        with patch("pytrio.ServiceClient") as service:
            status, output, error = invoke(
                "rl", "train", "--algorithm", "grpo", "--base-model", "base",
                "--resume-from", "trio://run/weights/ppo-step-00000002",
                "--max-steps", "4", "--reward", "tests.test_train_cli_dispatch:fake_reward",
                "--print-config",
            )
        self.assertEqual(status, 0, error)
        self.assertIn("resume_from: trio://run/weights/ppo-step-00000002", output)
        service.assert_not_called()

    def test_agent_opd_is_synchronous_and_has_distinct_dispatch(self):
        options = (
            "agent", "train", "--algorithm", "opd", "--teacher-model", "teacher",
            "--base-model", "base", "--workflow", "examples.agent.calculator.agent:calculator_workflow",
        )
        with patch("pytrio.ServiceClient") as service:
            status, _, error = invoke(*options, "--set", "agent.async_rollouts=true")
            self.assertEqual(status, 1)
            self.assertIn("synchronous", error)
            service.assert_not_called()
        with (
            patch("triotune.cli.agent.OPDTrainer") as trainer,
            patch("triotune.cli.agent.AgentOPDTrainingLoop") as loop,
        ):
            loop.return_value.train = AsyncMock()
            status, _, error = invoke(*options, "--train-dataset", self.write_row(prompt="hi"))
            self.assertEqual(status, 0, error)
            self.assertIsInstance(trainer.call_args.kwargs["args"], OPDConfig)
            self.assertTrue(trainer.call_args.kwargs["defer_checkpoint_loop_binding"])
            loop.return_value.train.assert_awaited_once()

    def test_algorithm_specific_help_and_yaml_selection(self):
        self.path.write_text("algorithm: dpo\nmodel: {name: base}\n")
        status, help_text, error = invoke("rl", "train", "--config", str(self.path), "--help")
        self.assertEqual(status, 0, error)
        self.assertIn("--beta", help_text)
        self.assertNotIn("--async-rollouts", help_text)
        status, output, error = invoke(
            "rl", "train", "--config", str(self.path), "--set", "objective.beta=0.3",
            "--beta", ".2", "--print-config",
        )
        self.assertEqual(status, 0, error)
        self.assertIn("beta: 0.2", output)
