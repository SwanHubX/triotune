"""Verify algorithm help, early validation and CLI-to-trainer dispatch."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import yaml

from tests.test_policy_cli import invoke
from triotune.api.cli_args import DPOConfig, OPDConfig, OPSDConfig


class TrainDispatchTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name, "rows.jsonl")

    def write_row(self, **row):
        self.path.write_text(json.dumps(row) + "\n", encoding="utf-8")
        return str(self.path)

    def test_training_output_paths_use_file_base_and_cli_override(self):
        self.path.write_text("model: {name: base}\noutput: {output_dir: runs}\n", encoding="utf-8")
        for command, options in (
            ("rl", ("--reward", "grpo_demo_reward:make_reward")),
            ("agent", ("--workflow", "examples.agent.calculator.agent:calculator_workflow")),
        ):
            with self.subTest(command=command), patch("pytrio.ServiceClient") as service:
                args = (command, "train", "--config", str(self.path), "--print-config", *options)
                status, output, error = invoke(*args)
                self.assertEqual(status, 0, error)
                self.assertEqual(yaml.safe_load(output)["output"]["output_dir"], str(self.path.parent / "runs"))
                status, output, error = invoke(*args, "--output-dir", "override")
                self.assertEqual(status, 0, error)
                effective = yaml.safe_load(output)["output"]
                self.assertEqual(effective["output_dir"], str(Path("override").resolve()))
                status, output, error = invoke(*args, "--set", "output.output_dir=set-override")
                self.assertEqual(status, 0, error)
                effective = yaml.safe_load(output)["output"]
                self.assertEqual(effective["output_dir"], str(Path("set-override").resolve()))
                service.assert_not_called()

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

    def test_opsd_dispatches_problem_solution_data_to_opsd_trainer(self):
        with patch("triotune.cli.rl.OPSDTrainer") as trainer:
            trainer.return_value.train_async = AsyncMock()
            status, _, error = invoke(
                "rl", "train", "--algorithm", "opsd", "--base-model", "base",
                "--train-dataset", self.write_row(problem="solve", solution="answer"),
            )
        self.assertEqual(status, 0, error)
        self.assertIsInstance(trainer.call_args.kwargs["args"], OPSDConfig)
        self.assertEqual(trainer.call_args.kwargs["args"].problem_key, "problem")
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
            status, _, error = invoke(
                *options, "--train-dataset", self.write_row(prompt="hi"),
                "--sampler-enabled", "true", "--sampler-save-steps", "0",
            )
            self.assertEqual(status, 0, error)
            config = trainer.call_args.kwargs["args"]
            self.assertIsInstance(config, OPDConfig)
            self.assertTrue(config.checkpoint.sampler.enabled)
            self.assertEqual(config.checkpoint.sampler.save_every, 0)
            self.assertTrue(trainer.call_args.kwargs["defer_checkpoint_loop_binding"])
            loop.return_value.train.assert_awaited_once()

    def test_sampler_options_preserve_and_override_settings(self):
        self.path.write_text(
            "model: {name: base}\ncheckpoint: {sampler: {enabled: false, save_every: 5}}\n",
            encoding="utf-8",
        )
        for command, options in (
            ("rl", ("--reward", "grpo_demo_reward:make_reward")),
            ("agent", ("--workflow", "examples.agent.calculator.agent:calculator_workflow")),
        ):
            with self.subTest(command=command):
                args = (command, "train", "--config", str(self.path), "--print-config", *options)
                status, output, error = invoke(*args)
                self.assertEqual(status, 0, error)
                sampler = yaml.safe_load(output)["checkpoint"]["sampler"]
                self.assertFalse(sampler["enabled"])
                self.assertEqual(sampler["save_every"], 5)

                status, output, error = invoke(
                    *args, "--set", "checkpoint.sampler.save_every=3",
                    "--sampler-enabled", "true", "--sampler-save-steps", "0",
                )
                self.assertEqual(status, 0, error)
                sampler = yaml.safe_load(output)["checkpoint"]["sampler"]
                self.assertTrue(sampler["enabled"])
                self.assertEqual(sampler["save_every"], 0)

                status, _, error = invoke(*args, "--sampler-save-steps", "-1")
                self.assertEqual(status, 1)
                self.assertIn("checkpoint.sampler.save_every", error)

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
