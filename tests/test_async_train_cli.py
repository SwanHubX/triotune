"""Test command routing without real PyTRIO clients or external workflows."""

import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import yaml
from checkpoint_test_support import Service

from triotune.cli.main import main

EXAMPLE = (
    Path(__file__).resolve().parents[1] / "examples/agent/calculator/async_cli.yaml"
)


def reward_factory():
    return lambda **kwargs: 1.0


class AsyncTrainCLITests(unittest.TestCase):
    def invoke(self, *args):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            result = main(args)
        return result, stdout.getvalue(), stderr.getvalue()

    def test_agent_print_config_without_workflow_or_client(self):
        with (
            patch("triotune.cli.agent.import_factory") as factory,
            patch("pytrio.ServiceClient") as service,
        ):
            code, output, error = self.invoke(
                "agent", "train", "--config", str(EXAMPLE), "--print-config"
            )
            self.assertEqual(code, 0, error)
            config = yaml.safe_load(output)
            self.assertEqual(
                config["rollout_schedule"],
                {
                    "mode": "async",
                    "prefetch_capacity": 1,
                    "max_policy_staleness": 1,
                    "scheduler_version": 1,
                },
            )
            code, output, error = self.invoke(
                "agent",
                "train",
                "--config",
                str(EXAMPLE),
                "--print-config",
                "--set",
                "agent.max_policy_staleness=2",
                "--set",
                "agent.async_rollouts=false",
            )
            self.assertEqual(code, 0, error)
            config = yaml.safe_load(output)
            self.assertEqual(config["rollout_schedule"]["mode"], "sync")
            self.assertEqual(config["agent"]["max_policy_staleness"], 2)
            service.assert_not_called()
            factory.assert_not_called()

    def test_reject_wrong_routes_or_algorithm_before_creating_client(self):
        for command, options, expected_status in (
            ("agent", ["--set", "rollout.async_rollouts=true"], 1),
            ("agent", ["--algorithm", "opd", "--async-rollouts"], 2),
            ("rl", ["--set", "agent.async_rollouts=true"], 1),
            ("rl", ["--algorithm", "dpo", "--async-rollouts"], 2),
        ):
            with (
                self.subTest(command=command, options=options),
                patch("pytrio.ServiceClient") as service,
            ):
                code, _, error = self.invoke(
                    command, "train", "--base-model", "fake", *options, "--print-config"
                )
                self.assertEqual(code, expected_status)
                self.assertIn("error", error)
                service.assert_not_called()

    def test_rl_print_config_preserves_single_slot_budget(self):
        argv = [
            "rl",
            "train",
            "--base-model",
            "fake",
            "--set",
            "reward.factory=test_async_train_cli:reward_factory",
            "--print-config",
        ]
        code, config, error = self.invoke(*argv, "--async-rollouts")
        self.assertEqual(code, 0, error)
        self.assertEqual(
            yaml.safe_load(config)["rollout_schedule"]["max_policy_staleness"], 1
        )
        code, _, error = self.invoke(
            *argv, "--async-rollouts", "--set", "rollout.rollout_prefetch_capacity=2"
        )
        self.assertEqual(code, 1)
        self.assertIn("rollout_prefetch_capacity=1", error)

    def test_agent_cli_pauses_and_resumes_with_saved_schedule(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("pytrio.ServiceClient", return_value=Service(agent=True)),
        ):
            argv = [
                "agent",
                "train",
                "--config",
                str(EXAMPLE),
                "--state-dir",
                directory,
                "--set",
                "output.enabled=false",
            ]
            code, _, error = self.invoke(*argv, "--stop-after-step", "1")
            self.assertEqual(code, 0, error)
            manifests = sorted(
                Path(directory).glob("v*/ppo-step-00000001.json")
            )
            self.assertEqual(len(manifests), 1)
            manifest = manifests[0]
            self.assertTrue(manifest.is_file())
            saved = yaml.safe_load(EXAMPLE.read_text())
            saved["agent"].pop("async_rollouts")
            saved["data"]["train_dataset"] = str(EXAMPLE.with_name("async_tasks.jsonl"))
            recipe = Path(directory) / "resume.yaml"
            recipe.write_text(yaml.safe_dump(saved))
            resumed = [
                "agent",
                "train",
                "--config",
                str(recipe),
                "--resume-from",
                str(manifest),
                "--state-dir",
                directory,
                "--set",
                "output.enabled=false",
            ]
            code, output, error = self.invoke(*resumed, "--print-config")
            self.assertEqual(code, 0, error)
            self.assertEqual(
                yaml.safe_load(output)["rollout_schedule"]["mode"], "async"
            )
            code, _, error = self.invoke(
                *resumed, "--set", "agent.async_rollouts=false"
            )
            self.assertEqual(code, 1)
            self.assertIn("schedule does not match", error)
            code, _, error = self.invoke(*resumed)
            self.assertEqual(code, 0, error)
            self.assertEqual(
                len(list(Path(directory).glob("v*/ppo-step-00000003.json"))), 1
            )
