"""Contracts for truthful, side-effect-free run lifecycle summaries."""

import asyncio
import io
import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from triotune.agentrl import AgentConfig
from triotune.api import ModelConfig, PPOConfig, SFTConfig
from triotune.trainer.sft.state import SFTState
from triotune.utils.artifacts import RunArtifacts
from triotune.utils.lifecycle import FirstUpdateStatus, RunReporter, first_update_step, launch_command


class _StreamingRows:
    """One-shot iterable that records accidental preview consumption."""

    def __init__(self) -> None:
        self.iterations = 0

    def __iter__(self):
        self.iterations += 1
        yield {"text": "private example"}


class RunLifecycleTests(unittest.TestCase):
    def test_reporter_writes_start_step_and_success_to_train_log(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = SFTConfig(
                model=ModelConfig("example/model", 8),
                training={"max_steps": 2},
                output={"output_dir": str(Path(directory) / "run")},
            )
            artifacts = RunArtifacts(
                "sft",
                config,
                model="example/model",
                lora_rank=8,
                train_dataset=[],
                eval_dataset=None,
                metadata={
                    "image_validation": {
                        "actor": {
                            "server": "unknown",
                            "processor": "available_local",
                            "template": "unverified",
                            "status": "unverified",
                        }
                    }
                },
            )
            paths = artifacts.start()
            reporter = RunReporter(
                "sft",
                config,
                model="example/model",
                lora_rank=8,
                train_dataset=[],
                eval_dataset=None,
                stream=io.StringIO(),
                artifacts=artifacts,
            )

            reporter.start()
            reporter.log_step(
                step=1,
                total=2,
                metrics={
                    "train/loss": 0.5,
                    "usage/train_tokens": 42,
                    "prompt": "private",
                },
                terminal=True,
            )
            artifacts.finish(SFTState(global_step=1, optimizer_steps=1))
            reporter.complete(SFTState(global_step=1, optimizer_steps=1))

            log = paths.train_log.read_text(encoding="utf-8")
            self.assertIn("INFO run started algorithm=sft", log)
            self.assertIn(
                "STEP loss=0.5000 step=1 step_tokens=42 total=2", log
            )
            self.assertIn("INFO status=success", log)
            self.assertIn("image_input_validation: unverified", reporter.stream.getvalue())
            self.assertIn('"image_validation"', paths.run.read_text(encoding="utf-8"))
            result = json.loads(paths.result.read_text(encoding="utf-8"))
            self.assertEqual(result["image_validation"]["actor"]["status"], "unverified")
            self.assertNotIn("private", log)
            self.assertIn(
                "step 1/2 {'loss': 0.5000, 'step_tokens': 42}",
                reporter.stream.getvalue(),
            )

    def test_launch_command_redacts_split_and_joined_secrets(self) -> None:
        argv = [
            "examples/train.py",
            "--api-key",
            "private key",
            "--token=second-secret",
            "--max-tokens",
            "512",
            "--config",
            "path with spaces/config.yaml",
        ]
        with patch("sys.argv", argv), patch("sys.executable", "/usr/bin/python"):
            command = launch_command()

        self.assertIn("/usr/bin/python examples/train.py", command)
        self.assertIn("--api-key '<redacted>'", command)
        self.assertIn("--token=<redacted>", command)
        self.assertNotIn("private key", command)
        self.assertNotIn("second-secret", command)
        self.assertIn("--max-tokens 512", command)
        self.assertIn("'path with spaces/config.yaml'", command)

    def test_notebook_and_test_runner_commands_are_python_api(self) -> None:
        for entry in ("pytest", "python -m unittest", "ipykernel_launcher.py", ""):
            with self.subTest(entry=entry), patch("sys.argv", [entry]):
                self.assertEqual(launch_command(), "python-api")

    def test_sft_reports_only_owned_config_dataset_and_artifact_facts(self) -> None:
        stream = io.StringIO()
        config = SFTConfig(
            model=ModelConfig("example/model", 16),
            train_dataset={"path": "data/train.jsonl"},
            valid_dataset={"path": "data/valid.jsonl"},
            training={"batch_size": 2, "max_steps": 10, "seed": 42},
            checkpoint={
                "save_every": 5,
                "state_dir": "output/state",
                "sampler": {"enabled": True, "save_every": 5},
            },
            evaluation={"steps": 5},
        )
        reporter = RunReporter(
            "sft",
            config,
            model="example/model",
            lora_rank=16,
            train_dataset=[{"text": "a"}, {"text": "b"}],
            eval_dataset=[{"text": "c"}],
            stream=stream,
        )
        reporter.start(metrics_path="output/logs/metrics-run.jsonl")
        reporter.complete(
            SFTState(
                global_step=10,
                optimizer_steps=10,
                checkpoint_path="trio://actor/10",
                checkpoint_manifest_path="output/state/sft-step-10.json",
                sampler_checkpoint_path="trio://sampler/10",
            ),
            metrics_path="output/logs/metrics-run.jsonl",
            sampler_step=10,
        )

        output = stream.getvalue()
        self.assertIn("***** TrioTune SFT run *****", output)
        self.assertIn("status: success", output)
        self.assertIn("adapter: LoRA(rank=16, backend=PyTRIO)", output)
        self.assertIn(
            "train_dataset: loaded (source=data/train.jsonl, rows=2)", output
        )
        self.assertIn("validation: explicit_dataset", output)
        self.assertIn("max_completion_tokens: not_applicable", output)
        self.assertIn("actor_checkpoint: trio://actor/10", output)
        self.assertIn("sampler_checkpoint: trio://sampler/10", output)
        self.assertIn("state_manifest: output/state/sft-step-10.json", output)
        self.assertNotIn("total parameters", output)
        self.assertNotIn("system_prompt", output)

    def test_streaming_dataset_is_not_consumed_for_reporting(self) -> None:
        rows = _StreamingRows()
        stream = io.StringIO()
        config = SFTConfig(model=ModelConfig("example/model", 8))
        reporter = RunReporter(
            "sft",
            config,
            model="example/model",
            lora_rank=8,
            train_dataset=rows,
            eval_dataset=None,
            stream=stream,
        )

        reporter.start()

        self.assertEqual(rows.iterations, 0)
        self.assertIn(
            "train_dataset: loaded (source=iterable, rows=unknown)",
            stream.getvalue(),
        )

    def test_failure_reports_last_step_without_relabeling_checkpoint(self) -> None:
        stream = io.StringIO()
        artifacts = Mock()
        config = SFTConfig(model=ModelConfig("example/model", 8))
        reporter = RunReporter(
            "sft",
            config,
            model="example/model",
            lora_rank=8,
            train_dataset=[],
            eval_dataset=None,
            stream=stream,
            artifacts=artifacts,
        )
        reporter.start()
        reporter.failed(
            RuntimeError("remote\nrequest failed"),
            SFTState(global_step=3, checkpoint_path="trio://previous"),
            metrics_path="metrics.jsonl",
        )

        output = stream.getvalue()
        self.assertIn("RuntimeError: remote request failed", output)
        self.assertIn("last_completed_step: 3", output)
        self.assertIn("last_actor_checkpoint: trio://previous", output)
        self.assertNotIn("[INFO:triotune] actor_checkpoint:", output)
        self.assertNotIn("final checkpoint", output)
        artifacts.log.assert_any_call(
            "ERROR",
            "status=failed",
            error_type="RuntimeError",
        )

    def test_pause_labels_the_manifest_as_a_resume_point(self) -> None:
        stream = io.StringIO()
        config = SFTConfig(
            model=ModelConfig("example/model", 8),
            training={"max_steps": 10},
        )
        reporter = RunReporter(
            "sft",
            config,
            model="example/model",
            lora_rank=8,
            train_dataset=[],
            eval_dataset=None,
            stream=stream,
        )
        reporter.start()
        reporter.complete(
            SFTState(
                global_step=3,
                checkpoint_manifest_path="output/state/sft-step-3.json",
            ),
            paused=True,
        )

        output = stream.getvalue()
        self.assertIn("status: paused", output)
        self.assertIn("global_step: 3/10", output)
        self.assertIn("resume_manifest: output/state/sft-step-3.json", output)
        self.assertNotIn("state_manifest:", output)

    def test_agent_summary_uses_explicit_episode_limits(self) -> None:
        stream = io.StringIO()
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        episodes = Path(directory.name) / "episodes.jsonl"
        episodes.touch()
        config = PPOConfig(model=ModelConfig("example/model", 8))
        agent = AgentConfig(
            limits={
                "max_turns": 4,
                "max_tokens_per_turn": 64,
                "max_generated_tokens": 512,
                "max_context_tokens": 1024,
            },
            max_concurrency=6,
            log_path=str(episodes),
        )
        reporter = RunReporter(
            "agent-ppo-family",
            config,
            model="example/model",
            lora_rank=8,
            train_dataset=[],
            eval_dataset=None,
            agent_config=agent,
            stream=stream,
        )

        reporter.start()

        output = stream.getvalue()
        self.assertIn("agent_mode: enabled", output)
        self.assertIn("max_turns: 4", output)
        self.assertIn("max_generated_tokens: 512", output)
        self.assertIn("rollout_concurrency: 6", output)
        self.assertIn(f"episodes: {episodes}", output)


class FirstUpdateStatusTests(unittest.IsolatedAsyncioTestCase):
    async def test_heartbeat_stops_when_update_completes(self):
        stream = io.StringIO()
        reporter = RunReporter("sft", SFTConfig(), model="model", lora_rank=8,
                               train_dataset=[], eval_dataset=None, stream=stream)
        state = SFTState(global_step=4)
        status = FirstUpdateStatus(reporter, lambda: state.global_step, 4)
        with patch("triotune.utils.lifecycle.FIRST_UPDATE_WAIT_SECONDS", 0.01):
            status.start("Preparing the first batch")
            status.update("Waiting for the first update")
            await asyncio.sleep(0.035)
            self.assertIn("elapsed:", stream.getvalue())
            self.assertIn("Waiting for the first update", stream.getvalue())
            state.global_step = 5
            await asyncio.sleep(0.025)
            output = stream.getvalue()
            await asyncio.sleep(0.025)
            self.assertEqual(stream.getvalue(), output)
            await status.close()
        self.assertTrue(status.task.done())

    async def test_close_cancels_pending_heartbeat(self):
        stream = io.StringIO()
        reporter = RunReporter("sft", SFTConfig(), model="model", lora_rank=8,
                               train_dataset=[], eval_dataset=None, stream=stream)
        status = FirstUpdateStatus(reporter, lambda: 0, 0)
        with patch("triotune.utils.lifecycle.FIRST_UPDATE_WAIT_SECONDS", 0.01):
            status.start("Preparing the first batch")
            await status.close()
            output = stream.getvalue()
            await asyncio.sleep(0.025)
        self.assertEqual(stream.getvalue(), output)
        self.assertTrue(status.task.done())

    async def test_cancelled_direct_update_stops_heartbeat_and_allows_retry(self):
        stream = io.StringIO()
        reporter = RunReporter("sft", SFTConfig(), model="model", lora_rank=8,
                               train_dataset=[], eval_dataset=None, stream=stream)
        entered = asyncio.Event()

        class Trainer:
            _run_reporter = reporter
            _checkpoint = SimpleNamespace(in_train_loop=False)
            _artifacts = SimpleNamespace(run_algorithm=None)

            def __init__(self):
                self.state = SimpleNamespace(global_step=0)

            @first_update_step("Preparing the first update")
            async def step(self):
                entered.set()
                await asyncio.Future()

        trainer = Trainer()
        with patch("triotune.utils.lifecycle.FIRST_UPDATE_WAIT_SECONDS", 0.01):
            task = asyncio.create_task(trainer.step())
            await entered.wait()
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            output = stream.getvalue()
            await asyncio.sleep(0.025)
            self.assertEqual(stream.getvalue(), output)
            self.assertFalse(trainer._first_direct_update_active)
            self.assertFalse(getattr(trainer, "_first_direct_update_reported", False))


class SynchronousFirstUpdateTests(unittest.TestCase):
    def test_blocking_update_reports_wait_and_stops_after_completion(self):
        stream = io.StringIO()
        reporter = RunReporter("dpo", SFTConfig(), model="model", lora_rank=8,
                               train_dataset=[], eval_dataset=None, stream=stream)

        class Trainer:
            _run_reporter = reporter
            _checkpoint = SimpleNamespace(in_train_loop=False)
            _artifacts = SimpleNamespace(run_algorithm=None)

            def __init__(self):
                self.state = SimpleNamespace(global_step=0)

            @first_update_step("Preparing the first DPO training update")
            def step(self):
                time.sleep(0.05)
                self.state.global_step += 1

        trainer = Trainer()
        with patch("triotune.utils.lifecycle.FIRST_UPDATE_WAIT_SECONDS", 0.01):
            trainer.step()
            output = stream.getvalue()
            self.assertIn("elapsed:", output)
            time.sleep(0.03)
            self.assertEqual(stream.getvalue(), output)
            trainer.step()
        self.assertEqual(stream.getvalue(), output)

    def test_failed_update_stops_heartbeat_and_reports_again_on_retry(self):
        stream = io.StringIO()
        reporter = RunReporter("dpo", SFTConfig(), model="model", lora_rank=8,
                               train_dataset=[], eval_dataset=None, stream=stream)

        class Trainer:
            _run_reporter = reporter
            _checkpoint = SimpleNamespace(in_train_loop=False)
            _artifacts = SimpleNamespace(run_algorithm=None)

            def __init__(self):
                self.state = SimpleNamespace(global_step=0)
                self.fail = True

            @first_update_step("Preparing the first DPO training update")
            def step(self):
                if self.fail:
                    raise RuntimeError("update failed")
                self.state.global_step += 1

        trainer = Trainer()
        with patch("triotune.utils.lifecycle.FIRST_UPDATE_WAIT_SECONDS", 0.01):
            with self.assertRaisesRegex(RuntimeError, "update failed"):
                trainer.step()
            output = stream.getvalue()
            time.sleep(0.03)
            self.assertEqual(stream.getvalue(), output)
            trainer.fail = False
            trainer.step()
        self.assertEqual(stream.getvalue().count("first_update:"), 2)


if __name__ == "__main__":
    unittest.main()
