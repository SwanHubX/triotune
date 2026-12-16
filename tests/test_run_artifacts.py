"""Filesystem and state-transition contracts for unified run artifacts."""

import json
import math
import os
import asyncio
import subprocess
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from triotune.agentrl import AgentConfig
from triotune.api import DPOConfig, ModelConfig, OPDConfig, OutputConfig, PPOConfig, SFTConfig
from triotune.trainer import DPOTrainer, OPDTrainer, PPOTrainer, SFTTrainer
from triotune.trainer.sft.state import SFTState
from triotune.utils.artifacts import RunArtifacts


class _StreamingRows:
    def __init__(self) -> None:
        self.iterations = 0

    def __iter__(self):
        self.iterations += 1
        yield {"text": "private"}


class RunArtifactsTests(unittest.TestCase):
    def artifacts(self, root: Path, **config_overrides) -> RunArtifacts:
        output = config_overrides.pop(
            "output", OutputConfig(output_dir=str(root), add_version=False)
        )
        config = SFTConfig(
            model=ModelConfig("example/model", 8),
            output=output,
            **config_overrides,
        )
        return RunArtifacts(
            "sft",
            config,
            model="example/model",
            lora_rank=8,
            train_dataset=[{"text": "a"}],
            eval_dataset=None,
        )

    def test_default_output_is_side_effect_free_and_start_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            cwd = Path(directory)
            root = cwd / "output"
            artifacts = self.artifacts(root, output=OutputConfig())

            with patch("triotune.utils.artifacts.Path.cwd", return_value=cwd):
                self.assertFalse(root.exists())
                first = artifacts.start()
                second = artifacts.start()

            self.assertEqual(first, second)
            self.assertEqual(first.run_dir.parent, root / "sft")
            self.assertTrue(first.config.is_file())
            self.assertTrue(first.run.is_file())
            self.assertTrue(first.artifacts.is_file())
            self.assertFalse(first.result.exists())
            self.assertIsNone(artifacts.config.checkpoint.state_dir)
            self.assertIsNone(artifacts.config.reporting.log_dir)
            self.assertEqual(len(list((root / "sft").iterdir())), 1)

    def test_repeated_training_under_output_dir_allocates_independent_runs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "experiment"
            output = OutputConfig(output_dir=str(root))
            first = self.artifacts(root, output=output).start()
            second = self.artifacts(root, output=output).start()

            self.assertNotEqual(first.run_dir, second.run_dir)
            self.assertEqual(first.run_dir.parent, root)
            self.assertEqual(second.run_dir.parent, root)
            self.assertTrue(first.run_dir.name.startswith("v0-"))
            self.assertTrue(second.run_dir.name.startswith("v1-"))
            self.assertTrue(first.run.is_file())
            self.assertTrue(second.run.is_file())

    def test_output_directory_versions_runs_and_preserves_legacy_files(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory) / "experiment"
            parent.mkdir()
            previous = parent / "run.json"
            previous.write_text('{"run_id": "legacy"}', encoding="utf-8")
            config = SFTConfig(output={"output_dir": str(parent)}, checkpoint={
                "state_dir": str(parent / "state"),
            })

            def start():
                return RunArtifacts("sft", config, model="model", lora_rank=8,
                                    train_dataset=[], eval_dataset=None).start()

            first, second = start(), start()
            self.assertEqual(first.run_dir.parent, parent)
            self.assertTrue(first.run_dir.name.startswith("v0-"))
            self.assertTrue(second.run_dir.name.startswith("v1-"))
            self.assertEqual(first.state, first.run_dir / "state")
            self.assertEqual(second.state, second.run_dir / "state")
            self.assertEqual(previous.read_text(), '{"run_id": "legacy"}')
            self.assertEqual(config.output.output_dir, str(parent))
            self.assertEqual(config.checkpoint.state_dir, str(parent / "state"))
            effective = json.loads(first.config.read_text())
            self.assertEqual(effective["output"]["output_dir"], str(first.run_dir))
            self.assertEqual(effective["checkpoint"]["state_dir"], str(first.state))
            self.assertFalse(effective["output"]["add_version"])

    def test_versioned_reservations_allocate_independent_children_concurrently(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory) / "experiment"
            instances = [
                self.artifacts(parent, output=OutputConfig(output_dir=str(parent)))
                for _ in range(8)
            ]
            with ThreadPoolExecutor(max_workers=8) as executor:
                paths = list(executor.map(lambda instance: instance.start(), instances))
            self.assertEqual(len({path.run_dir for path in paths}), 8)
            self.assertTrue(all(path.run_dir.parent == parent for path in paths))
            self.assertTrue(all(path.run.is_file() for path in paths))

    def test_versioned_reservation_cleanup_preserves_parent_and_old_versions(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory) / "experiment"
            first = self.artifacts(parent, output=OutputConfig(output_dir=str(parent)))
            old = first.start()
            original = old.run.read_bytes()
            second = self.artifacts(parent, output=OutputConfig(output_dir=str(parent)))
            with self.assertRaisesRegex(RuntimeError, "initialization failed"):
                with second.preparing():
                    raise RuntimeError("initialization failed")
            self.assertEqual(list(parent.iterdir()), [old.run_dir])
            self.assertEqual(old.run.read_bytes(), original)

    def test_versioned_disabled_output_has_no_filesystem_effects(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory) / "experiment"
            artifacts = self.artifacts(parent, output=OutputConfig(
                output_dir=str(parent), enabled=False,
            ))
            self.assertIsNone(artifacts.start())
            self.assertFalse(parent.exists())

    def test_versioned_output_alone_does_not_enable_local_checkpointing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory) / "experiment"
            artifacts = self.artifacts(parent, output=OutputConfig(output_dir=str(parent)))
            paths = artifacts.start()
            self.assertIsNone(paths.state)
            self.assertIsNone(artifacts.config.checkpoint.state_dir)
            self.assertFalse((paths.run_dir / "state").exists())

    def test_state_only_versions_are_independent_and_saved_as_effective_paths(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state_root = root / "states"
            artifacts = [
                self.artifacts(
                    root / "runs",
                    output=OutputConfig(output_dir=str(root / "runs")),
                    checkpoint={"state_dir": str(state_root)},
                )
                for _ in range(4)
            ]
            with ThreadPoolExecutor(max_workers=4) as executor:
                paths = list(executor.map(lambda item: item.start(), artifacts))
            self.assertEqual(len({path.state for path in paths}), 4)
            self.assertTrue(all(path.state.parent == state_root for path in paths))
            self.assertTrue(all(path.state.name.startswith("v") for path in paths))
            self.assertTrue(all(path.run_dir.parent == root / "runs" for path in paths))
            for path in paths:
                effective = json.loads(path.config.read_text())
                self.assertEqual(effective["checkpoint"]["state_dir"], str(path.state))
                self.assertFalse(effective["output"]["add_version"])

    def test_state_only_version_is_cleaned_up_after_failed_artifact_start(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state_root = root / "states"
            state_root.mkdir()
            legacy = state_root / "old.json"
            legacy.write_text("keep", encoding="utf-8")
            artifacts = self.artifacts(root / "runs", checkpoint={"state_dir": str(state_root)})
            with (
                patch("triotune.utils.artifacts.write_json_atomic", side_effect=OSError("disk full")),
                self.assertRaisesRegex(OSError, "disk full"),
            ):
                artifacts.start()
            self.assertEqual(list(state_root.iterdir()), [legacy])
            self.assertEqual(legacy.read_text(), "keep")

    def test_state_only_invalid_directory_fails_before_remote_client_creation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state-file"
            path.write_text("keep", encoding="utf-8")
            with patch("pytrio.ServiceClient") as service:
                with self.assertRaisesRegex(NotADirectoryError, "Checkpoint state path"):
                    SFTTrainer(
                        "policy", args=SFTConfig(checkpoint={"state_dir": str(path)}),
                        train_dataset=[{"input_ids": [1, 2], "labels": [-100, 2]}],
                    )
            service.assert_not_called()
            self.assertEqual(path.read_text(), "keep")

    def test_environment_default_root_and_explicit_output(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            cwd = Path(directory)
            environment_root = cwd / "environment"
            with (
                patch("triotune.utils.artifacts.Path.cwd", return_value=cwd),
                patch.dict(
                    os.environ,
                    {"TRIOTUNE_OUTPUT_DIR": str(environment_root)},
                ),
            ):
                config = SFTConfig(model=ModelConfig("example/model", 8))
                automatic = RunArtifacts(
                    "sft",
                    config,
                    model="example/model",
                    lora_rank=8,
                    train_dataset=[],
                    eval_dataset=None,
                )
                self.assertEqual(
                    automatic.start().run_dir.parents[1], environment_root
                )

                explicit_root = cwd / "explicit"
                explicit = self.artifacts(
                    explicit_root,
                    output=OutputConfig(output_dir=str(explicit_root)),
                )
                self.assertEqual(
                    explicit.start().run_dir.parent, explicit_root
                )

    def test_unconfigured_output_defaults_to_output_in_the_working_directory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            cwd = Path(directory)
            with (
                patch("triotune.utils.artifacts.Path.cwd", return_value=cwd),
                patch.dict(os.environ, {}, clear=True),
            ):
                artifacts = self.artifacts(cwd, output=OutputConfig())
                paths = artifacts.start()
            self.assertEqual(paths.run_dir.parents[1], cwd / "output")

    def test_disabled_output_creates_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "runs"
            artifacts = self.artifacts(
                root,
                output=OutputConfig(enabled=False),
            )

            self.assertIsNone(artifacts.start())
            artifacts.snapshot(SFTState(global_step=1))
            artifacts.finish(SFTState(global_step=1))
            self.assertFalse(root.exists())

    def test_success_indexes_exact_remote_uris_and_existing_local_files(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            artifacts = self.artifacts(Path(directory) / "runs")
            paths = artifacts.start()
            paths.logs.mkdir(parents=True, exist_ok=True)
            metrics = paths.logs / "metrics-test.jsonl"
            metrics.write_text("{}\n", encoding="utf-8")
            state = SFTState(
                global_step=3,
                optimizer_steps=3,
                checkpoint_path="trio://actual/actor",
                sampler_checkpoint_path="trio://actual/sampler",
                metrics={"train/loss": 0.25},
            )

            artifacts.finish(
                state,
                metrics_path=str(metrics),
                sampler_step=3,
            )

            result = json.loads(paths.result.read_text())
            run = json.loads(paths.run.read_text())
            index = json.loads(paths.artifacts.read_text())
            items = {item["name"]: item for item in index["artifacts"]}
            self.assertEqual(result["status"], "success")
            self.assertEqual(result["state"]["checkpoint_path"], "trio://actual/actor")
            self.assertEqual(run["status"], "success")
            self.assertEqual(items["actor_checkpoint"]["uri"], "trio://actual/actor")
            self.assertEqual(
                items["sampler_checkpoint"]["uri"], "trio://actual/sampler"
            )
            self.assertEqual(items["metrics"]["path"], "logs/metrics-test.jsonl")
            self.assertTrue(items["result"]["path"].endswith("result.json"))

    def test_run_record_describes_local_manifest_resume_and_source_run(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source_dir = root / "source-run"
            state_dir = source_dir / "state"
            state_dir.mkdir(parents=True)
            (source_dir / "run.json").write_text(
                json.dumps({"run_id": "source-run-id"}), encoding="utf-8"
            )
            manifest = state_dir / "sft-step-00000003.json"
            manifest.write_text(
                json.dumps({"state": {"global_step": 3}}), encoding="utf-8"
            )
            artifacts = self.artifacts(
                root / "runs",
                checkpoint={"resume_from": str(manifest)},
            )

            record = json.loads(artifacts.start().run.read_text(encoding="utf-8"))

            self.assertEqual(record["start_mode"], "full_resume")
            self.assertEqual(record["source_run_id"], "source-run-id")
            self.assertEqual(record["start_step"], 3)
            self.assertEqual(record["global_step"], 3)
            self.assertEqual(record["resume_from"], str(manifest))

    def test_run_record_marks_weight_warm_start(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            artifacts = self.artifacts(
                Path(directory) / "runs",
                checkpoint={"weights_from": "trio://source/sampler"},
            )

            record = json.loads(artifacts.start().run.read_text(encoding="utf-8"))

            self.assertEqual(record["start_mode"], "weights_warm_start")
            self.assertIsNone(record["source_run_id"])
            self.assertEqual(record["start_step"], 0)
            self.assertEqual(record["weights_from"], "trio://source/sampler")

    def test_explicit_output_directory_is_the_final_run_directory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory) / "exact-run"
            artifacts = self.artifacts(
                Path(directory) / "unused",
                output=OutputConfig(output_dir=str(run_dir), add_version=False),
            )

            paths = artifacts.start()

            self.assertEqual(paths.run_dir, run_dir)
            self.assertEqual(paths.logs, run_dir / "logs")
            self.assertTrue(paths.train_log.is_file())
            self.assertTrue(paths.run.is_file())
            self.assertNotEqual(paths.run_dir.parent.name, "sft")

    def test_explicit_output_directory_refuses_an_existing_run_marker(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory) / "claimed"
            run_dir.mkdir()
            marker = run_dir / "run.json"
            marker.write_text('{"status": "previous"}\n', encoding="utf-8")
            artifacts = self.artifacts(
                Path(directory) / "unused",
                output=OutputConfig(output_dir=str(run_dir), add_version=False),
            )

            with self.assertRaisesRegex(FileExistsError, "already contains run.json"):
                artifacts.start()

            self.assertEqual(
                marker.read_text(encoding="utf-8"),
                '{"status": "previous"}\n',
            )

    def test_explicit_output_directory_refuses_other_existing_content(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory) / "nonempty"
            run_dir.mkdir()
            existing = run_dir / "notes.txt"
            existing.write_text("keep\n", encoding="utf-8")
            artifacts = self.artifacts(
                Path(directory) / "unused",
                output=OutputConfig(output_dir=str(run_dir), add_version=False),
            )

            with self.assertRaisesRegex(FileExistsError, "must be empty"):
                artifacts.start()

            self.assertEqual(existing.read_text(encoding="utf-8"), "keep\n")

    def test_explicit_reservation_is_exclusive_across_instances(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "run"
            instances = [
                self.artifacts(Path(directory), output=OutputConfig(output_dir=str(target), add_version=False))
                for _ in range(2)
            ]
            barrier = threading.Barrier(2)

            def reserve(artifacts):
                barrier.wait()
                try:
                    artifacts.reserve()
                    return "reserved"
                except FileExistsError as error:
                    self.assertIn(str(target), str(error))
                    return "conflict"

            with ThreadPoolExecutor(max_workers=2) as executor:
                results = list(executor.map(reserve, instances))
            self.assertCountEqual(results, ["reserved", "conflict"])
            winner = instances[results.index("reserved")]
            paths = winner.start()
            self.assertTrue(paths.run.exists())
            self.assertFalse((target / ".triotune-run.lock").exists())

    def test_reservation_failure_and_late_files_preserve_existing_content(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "run"
            artifacts = self.artifacts(Path(directory), output=OutputConfig(output_dir=str(target), add_version=False))
            with self.assertRaisesRegex(RuntimeError, "initialization failed"):
                with artifacts.preparing():
                    raise RuntimeError("initialization failed")
            self.assertFalse(target.exists())

            target.mkdir()
            artifacts.reserve()
            existing = target / "user.txt"
            existing.write_text("keep", encoding="utf-8")
            with self.assertRaisesRegex(FileExistsError, "changed before training"):
                artifacts.start()
            self.assertEqual(existing.read_text(encoding="utf-8"), "keep")
            self.assertFalse((target / ".triotune-run.lock").exists())

    def test_interrupted_reservation_reports_path_and_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "run"
            target.mkdir()
            marker = target / ".triotune-run.lock"
            marker.write_text("pid=123\n", encoding="utf-8")
            artifacts = self.artifacts(Path(directory), output=OutputConfig(output_dir=str(target), add_version=False))
            with self.assertRaises(FileExistsError) as error:
                artifacts.reserve()
            self.assertIn(str(target), str(error.exception))
            self.assertIn(str(marker), str(error.exception))
            self.assertIn("--resume-from", str(error.exception))
            self.assertTrue(marker.exists())

    def test_trainers_reject_conflict_before_creating_service_client(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "run"
            target.mkdir()
            marker = target / "run.json"
            marker.write_text('{"status":"previous"}', encoding="utf-8")
            output = {"output_dir": str(target), "add_version": False}
            for name, construct in (
                ("sft", lambda: SFTTrainer(args=SFTConfig(model={"name": "model"}, output=output))),
                ("dpo", lambda: DPOTrainer(args=DPOConfig(model={"name": "model"}, output=output))),
                ("opd", lambda: OPDTrainer(args=OPDConfig(model={"name": "model"}, output=output), teacher_model="teacher")),
                ("ppo", lambda: asyncio.run(PPOTrainer(args=PPOConfig.for_algorithm("grpo", model={"name": "model"}, output=output)).initialize())),
            ):
                with self.subTest(trainer=name), patch("pytrio.ServiceClient") as service:
                    with self.assertRaisesRegex(FileExistsError, "already contains run.json"):
                        construct()
                    service.assert_not_called()
                    self.assertEqual(marker.read_text(encoding="utf-8"), '{"status":"previous"}')

    def test_sft_initialization_failure_releases_new_directory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "run"
            config = SFTConfig(model={"name": "model"}, output={"output_dir": str(target), "add_version": False})
            with patch("pytrio.ServiceClient", side_effect=RuntimeError("connection failed")):
                with self.assertRaisesRegex(RuntimeError, "connection failed"):
                    SFTTrainer(args=config)
            self.assertFalse(target.exists())

    def test_file_as_run_directory_fails_before_creating_service(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "run"
            target.write_text("keep", encoding="utf-8")
            config = SFTConfig(model={"name": "model"}, output={"output_dir": str(target), "add_version": False})
            with patch("pytrio.ServiceClient") as service:
                with self.assertRaisesRegex(FileExistsError, "not a directory"):
                    SFTTrainer(args=config)
                service.assert_not_called()
            self.assertEqual(target.read_text(encoding="utf-8"), "keep")

    def test_changing_reserved_output_path_fails_and_releases_reservation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "run"
            artifacts = self.artifacts(Path(directory), output=OutputConfig(output_dir=str(target), add_version=False))
            artifacts.reserve()
            artifacts.config.output.output_dir = str(Path(directory) / "other")
            with self.assertRaisesRegex(ValueError, "configuration changed"):
                artifacts.start()
            self.assertFalse(target.exists())
            self.assertFalse((Path(directory) / "other").exists())

    def test_reservation_excludes_a_separate_process(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "run"
            artifacts = self.artifacts(Path(directory), output=OutputConfig(output_dir=str(target), add_version=False))
            artifacts.reserve()
            try:
                script = (
                    "import sys\n"
                    "from triotune.api import SFTConfig\n"
                    "from triotune.utils.artifacts import RunArtifacts\n"
                    "config = SFTConfig(output={'output_dir': sys.argv[1], 'add_version': False})\n"
                    "run = RunArtifacts('sft', config, model='model', lora_rank=1, "
                    "train_dataset=None, eval_dataset=None)\n"
                    "try:\n"
                    "    run.reserve()\n"
                    "except FileExistsError:\n"
                    "    sys.exit(0)\n"
                    "sys.exit(1)\n"
                )
                result = subprocess.run([sys.executable, "-c", script, str(target)], capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertTrue((target / ".triotune-run.lock").exists())
            finally:
                artifacts.release_reservation()

    def test_unwritable_automatic_root_fails_before_service_client(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            cwd = Path(directory)
            config = SFTConfig(model={"name": "model"})
            with (
                patch("triotune.utils.artifacts.Path.cwd", return_value=cwd),
                patch("triotune.utils.artifacts.tempfile.TemporaryFile", side_effect=PermissionError("not writable")),
                patch("pytrio.ServiceClient") as service,
            ):
                with self.assertRaisesRegex(PermissionError, "not writable"):
                    SFTTrainer(args=config)
                service.assert_not_called()

    def test_sft_validation_failure_releases_reservation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "run"
            config = SFTConfig(model={"name": "model"}, output={"output_dir": str(target), "add_version": False})
            with patch("pytrio.ServiceClient"):
                trainer = SFTTrainer(args=config)
                self.assertTrue((target / ".triotune-run.lock").exists())
                with self.assertRaisesRegex(ValueError, "train_dataset is required"):
                    asyncio.run(trainer.train())
            self.assertFalse(target.exists())

    def test_failed_artifact_write_releases_reservation_and_preserves_files(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "run"
            target.mkdir()
            artifacts = self.artifacts(Path(directory), output=OutputConfig(output_dir=str(target), add_version=False))
            artifacts.reserve()
            with patch("triotune.utils.artifacts.write_json_atomic", side_effect=OSError("write failed")):
                with self.assertRaisesRegex(OSError, "write failed"):
                    artifacts.start()
            self.assertTrue(target.is_dir())
            self.assertFalse((target / ".triotune-run.lock").exists())

    def test_train_log_is_stable_sanitized_and_indexed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            artifacts = self.artifacts(Path(directory) / "runs")
            paths = artifacts.start()

            artifacts.log(
                "info",
                "message\r\nwith \x1b[31mcolor\x1b[0m",
                zeta=2,
                alpha=1,
                api_key="private",
                prompt="private prompt",
                token_ids=[1, 2],
                details={"prompt": "nested private", "count": 3},
                invalid=math.inf,
            )
            artifacts.log_step(
                step=1,
                total=3,
                metrics={"loss": 0.25, "sample": "private"},
            )

            lines = paths.train_log.read_text(encoding="utf-8").splitlines()
            index = json.loads(paths.artifacts.read_text(encoding="utf-8"))
            items = {item["name"]: item for item in index["artifacts"]}
            self.assertEqual(len(lines), 2)
            self.assertIn("INFO message with color alpha=1", lines[0])
            self.assertIn("api_key=<redacted>", lines[0])
            self.assertLess(lines[0].index("alpha=1"), lines[0].index("zeta=2"))
            self.assertNotIn("\x1b", "\n".join(lines))
            self.assertNotIn("\r", "\n".join(lines))
            self.assertNotIn("private", "\n".join(lines))
            self.assertNotIn("token_ids", "\n".join(lines))
            self.assertNotIn("prompt", "\n".join(lines))
            self.assertIn('details={"count":3}', lines[0])
            self.assertNotIn("invalid", "\n".join(lines))
            self.assertIn("STEP loss=0.25 step=1 total=3", lines[1])
            self.assertEqual(items["train_log"]["path"], "logs/train.log")

    def test_train_log_can_be_disabled_without_disabling_json_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "runs"
            artifacts = self.artifacts(
                root,
                output=OutputConfig(output_dir=str(root), save_train_log=False),
            )

            paths = artifacts.start()
            artifacts.log("INFO", "ignored")

            self.assertIsNone(paths.train_log)
            self.assertFalse((paths.logs / "train.log").exists())
            self.assertTrue(paths.run.exists())

    def test_success_omits_a_sampler_uri_from_an_older_step(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            artifacts = self.artifacts(Path(directory) / "runs")
            paths = artifacts.start()
            state = SFTState(
                global_step=4,
                optimizer_steps=4,
                sampler_checkpoint_path="trio://sampler/from-step-2",
            )

            artifacts.finish(state, sampler_step=2)

            names = {
                item["name"]
                for item in json.loads(paths.artifacts.read_text())["artifacts"]
            }
            self.assertNotIn("sampler_checkpoint", names)

    def test_explicit_result_path_is_preserved_and_indexed_as_external(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifacts = self.artifacts(root / "runs")
            explicit = root / "reports" / "result.json"
            artifacts.set_result_path(explicit)

            paths = artifacts.start()
            artifacts.finish(SFTState(global_step=1, optimizer_steps=1))

            items = {
                item["name"]: item
                for item in json.loads(paths.artifacts.read_text())["artifacts"]
            }
            self.assertEqual(paths.result, explicit)
            self.assertTrue(explicit.is_file())
            self.assertEqual(items["result"]["path"], str(explicit))
            self.assertTrue(items["result"]["external"])

    def test_explicit_metric_directory_is_preserved_without_mutating_config(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            external_logs = root / "external-logs"
            artifacts = self.artifacts(
                root / "runs",
                reporting={"log_dir": str(external_logs)},
            )

            paths = artifacts.start()
            saved = json.loads(paths.config.read_text())

            self.assertEqual(paths.logs, external_logs)
            self.assertEqual(artifacts.config.reporting.log_dir, str(external_logs))
            self.assertEqual(saved["reporting"]["log_dir"], str(external_logs))

    def test_failure_marks_previous_checkpoint_as_latest_not_final(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            artifacts = self.artifacts(Path(directory) / "runs")
            paths = artifacts.start()
            manifest = Path(directory) / "state.json"
            manifest.write_text("{}\n", encoding="utf-8")
            state = SFTState(
                global_step=2,
                checkpoint_path="trio://previous/actor",
                checkpoint_manifest_path=str(manifest),
            )

            artifacts.fail(RuntimeError("remote\nfailed"), state)

            result = json.loads(paths.result.read_text())
            index = json.loads(paths.artifacts.read_text())
            items = {item["name"]: item for item in index["artifacts"]}
            self.assertEqual(result["status"], "failed")
            self.assertEqual(result["error"]["message"], "remote failed")
            self.assertNotIn("actor_checkpoint", items)
            self.assertFalse(items["latest_actor_checkpoint"]["final"])
            self.assertIn("latest_state_manifest", items)
            self.assertNotIn("state_manifest", items)

    def test_failure_persistence_never_replaces_the_training_exception(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            artifacts = self.artifacts(Path(directory) / "runs")
            artifacts.start()
            training_error = RuntimeError("training failed")

            with patch(
                "triotune.utils.artifacts.write_json_atomic",
                side_effect=OSError("disk unavailable"),
            ):
                artifacts.fail_safely(training_error, SFTState(global_step=1))

            notes = getattr(training_error, "__notes__", [])
            self.assertTrue(
                any("Artifact failure reporting also failed" in note for note in notes)
            )

    def test_agent_episode_path_and_config_secrets_are_resolved_safely(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "runs"
            config = SFTConfig(
                model=ModelConfig("example/model", 8),
                train_dataset={
                    "loader_options": {"api_key": "private-value"}
                },
                output={"output_dir": str(root)},
            )
            artifacts = RunArtifacts(
                "agent-sft",
                config,
                model="example/model",
                lora_rank=8,
                train_dataset=[],
                eval_dataset=None,
            )

            paths = artifacts.start(agent_config=AgentConfig())
            saved = json.loads(paths.config.read_text())

            self.assertFalse(paths.episodes.exists())
            self.assertEqual(saved["agent"]["log_path"], str(paths.episodes))
            self.assertEqual(
                saved["data"]["train_dataset"][0]["loader_options"]["api_key"],
                "<redacted>",
            )

    def test_custom_non_file_agent_logger_does_not_claim_an_episode_path(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            artifacts = self.artifacts(Path(directory) / "runs")

            paths = artifacts.start(
                agent_config=AgentConfig(),
                create_episodes=False,
            )
            saved = json.loads(paths.config.read_text())

            self.assertIsNone(paths.episodes)
            self.assertIsNone(saved["agent"]["log_path"])
            self.assertNotIn(
                "episodes",
                {item["name"] for item in json.loads(paths.artifacts.read_text())["artifacts"]},
            )

    def test_streaming_metadata_does_not_advance_the_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            rows = _StreamingRows()
            config = SFTConfig(output={"output_dir": str(Path(directory) / "runs")})
            artifacts = RunArtifacts(
                "sft",
                config,
                model="example/model",
                lora_rank=8,
                train_dataset=rows,
                eval_dataset=None,
            )

            paths = artifacts.start()
            run = json.loads(paths.run.read_text())

            self.assertEqual(rows.iterations, 0)
            self.assertEqual(run["datasets"]["train"]["source"], "iterable")
            self.assertIsNone(run["datasets"]["train"]["rows"])

    def test_ppo_preset_name_is_retained_for_directory_identity(self) -> None:
        config = PPOConfig.for_algorithm("reinforce_baseline")
        self.assertEqual(config.algorithm_name, "reinforce-baseline")
        self.assertEqual(PPOConfig().algorithm_name, "ppo-family")


if __name__ == "__main__":
    unittest.main()
