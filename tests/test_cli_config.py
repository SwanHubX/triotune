"""Configuration precedence and path semantics for the SFT CLI."""

import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from triotune.cli.config import build_sft_config, report_training_paths, resolve_sft_settings
from triotune.cli.main import build_parser, main


class CLIConfigTests(unittest.TestCase):
    def test_default_media_preview_preserves_auto_without_loading_resources(self):
        with tempfile.TemporaryDirectory() as directory:
            recipe = Path(directory) / "auto.yaml"
            recipe.write_text("model: {name: custom/vision-deployment}\n", encoding="utf-8")
            stdout = io.StringIO()
            with patch("pytrio.ServiceClient") as service, \
                 patch("triotune.cli.sft.SFTTrainer") as trainer, \
                 patch("triotune.dataset.vision.MediaContext.get_processor") as processor, \
                 contextlib.redirect_stdout(stdout):
                self.assertEqual(main(["sft", "--config", str(recipe), "--print-config"]), 0)
            media = yaml.safe_load(stdout.getvalue())["data"]["media"]
            self.assertIsNone(media["enabled"])
            self.assertIs(media["allow_remote"], False)
            service.assert_not_called()
            trainer.assert_not_called()
            processor.assert_not_called()

    def test_auto_image_preview_declares_lazy_resolution_without_loading_resources(self):
        with tempfile.TemporaryDirectory() as directory:
            recipe = Path(directory) / "auto.yaml"
            recipe.write_text("model: {name: custom/vision-deployment}\ndata: {media: {}}\n", encoding="utf-8")
            stdout = io.StringIO()
            # PyTRIO 0.2.9 has no image processor method. Install a mock on
            # every SDK version so this test can assert that preview leaves it unused.
            with patch("pytrio.ServiceClient") as service, \
                 patch("pytrio.TrainingClient.get_image_processor", create=True) as processor, \
                 patch("transformers.AutoProcessor.from_pretrained") as loader, \
                 contextlib.redirect_stdout(stdout):
                self.assertEqual(main(["sft", "--config", str(recipe), "--print-config"]), 0)
            rendered = stdout.getvalue()
            self.assertIn("_image_processor: automatic; resolved only when an image row is prepared", rendered)
            service.assert_not_called()
            processor.assert_not_called()
            loader.assert_not_called()

    def test_media_preview_resolves_paths_without_resources(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "vision.yaml"
            config.write_text(
                "model: {name: custom/vision-deployment}\n"
                "teacher: {name: custom/teacher}\n"
                "data: {media: {enabled: true, base_dir: ./images, "
                "processor_model_id: vendor/native-vision-assets}}\n",
                encoding="utf-8",
            )
            # SFT has no teacher section; OPD requires it. Write per-entry files.
            for command in (["sft"], ["rl", "train", "--algorithm", "dpo"],
                            ["rl", "train", "--algorithm", "opd"],
                            ["rl", "train", "--algorithm", "grpo"],
                            ["agent", "train", "--algorithm", "grpo"]):
                recipe = yaml.safe_load(config.read_text())
                if "opd" not in command:
                    recipe.pop("teacher")
                if command[0] == "agent":
                    recipe["workflow"] = {"factory": "tests.vision_fixture:workflow"}
                elif "grpo" in command:
                    recipe["reward"] = {"factory": "tests.vision_fixture:reward"}
                recipe_file = root / "entry.yaml"
                recipe_file.write_text(yaml.safe_dump(recipe), encoding="utf-8")
                stdout = io.StringIO()
                with self.subTest(command=command), patch("pytrio.ServiceClient") as service, \
                     patch("triotune.cli.sft.SFTTrainer") as trainer, \
                     patch("httpx.Client.request") as http, \
                     patch("pytrio.TrainingClient.get_image_processor", create=True) as processor, \
                     contextlib.redirect_stdout(stdout):
                    self.assertEqual(main([*command, "--config", str(recipe_file), "--print-config"]), 0)
                rendered = yaml.safe_load(stdout.getvalue())
                self.assertEqual(rendered["data"]["media"], {
                    "enabled": True, "base_dir": str(root / "images"), "allow_remote": False,
                    "processor_model_id": "vendor/native-vision-assets",
                })
                service.assert_not_called()
                trainer.assert_not_called()
                http.assert_not_called()
                processor.assert_not_called()
            self.assertFalse((root / "images").exists())

    def test_media_and_template_overrides_keep_source_precedence(self):
        from triotune.cli.config import apply_overrides, load_sft_settings

        with tempfile.TemporaryDirectory() as directory:
            recipe = Path(directory) / "recipe.yaml"
            recipe.write_text(
                "data: {media: {base_dir: ./file-images}}\n"
                "rollout: {chat_template_kwargs: {enable_thinking: false}}\n",
                encoding="utf-8",
            )
            settings = load_sft_settings(recipe)
            apply_overrides(settings, ["data.media.base_dir=./cli-images",
                                      "rollout.chat_template_kwargs.enable_thinking=true"])
            self.assertEqual(settings["data"]["media"]["base_dir"], str(Path.cwd() / "cli-images"))
            self.assertTrue(settings["data"]["chat_template_kwargs"]["enable_thinking"])
            self.assertNotIn("chat_template_kwargs", settings["rollout"])

    def test_sft_yaml_output_and_state_paths_follow_config_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_dir = root / "train_pipeline/triotune_lean/configs"
            config_dir.mkdir(parents=True)
            config_file = config_dir / "config.yaml"
            config_file.write_text(
                "output: {output_dir: ../../../outputs/triotune/demo}\n"
                "checkpoint: {state_dir: ../../../outputs/triotune/demo/state}\n",
                encoding="utf-8",
            )
            original = Path.cwd()
            try:
                for cwd in (root, config_dir):
                    with self.subTest(cwd=cwd):
                        os.chdir(cwd)
                        namespace = build_parser().parse_args(["sft", "--config", str(config_file)])
                        config = build_sft_config(namespace)
                        self.assertEqual(config.output.output_dir, str(root / "outputs/triotune/demo"))
                        self.assertEqual(config.checkpoint.state_dir, str(root / "outputs/triotune/demo/state"))
                self.assertFalse((root / "outputs").exists())
            finally:
                os.chdir(original)

    def test_print_config_resolves_cli_override_and_default_output_without_side_effects(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_file = root / "config.yaml"
            config_file.write_text("output: {output_dir: runs}\n", encoding="utf-8")
            original = Path.cwd()
            try:
                os.chdir(root)
                stdout = io.StringIO()
                with patch("pytrio.ServiceClient") as service, contextlib.redirect_stdout(stdout):
                    status = main(["sft", "--config", str(config_file), "--output-dir", "override", "--print-config"])
                self.assertEqual(status, 0)
                output = yaml.safe_load(stdout.getvalue())["output"]
                self.assertEqual(output["output_dir"], str(root / "override"))
                self.assertFalse((root / "override").exists())
                service.assert_not_called()

                stdout = io.StringIO()
                with patch.dict(os.environ, {"TRIOTUNE_OUTPUT_DIR": "custom"}), contextlib.redirect_stdout(stdout):
                    self.assertEqual(main(["sft", "--print-config"]), 0)
                self.assertIsNone(yaml.safe_load(stdout.getvalue())["output"]["output_dir"])
                self.assertIn(f"# Run directory: {root / 'custom'}/<algorithm>/<run_id>", stdout.getvalue())
                self.assertFalse((root / "custom").exists())
            finally:
                os.chdir(original)

    def test_print_config_omits_automatic_rule_for_exact_or_disabled_output(self):
        for args in (["--config", "exact.yaml"], ["--config", "disabled.yaml"]):
            with self.subTest(args=args), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "disabled.yaml").write_text("output: {enabled: false}\n", encoding="utf-8")
                (root / "exact.yaml").write_text("output: {output_dir: run, add_version: false}\n", encoding="utf-8")
                resolved = [str(root / value) if value.endswith(".yaml") else value for value in args]
                stdout = io.StringIO()
                with contextlib.redirect_stdout(stdout), patch("pytrio.ServiceClient") as service:
                    self.assertEqual(main(["sft", *resolved, "--print-config"]), 0)
                self.assertNotIn("# Run directory:", stdout.getvalue())
                self.assertIsInstance(yaml.safe_load(stdout.getvalue()), dict)
                service.assert_not_called()

    def test_versioned_preview_and_path_report_use_the_new_state_destination(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_file = root / "config.yaml"
            config_file.write_text(
                "output: {output_dir: experiment}\n"
                "checkpoint: {state_dir: experiment/state, resume_from: old/state.json}\n",
                encoding="utf-8",
            )
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout), patch("pytrio.ServiceClient") as service:
                self.assertEqual(main(["sft", "--config", str(config_file), "--print-config"]), 0)
            self.assertIn("# Run directory: <output_dir>/v<index>-<timestamp>", stdout.getvalue())
            self.assertFalse((root / "experiment").exists())
            service.assert_not_called()
            namespace = build_parser().parse_args(["sft", "--config", str(config_file)])
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                report_training_paths(namespace, build_sft_config(namespace))
            self.assertIn(f"state_directory_rule: {root / 'experiment'}/v<index>-<timestamp>/state", stderr.getvalue())
            self.assertNotIn(f"state_manifests: {root / 'old'}", stderr.getvalue())

    def test_print_config_preserves_uri_and_resolves_output_path(self):
        with tempfile.TemporaryDirectory() as directory:
            config_file = Path(directory) / "config.yaml"
            config_file.write_text("output: {output_dir: '~/runs'}\n", encoding="utf-8")
            stdout = io.StringIO()
            uri = "trio://run/weights/sft-trainer-step-00000002"
            with patch.dict(os.environ, {"HOME": directory}), contextlib.redirect_stdout(stdout):
                status = main(["sft", "--config", str(config_file), "--resume-from", uri, "--print-config"])
            self.assertEqual(status, 0)
            effective = yaml.safe_load(stdout.getvalue())
            self.assertEqual(effective["output"]["output_dir"], str(Path(directory) / "runs"))
            self.assertEqual(effective["checkpoint"]["resume_from"], uri)
            self.assertFalse((Path(directory) / "runs").exists())

    def test_state_only_preview_reports_version_rule_without_creating_directories(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_file = root / "config.yaml"
            config_file.write_text("checkpoint: {state_dir: states}\n", encoding="utf-8")
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout), patch("pytrio.ServiceClient") as service:
                self.assertEqual(main(["sft", "--config", str(config_file), "--print-config"]), 0)
            self.assertIn("# State directory: <state_dir>/v<index>-<timestamp>", stdout.getvalue())
            namespace = build_parser().parse_args(["sft", "--config", str(config_file)])
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                report_training_paths(namespace, build_sft_config(namespace))
            self.assertIn(f"state_directory_rule: {root / 'states'}/v<index>-<timestamp>", stderr.getvalue())
            self.assertNotIn("state_manifests:", stderr.getvalue())
            self.assertFalse((root / "states").exists())
            service.assert_not_called()

    def test_training_path_report_identifies_local_manifest_and_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            config_file = Path(directory) / "config.yaml"
            config_file.write_text("checkpoint: {resume_from: states/checkpoint.json}\n", encoding="utf-8")
            namespace = build_parser().parse_args(["sft", "--config", str(config_file)])
            config = build_sft_config(namespace)
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                report_training_paths(namespace, config)
            self.assertIn(f"cwd: {Path.cwd().resolve()}", stderr.getvalue())
            self.assertIn(f"config_file: {config_file}", stderr.getvalue())
            self.assertIn(f"state_manifests: {Path(directory) / 'states'}", stderr.getvalue())
            self.assertIn(f"resume_from: {Path(directory) / 'states/checkpoint.json'}", stderr.getvalue())

    def test_sampler_export_options_enable_final_only_export(self) -> None:
        parser = build_parser()
        default = build_sft_config(parser.parse_args(["sft"])).checkpoint.sampler
        self.assertTrue(default.enabled)
        self.assertEqual(default.save_every, 0)

        config = build_sft_config(
            parser.parse_args(
                ["sft", "--sampler-enabled", "true", "--sampler-save-steps", "0"]
            )
        )
        self.assertTrue(config.checkpoint.sampler.enabled)
        self.assertEqual(config.checkpoint.sampler.save_every, 0)

        with self.assertRaisesRegex(ValueError, "checkpoint.sampler.save_every"):
            build_sft_config(parser.parse_args(["sft", "--sampler-save-steps", "-1"]))

    def test_sampler_export_options_override_config_file(self) -> None:
        parser = build_parser()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            path.write_text(
                "checkpoint: {sampler: {enabled: true, save_every: 5}}\n",
                encoding="utf-8",
            )
            args = ["sft", "--config", str(path)]
            saved = build_sft_config(parser.parse_args(args)).checkpoint.sampler
            self.assertTrue(saved.enabled)
            self.assertEqual(saved.save_every, 5)

            args += ["--sampler-enabled", "false", "--sampler-save-steps", "0"]
            overridden = build_sft_config(parser.parse_args(args)).checkpoint.sampler
            self.assertFalse(overridden.enabled)
            self.assertEqual(overridden.save_every, 0)

    def test_sft_training_evaluation_and_optimizer_options_are_routed(self) -> None:
        config = build_sft_config(
            build_parser().parse_args(
                [
                    "sft",
                    "--eval-steps",
                    "10",
                    "--eval-before-train",
                    "true",
                    "--eval-after-train",
                    "false",
                    "--eval-batch-size",
                    "2",
                    "--eval-max-batches",
                    "4",
                    "--completion-only-loss",
                    "true",
                    "--assistant-only-loss",
                    "true",
                    "--add-eos-token",
                    "false",
                    "--weight-decay",
                    "0.01",
                    "--grad-clip-norm",
                    "1.0",
                    "--lr-scheduler",
                    "cosine",
                    "--warmup-steps",
                    "5",
                ]
            )
        )

        self.assertEqual(config.evaluation.steps, 10)
        self.assertTrue(config.evaluation.before_train)
        self.assertFalse(config.evaluation.after_train)
        self.assertEqual(config.evaluation.batch_size, 2)
        self.assertEqual(config.evaluation.max_batches, 4)
        self.assertTrue(config.data.completion_only_loss)
        self.assertTrue(config.data.assistant_only_loss)
        self.assertFalse(config.data.add_eos_token)
        self.assertEqual(config.optimizer.weight_decay, 0.01)
        self.assertEqual(config.optimizer.grad_clip_norm, 1.0)
        self.assertEqual(config.optimizer.scheduler.type, "cosine")
        self.assertEqual(config.optimizer.scheduler.warmup_steps, 5)

    def test_dataset_role_options_apply_to_every_source_in_the_role(self) -> None:
        config = build_sft_config(
            build_parser().parse_args(
                [
                    "sft",
                    "--train-dataset",
                    "one/data",
                    "--train-dataset",
                    "two/data",
                    "--train-dataset-split",
                    "train",
                    "--train-shuffle",
                    "true",
                    "--valid-dataset",
                    "one/data:main#10",
                    "--valid-dataset-split",
                    "test",
                    "--valid-shuffle",
                    "false",
                ]
            )
        )

        self.assertEqual([item.split for item in config.data.train_dataset], ["train", "train"])
        self.assertTrue(all(item.shuffle for item in config.data.train_dataset))
        self.assertEqual(config.data.valid_dataset[0].split, "test")
        self.assertFalse(config.data.valid_dataset[0].shuffle)

    def test_dataset_role_options_require_a_matching_source(self) -> None:
        namespace = build_parser().parse_args(
            ["sft", "--valid-dataset-split", "test"]
        )
        with self.assertRaisesRegex(ValueError, "require at least one"):
            build_sft_config(namespace)

    def test_deprecated_dataset_options_are_hidden_from_help(self) -> None:
        help_text = build_parser()._subparsers._group_actions[0].choices["sft"].format_help()
        self.assertIn("--train-dataset-split", help_text)
        self.assertIn("--eval-steps", help_text)
        self.assertNotIn("--dataset DATASET", help_text)
        self.assertNotIn("--eval-dataset EVAL_DATASET", help_text)
        self.assertNotIn("--no-train", help_text)
        self.assertNotIn("--no-eval", help_text)

    def test_cli_defaults_provide_a_runnable_sft_recipe(self) -> None:
        config = build_sft_config(build_parser().parse_args(["sft"]))

        self.assertEqual(config.model.name, "Qwen/Qwen3.5-4B")
        self.assertEqual(config.model.lora_rank, 32)
        self.assertEqual(config.data.train_dataset[0].source, "gsm8k")
        self.assertEqual(config.data.chat_template_kwargs["enable_thinking"], False)
        self.assertEqual(config.training.max_steps, 20)
        self.assertEqual(config.training.seed, 42)
        self.assertEqual(config.optimizer.scheduler.type, "linear")

    def test_new_dataset_options_populate_role_lists_and_default_to_hf(self) -> None:
        namespace = build_parser().parse_args(
            [
                "sft",
                "--train-dataset",
                "openai/gsm8k:main#10",
                "--train-dataset",
                "ms::AI-ModelScope/example#5",
                "--valid-dataset",
                "openai/gsm8k:main#2",
                "--test-dataset",
                "data/test.jsonl",
            ]
        )
        config = build_sft_config(namespace)

        self.assertEqual(config.data.default_hub, "huggingface")
        self.assertEqual(len(config.data.train_dataset), 2)
        self.assertEqual(config.data.train_dataset[0].source, "openai/gsm8k:main#10")
        self.assertEqual(config.data.train_dataset[1].source, "ms::AI-ModelScope/example#5")
        self.assertEqual(config.data.valid_dataset[0].source, "openai/gsm8k:main#2")
        self.assertEqual(config.data.test_dataset[0].source, "data/test.jsonl")

    def test_old_and_new_dataset_options_cannot_be_mixed(self) -> None:
        namespace = build_parser().parse_args(
            ["sft", "--dataset", "old.jsonl", "--train-dataset", "new.jsonl"]
        )
        with self.assertRaisesRegex(ValueError, "cannot both be set"):
            build_sft_config(namespace)

    def test_file_values_survive_omitted_cli_options(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_path = root / "config.yaml"
            config_path.write_text(
                """
model: {name: example/model, lora_rank: 4}
train_dataset: {path: data/train.jsonl}
training: {batch_size: 3, max_steps: 10}
optimizer: {learning_rate: 0.0001}
""",
                encoding="utf-8",
            )
            namespace = build_parser().parse_args(
                ["sft", "--config", str(config_path)]
            )

            settings = resolve_sft_settings(namespace)
            config = build_sft_config(namespace)

        self.assertEqual(
            settings["train_dataset"]["path"],
            str((root / "data/train.jsonl").resolve()),
        )
        self.assertEqual(config.training.batch_size, 3)
        self.assertEqual(config.training.max_steps, 10)
        self.assertEqual(config.optimizer.learning_rate, 0.0001)

    def test_explicit_cli_values_override_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "config.json"
            config_path.write_text(
                '{"model": {"name": "old/model"}, "training": {"max_steps": 10}}',
                encoding="utf-8",
            )
            namespace = build_parser().parse_args(
                [
                    "sft",
                    "--config",
                    str(config_path),
                    "--base-model",
                    "new/model",
                    "--max-steps",
                    "20",
                    "--dataset",
                    "hub/data",
                ]
            )
            config = build_sft_config(namespace)

        self.assertEqual(config.model.name, "new/model")
        self.assertEqual(config.training.max_steps, 20)
        self.assertEqual(config.train_dataset.path, "hub/data")

    def test_reporting_options_override_file_and_accept_none(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_path = root / "config.yaml"
            config_path.write_text(
                "reporting:\n"
                "  report_to: swanlab\n"
                "  run_name: file-run\n"
                "  log_dir: file-logs\n",
                encoding="utf-8",
            )
            namespace = build_parser().parse_args(
                [
                    "sft",
                    "--config",
                    str(config_path),
                    "--report-to",
                    "tensorboard",
                    "--run-name",
                    "cli-run",
                    "--log-dir",
                    "cli-logs",
                    "--logging-steps",
                    "5",
                    "--record-histograms",
                    "true",
                ]
            )
            config = build_sft_config(namespace)

            disabled = build_sft_config(
                build_parser().parse_args(
                    [
                        "sft",
                        "--config",
                        str(config_path),
                        "--report-to",
                        "none",
                    ]
                )
            )

        self.assertEqual(config.report_to, "tensorboard")
        self.assertEqual(config.run_name, "cli-run")
        self.assertEqual(config.log_dir, "cli-logs")
        self.assertEqual(config.logging_steps, 5)
        self.assertTrue(config.record_histograms)
        self.assertIsNone(disabled.report_to)
        self.assertEqual(disabled.run_name, "file-run")
        self.assertEqual(disabled.log_dir, str((root / "file-logs").resolve()))

    def test_invalid_reporting_option_is_rejected_by_parser(self) -> None:
        with self.assertRaises(SystemExit):
            build_parser().parse_args(["sft", "--report-to", "unknown"])

    def test_wandb_reporting_option_is_accepted_by_parser(self) -> None:
        config = build_sft_config(
            build_parser().parse_args(["sft", "--report-to", "wandb"])
        )
        self.assertEqual(config.report_to, "wandb")

    def test_no_record_histograms_overrides_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "config.yaml"
            config_path.write_text(
                "reporting: {record_histograms: true}\n",
                encoding="utf-8",
            )
            config = build_sft_config(
                build_parser().parse_args(
                    [
                        "sft",
                        "--config",
                        str(config_path),
                        "--record-histograms",
                        "false",
                    ]
                )
            )

        self.assertFalse(config.record_histograms)

    def test_positional_config_path_is_rejected(self) -> None:
        with self.assertRaises(SystemExit):
            build_parser().parse_args(["sft", "config.yaml"])

    def test_output_directory_selects_a_versioned_experiment_directory(self) -> None:
        exact = build_sft_config(
            build_parser().parse_args(
                ["sft", "--output-dir", "/workspace/run"]
            )
        )

        self.assertEqual(exact.output.output_dir, "/workspace/run")
        self.assertTrue(exact.output.enabled)
        self.assertTrue(exact.output.add_version)

    def test_output_root_and_output_toggle_are_not_cli_options(self) -> None:
        parser = build_parser()

        for option in ("--output-root", "--output-enabled", "--no-output"):
            with self.subTest(option=option), self.assertRaises(SystemExit):
                parser.parse_args(["sft", option, "false"])

    def test_automatic_output_uses_default_root(self) -> None:
        automatic = build_sft_config(build_parser().parse_args(["sft"]))

        self.assertIsNone(automatic.output.output_dir)
        self.assertTrue(automatic.output.enabled)


if __name__ == "__main__":
    unittest.main()
