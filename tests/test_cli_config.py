"""Configuration precedence and path semantics for the SFT CLI."""

import tempfile
import unittest
from pathlib import Path

from triotune.cli.config import build_sft_config, resolve_sft_settings
from triotune.cli.main import build_parser


class CLIConfigTests(unittest.TestCase):
    def test_sampler_export_options_enable_final_only_export(self) -> None:
        parser = build_parser()
        default = build_sft_config(parser.parse_args(["sft"])).checkpoint.sampler
        self.assertFalse(default.enabled)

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
            build_parser().parse_args(["sft", "--report-to", "wandb"])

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

    def test_output_directory_selects_an_exact_run_directory(self) -> None:
        exact = build_sft_config(
            build_parser().parse_args(
                ["sft", "--output-dir", "/workspace/run"]
            )
        )

        self.assertEqual(exact.output.output_dir, "/workspace/run")
        self.assertIsNone(exact.output.root_dir)
        self.assertTrue(exact.output.enabled)

    def test_output_root_and_output_toggle_are_not_cli_options(self) -> None:
        parser = build_parser()

        for option in ("--output-root", "--output-enabled", "--no-output"):
            with self.subTest(option=option), self.assertRaises(SystemExit):
                parser.parse_args(["sft", option, "false"])

    def test_automatic_output_uses_default_root(self) -> None:
        automatic = build_sft_config(build_parser().parse_args(["sft"]))

        self.assertIsNone(automatic.output.output_dir)
        self.assertIsNone(automatic.output.root_dir)
        self.assertTrue(automatic.output.enabled)


if __name__ == "__main__":
    unittest.main()
