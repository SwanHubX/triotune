"""Configuration precedence and path semantics for the SFT CLI."""

import argparse
import tempfile
import unittest
from pathlib import Path

from triotune.cli.config import build_sft_config, resolve_sft_settings
from triotune.cli.main import build_parser


class CLIConfigTests(unittest.TestCase):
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
            namespace = build_parser().parse_args(["sft", str(config_path)])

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
                    ["sft", str(config_path), "--no-record-histograms"]
                )
            )

        self.assertFalse(config.record_histograms)

    def test_duplicate_config_spellings_are_rejected(self) -> None:
        namespace = argparse.Namespace(config_path=Path("one.yaml"), config=Path("two.yaml"))
        with self.assertRaisesRegex(ValueError, "either positionally"):
            resolve_sft_settings(namespace)

    def test_output_options_override_automatic_defaults(self) -> None:
        namespace = build_parser().parse_args(
            [
                "sft",
                "--base-model",
                "example/model",
                "--dataset",
                "data.jsonl",
                "--output-dir",
                "/workspace/run",
                "--output-root",
                "/workspace/runs",
                "--no-output",
            ]
        )

        with self.assertRaisesRegex(ValueError, "cannot both be set"):
            build_sft_config(namespace)

    def test_output_directory_and_root_have_distinct_routes(self) -> None:
        exact = build_sft_config(
            build_parser().parse_args(
                ["sft", "--output-dir", "/workspace/run"]
            )
        )
        automatic = build_sft_config(
            build_parser().parse_args(
                ["sft", "--output-root", "/workspace/runs", "--no-output"]
            )
        )

        self.assertEqual(exact.output.output_dir, "/workspace/run")
        self.assertIsNone(exact.output.root_dir)
        self.assertEqual(automatic.output.root_dir, "/workspace/runs")
        self.assertIsNone(automatic.output.output_dir)
        self.assertFalse(automatic.output.enabled)


if __name__ == "__main__":
    unittest.main()
