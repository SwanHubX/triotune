"""Thin orchestration and offline behavior checks for the SFT CLI."""

import argparse
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from triotune.cli.main import main
from triotune.cli.sft import run
from triotune.trainer.sft.state import SFTState


class _FakeTrainer:
    instances = []

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.stop_after_step = None
        type(self).instances.append(self)

    async def train(self, *, stop_after_step: int | None = None) -> SFTState:
        self.stop_after_step = stop_after_step
        return SFTState(global_step=2, checkpoint_path="checkpoint://final")


class CLISFTTests(unittest.TestCase):
    def setUp(self) -> None:
        _FakeTrainer.instances.clear()

    def test_help_does_not_construct_a_service_client(self) -> None:
        with patch(
            "triotune.trainer.sft_trainer.trio.ServiceClient",
            side_effect=AssertionError("help must stay offline"),
        ):
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(["--help"]), 0)
                self.assertEqual(main(["sft", "--help"]), 0)

    @patch("triotune.cli.sft.load_dataset_bundle", side_effect=AssertionError("must not load"))
    @patch("triotune.cli.sft.SFTTrainer", side_effect=AssertionError("must not construct"))
    def test_periodic_evaluation_requires_validation_data(self, trainer, load_bundle) -> None:
        namespace = argparse.Namespace(
            base_model="example/model",
            train_dataset=["data.jsonl"],
            eval_steps=1,
            print_config=False,
            output_format="text",
        )
        with self.assertRaisesRegex(ValueError, "requires data.valid_dataset"):
            run(namespace)
        load_bundle.assert_not_called()
        trainer.assert_not_called()

    @patch("triotune.cli.sft.load_dataset_source", side_effect=([{"text": "ab"}], None))
    @patch("triotune.cli.sft.SFTTrainer", _FakeTrainer)
    def test_run_calls_only_the_public_train_coroutine(self, load_source) -> None:
        namespace = argparse.Namespace(
            base_model="example/model",
            dataset="data.jsonl",
            stop_after_step=2,
            print_config=False,
            output_format="json",
        )
        output = io.StringIO()
        errors = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            result = run(namespace)

        self.assertEqual(result, 0)
        self.assertEqual(load_source.call_count, 2)
        self.assertEqual(_FakeTrainer.instances[0].stop_after_step, 2)
        self.assertEqual(json.loads(output.getvalue())["global_step"], 2)
        self.assertNotIn("[INFO] Starting SFT", errors.getvalue())
        self.assertNotIn("[INFO] checkpoint_path", errors.getvalue())

    @patch("triotune.cli.sft.load_dataset_source", side_effect=([{"text": "ab"}], None))
    @patch("triotune.cli.sft.SFTTrainer", _FakeTrainer)
    def test_result_path_writes_state_without_polluting_json_stdout(self, load_source) -> None:
        with tempfile.TemporaryDirectory() as directory:
            result_path = Path(directory) / "nested" / "train_results.json"
            namespace = argparse.Namespace(
                base_model="example/model",
                dataset="data.jsonl",
                print_config=False,
                output_format="json",
                result_path=result_path,
            )
            output = io.StringIO()
            errors = io.StringIO()
            with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
                self.assertEqual(run(namespace), 0)

            self.assertEqual(json.loads(output.getvalue()), json.loads(result_path.read_text()))
            self.assertIn(
                f"[INFO:triotune] result: {result_path.resolve()}",
                errors.getvalue(),
            )

    @patch("triotune.cli.sft.SFTTrainer", side_effect=AssertionError("must not construct"))
    def test_print_config_stops_before_trainer_construction(self, trainer) -> None:
        namespace = argparse.Namespace(
            base_model="example/model",
            dataset="data.jsonl",
            print_config=True,
            output_format="text",
        )
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(run(namespace), 0)
        self.assertIn("example/model", output.getvalue())
        trainer.assert_not_called()


if __name__ == "__main__":
    unittest.main()
