"""Replayability and normalization checks for reusable dataset sources."""

import json
import tempfile
import unittest
from pathlib import Path

from triotune.api.cli_args import DatasetConfig
from triotune.dataset.sources import load_dataset_source


class DatasetSourceTests(unittest.TestCase):
    def test_jsonl_alpaca_rows_become_prompt_completion_rows(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.jsonl"
            path.write_text(
                json.dumps({"instruction": "Answer", "input": "2 + 2", "output": "4"})
                + "\n",
                encoding="utf-8",
            )
            rows = load_dataset_source(DatasetConfig(path=str(path)))

        self.assertEqual(list(rows)[0]["prompt"], "Answer\n\n2 + 2")
        self.assertEqual(list(rows)[0]["completion"], "4")

    def test_json_split_shuffle_and_limit_are_replayable(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.json"
            path.write_text(
                json.dumps({"train": [{"text": str(index)} for index in range(5)]}),
                encoding="utf-8",
            )
            rows = load_dataset_source(
                DatasetConfig(
                    path=str(path),
                    split="train",
                    shuffle=True,
                    seed=7,
                    max_examples=3,
                )
            )

        self.assertEqual(list(rows), list(rows))
        self.assertEqual(len(list(rows)), 3)

    def test_missing_local_file_has_a_direct_error(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_dataset_source(DatasetConfig(path="missing.jsonl"))


if __name__ == "__main__":
    unittest.main()
