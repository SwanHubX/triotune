"""Replayability and normalization checks for reusable dataset sources."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from triotune.api.cli_args import DatasetConfig, SFTConfig
from triotune.dataset.sources import load_dataset_bundle, load_dataset_source, load_registered_dataset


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


class ImageDatasetSourceTests(unittest.TestCase):
    def messages(self, source="images/a.png"):
        return [{"from": "observation", "tool_call_id": "call_1", "value": [
            {"type": "text", "text": "before"},
            {"type": "image_url", "image_url": {"url": source}},
            {"type": "text", "text": "after"},
        ]}]

    def test_messages_pairs_preference_and_prompt_preserve_fields(self):
        rows = [
            {"messages": self.messages()},
            {"prompt": self.messages(), "completion": [{"from": "gpt", "value": "A"}]},
            {"prompt": self.messages(), "chosen": "good", "rejected": "bad"},
            {"query": self.messages()},
        ]
        for row in rows:
            row["answer"] = {"task": 3}
            original = copy.deepcopy(row)
            with self.subTest(keys=list(row)), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "train.jsonl"
                path.write_text(json.dumps(row) + "\n", encoding="utf-8")
                retained = load_registered_dataset(str(path), include_source_rows=True)
                loaded = load_registered_dataset(str(path))
                result = loaded.data[0]
                key = "prompt" if "completion" in row else "messages"
                message = result[key][0]
                self.assertEqual(message["role"], "tool")
                self.assertEqual(message["tool_call_id"], "call_1")
                content = message["content"]
                self.assertEqual([b["type"] for b in content], ["text", "image", "text"])
                self.assertEqual(content[1]["image"], str(Path(directory) / "images/a.png"))
                self.assertEqual(result["answer"], row["answer"])
                self.assertEqual(retained.data[0]["_triotune_source_row"]["fields"], original)
                self.assertEqual(row, original)

    def test_recursive_directory_uses_each_file_base_after_column_mapping(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, suffix in (("a", ".jsonl"), ("b/nested", ".json")):
                folder = root / name
                folder.mkdir(parents=True)
                payload = {"dialogue": self.messages(), "answer": name}
                document = [payload] if suffix == ".json" else payload
                (folder / ("train" + suffix)).write_text(json.dumps(document), encoding="utf-8")
            loaded = load_registered_dataset({"source": str(root), "columns": {"dialogue": "messages"}},
                                             base_dir="/must/not/override/file/context")
            self.assertEqual(len(loaded.data), 2)
            for row in loaded.data:
                self.assertEqual(row["messages"][0]["content"][1]["image"],
                                 str(root / row["answer"] / "images/a.png"))
                self.assertFalse(any(key.startswith("_triotune") for key in row))

    def test_invalid_image_row_has_file_line_message_and_block_context(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.jsonl"
            invalid = {"messages": [{"role": "user", "content": [{"type": "image_url", "image": "secret"}]}]}
            path.write_text(json.dumps({"text": "valid"}) + "\n\n" + json.dumps(invalid))
            with self.assertRaisesRegex(ValueError, r"train.jsonl:3.messages\[0\].content\[0\]"):
                load_registered_dataset(str(path))
            loaded = load_registered_dataset(str(path), strict=False)
            self.assertEqual(loaded.data, [{"text": "valid"}])
            self.assertEqual(loaded.provenance.filtered_rows, 1)

    def test_hub_relative_images_need_base_and_bundle_passes_media_context(self):
        row = {"messages": self.messages(), "answer": "retained"}
        original = copy.deepcopy(row)
        with patch("triotune.dataset.sources._load_hugging_face", return_value=[row]):
            with self.assertRaisesRegex(ValueError, "absolute base_dir"):
                load_registered_dataset("org/image-data")
            config = SFTConfig(data={"train_dataset": ["org/image-data"], "media": {"base_dir": "/media"}})
            bundle = load_dataset_bundle(config.data)
            self.assertEqual(bundle.train[0]["messages"][0]["content"][1]["image"], "/media/images/a.png")
            self.assertEqual(row, original)

    def test_huggingface_map_handles_arrow_null_fields_and_keeps_source_data(self):
        from datasets import Dataset

        row = {"messages": [{"role": "user", "content": [
            {"type": "text", "text": "Q"},
            {"type": "image_url", "image_url": {"url": "https://example.org/a.png"}},
        ]}], "answer": "A"}
        dataset = Dataset.from_list([row])
        with patch("triotune.dataset.sources._load_hugging_face", return_value=dataset):
            loaded = load_registered_dataset("org/image-data")
        result = loaded.data[0]
        self.assertEqual(result["answer"], "A")
        self.assertEqual(result["messages"][0]["content"][1]["image"], "https://example.org/a.png")
        self.assertEqual(dataset[0]["messages"][0]["content"][1]["type"], "image_url")
        from triotune.dataset import load_rows
        self.assertEqual(list(load_rows(loaded.data))[0]["answer"], "A")


if __name__ == "__main__":
    unittest.main()
