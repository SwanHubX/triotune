"""Dataset registry, provider routing and normalization contracts."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from triotune.api.cli_args import DatasetConfig, SFTConfig
from triotune.dataset import (
    load_dataset_bundle,
    load_dataset_registry,
    load_registered_dataset,
    parse_dataset_reference,
)


class DatasetRegistryTests(unittest.TestCase):
    def test_mmlu_is_visible_only_in_the_evaluation_registry(self):
        registry = load_dataset_registry()
        self.assertIsNone(registry.find("mmlu"))
        self.assertIsNone(registry.find("cais/mmlu"))
        evaluation_registry = load_dataset_registry(include_eval_only=True)
        self.assertIs(evaluation_registry.find("mmlu"), evaluation_registry.find("cais/mmlu"))
        self.assertEqual(evaluation_registry.find("mmlu").default_split, "test")
        self.assertEqual(evaluation_registry.find("gsm8k").default_split, "train")

    def test_default_gsm8k_alias_uses_huggingface_main_and_response_format(self) -> None:
        with patch(
            "triotune.dataset.sources._load_hugging_face",
            return_value=[{"question": "1 + 1?", "answer": "2"}],
        ):
            loaded = load_registered_dataset("gsm8k")

        self.assertEqual(loaded.provenance.provider, "huggingface")
        self.assertEqual(loaded.provenance.dataset_id, "openai/gsm8k")
        self.assertEqual(loaded.provenance.subset, "main")
        self.assertEqual(loaded.data[0]["prompt"], "1 + 1?")
        self.assertEqual(loaded.data[0]["completion"], "2")

    def test_compact_syntax_defaults_to_huggingface_and_parses_modelscope(self) -> None:
        default = parse_dataset_reference("openai/gsm8k:main#10")
        modelscope = parse_dataset_reference("ms::AI-ModelScope/example#5")

        self.assertEqual(default.hub, "huggingface")
        self.assertEqual(default.source, "openai/gsm8k")
        self.assertEqual(default.subset, "main")
        self.assertEqual(default.sample, 10)
        self.assertEqual(modelscope.hub, "modelscope")
        self.assertEqual(modelscope.sample, 5)

    def test_local_alpaca_rows_are_normalized_and_sampled(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.jsonl"
            path.write_text(
                "\n".join(
                    json.dumps({"instruction": f"Q{i}", "input": "ctx", "output": f"A{i}"})
                    for i in range(3)
                )
                + "\n",
                encoding="utf-8",
            )
            loaded = load_registered_dataset(f"{path}#2")

        self.assertEqual(len(loaded.data), 2)
        self.assertEqual(loaded.data[0]["prompt"], "Q0\n\nctx")
        self.assertEqual(loaded.data[0]["completion"], "A0")
        self.assertEqual(loaded.provenance.provider, "local")
        self.assertEqual(loaded.provenance.rows, 2)

    def test_registered_alias_selects_hf_by_default_and_ms_with_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            info = Path(directory) / "dataset_info.json"
            info.write_text(
                json.dumps(
                    [
                        {
                            "dataset_name": "example_alias",
                            "hf_dataset_id": "org/hf-example",
                            "ms_dataset_id": "org/ms-example",
                            "format": "response",
                            "columns": {"question": "query", "answer": "response"},
                        }
                    ]
                ),
                encoding="utf-8",
            )
            registry = load_dataset_registry([str(info)])
            with (
                patch(
                    "triotune.dataset.sources._load_hugging_face",
                    return_value=[{"question": "Q", "answer": "A"}],
                ) as hf,
                patch(
                    "triotune.dataset.sources._load_modelscope",
                    return_value=[{"question": "Q", "answer": "A"}],
                ) as ms,
            ):
                default = load_registered_dataset("example_alias", registry=registry)
                explicit = load_registered_dataset("ms::example_alias", registry=registry)

        hf.assert_called_once()
        ms.assert_called_once()
        self.assertEqual(default.provenance.dataset_id, "org/hf-example")
        self.assertEqual(default.provenance.provider, "huggingface")
        self.assertEqual(explicit.provenance.dataset_id, "org/ms-example")
        self.assertEqual(explicit.provenance.provider, "modelscope")
        self.assertEqual(default.data[0]["prompt"], "Q")
        self.assertEqual(default.data[0]["completion"], "A")

    def test_modelscope_only_alias_requires_explicit_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            info = Path(directory) / "dataset_info.json"
            info.write_text(
                json.dumps([{"dataset_name": "ms_only", "ms_dataset_id": "org/data"}]),
                encoding="utf-8",
            )
            registry = load_dataset_registry([str(info)])
            with self.assertRaisesRegex(ValueError, "use 'ms::ms_only'"):
                load_registered_dataset("ms_only", registry=registry)

    def test_bundle_keeps_train_validation_and_test_roles_separate(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = {}
            for role in ("train", "valid", "test"):
                path = root / f"{role}.jsonl"
                path.write_text(json.dumps({"text": role}) + "\n", encoding="utf-8")
                paths[role] = str(path)
            config = SFTConfig(
                data={
                    "train_dataset": [paths["train"]],
                    "valid_dataset": [paths["valid"]],
                    "test_dataset": [paths["test"]],
                }
            )
            bundle = load_dataset_bundle(config.data)

        self.assertEqual(bundle.train[0]["text"], "train")
        self.assertEqual(bundle.validation[0]["text"], "valid")
        self.assertEqual(bundle.test[0]["text"], "test")
        self.assertEqual(bundle.provenance["validation"][0].role, "validation")

    def test_explicit_validation_conflicts_with_split_ratio(self) -> None:
        with self.assertRaisesRegex(ValueError, "cannot both be set"):
            SFTConfig(
                data={
                    "train_dataset": ["org/train"],
                    "valid_dataset": ["org/valid"],
                    "split_dataset_ratio": 0.1,
                }
            )

    def test_deprecated_path_maps_to_source(self) -> None:
        with self.assertWarns(DeprecationWarning):
            config = DatasetConfig(path="data.jsonl", max_examples=3)
        self.assertEqual(config.source, "data.jsonl")
        self.assertEqual(config.sample, 3)


if __name__ == "__main__":
    unittest.main()
