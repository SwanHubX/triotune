"""PEFT adapter build tests with local tensor fixtures."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tests.weights_fixtures import write_adapter
from triotune.weights import WeightsBuildError
from triotune.weights import adapter as weights_adapter


class AdapterBuildTests(unittest.TestCase):
    """Ensure PEFT adapters are copied only after config and tensor validation."""

    def test_writes_standard_peft_files_and_canonical_base_id(self):
        import torch

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            base, adapter, output = root / "base", root / "adapter", root / "output"
            base.mkdir()
            (base / "config.json").write_text('{"model_type":"qwen3"}', encoding="utf-8")
            write_adapter(
                adapter,
                {
                    "base_model.model.model.layers.0.q_proj.lora_A.weight": torch.ones((2, 2)),
                    "base_model.model.model.layers.0.q_proj.lora_B.weight": torch.ones((2, 2)),
                },
                model="Qwen/Qwen3.5-4B:peft:256k",
            )
            with patch.object(weights_adapter, "resolve_huggingface_model", return_value=base):
                built = weights_adapter.build_lora_adapter(
                    base_model="Qwen/Qwen3.5-4B:peft:256k",
                    adapter_path=adapter,
                    output_path=output,
                )
            config = json.loads((built / "adapter_config.json").read_text(encoding="utf-8"))
            self.assertEqual(config["base_model_name_or_path"], "Qwen/Qwen3.5-4B")
            self.assertEqual(
                (built / "adapter_model.safetensors").read_bytes(),
                (adapter / "adapter_model.safetensors").read_bytes(),
            )

    def test_rejects_wrong_base_or_missing_tensor_pair_before_copying(self):
        import torch

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            base, adapter, output = root / "base", root / "adapter", root / "output"
            base.mkdir()
            (base / "config.json").write_text('{"model_type":"qwen3"}', encoding="utf-8")
            prefix = "base_model.model.model.layers.0.q_proj"
            lora_a = {f"{prefix}.lora_A.weight": torch.eye(2)}
            pair = {**lora_a, f"{prefix}.lora_B.weight": torch.eye(2)}
            for model, tensors, message in (
                ("Qwen/Qwen3.8-27B", pair, "does not match"),
                ("Qwen/Qwen3.5-4B", lora_a, "complete LoRA A/B pairs"),
            ):
                with self.subTest(message=message):
                    write_adapter(adapter, tensors, model=model)
                    with (
                        patch.object(weights_adapter, "resolve_huggingface_model", return_value=base),
                        self.assertRaisesRegex(WeightsBuildError, message),
                    ):
                        weights_adapter.build_lora_adapter(
                            base_model="Qwen/Qwen3.5-4B", adapter_path=adapter, output_path=output
                        )
                    self.assertFalse(output.exists())
