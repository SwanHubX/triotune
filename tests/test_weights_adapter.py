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

    def test_qwen4_exports_fused_peft_factors_with_the_original_expert_deltas(self):
        import torch
        from safetensors.torch import load_file

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            base, adapter, output = root / "base", root / "adapter", root / "output"
            base.mkdir()
            (base / "config.json").write_text(json.dumps({
                "model_type": "qwen4_moe",
                "text_config": {"num_experts": 3, "hidden_size": 5, "moe_intermediate_size": 2, "num_hidden_layers": 1},
            }))
            parent = "model.language_model.layers.0.mlp.experts"
            source = f"base_model.model.{parent}"
            gate_a = torch.arange(1, 6).reshape(1, 1, 5).float()
            gate_b = torch.arange(1, 7).reshape(3, 2, 1).float()
            up_a = torch.arange(1, 11).reshape(1, 2, 5).float()
            up_b = torch.arange(1, 13).reshape(3, 2, 2).float()
            down_a = torch.arange(1, 13).reshape(3, 2, 2).float()
            down_b = torch.arange(1, 11).reshape(1, 5, 2).float()
            write_adapter(adapter, {
                f"{source}.w1.lora_A.weight": gate_a,
                f"{source}.w1.lora_B.weight": gate_b,
                f"{source}.w2.lora_A.weight": down_a,
                f"{source}.w2.lora_B.weight": down_b,
                f"{source}.w3.lora_A.weight": up_a,
                f"{source}.w3.lora_B.weight": up_b,
            }, model="Qwen/Qwen4-35B-A3B")
            config_path = adapter / "adapter_config.json"
            config = json.loads(config_path.read_text())
            config.update(
                trio_moe_format="vllm_shared_outer_v1", target_modules=[f"{parent}.w{i}" for i in (1, 2, 3)],
                rank_pattern={f"{parent}.w1": 1}, alpha_pattern={f"{parent}.w1": 3},
            )
            config_path.write_text(json.dumps(config))
            with patch.object(weights_adapter, "resolve_huggingface_model", return_value=base) as resolve:
                converted = weights_adapter.build_lora_adapter(
                    base_model="Qwen/Qwen4-35B-A3B", adapter_path=adapter, output_path=output,
                )
            resolve.assert_called_once_with("Qwen/Qwen4-35B-A3B", config_only=True)
            settings = json.loads((converted / "adapter_config.json").read_text())
            self.assertEqual(settings["target_modules"], [])
            self.assertEqual(settings["target_parameters"], [f"{parent}.down_proj", f"{parent}.gate_up_proj"])
            self.assertNotIn("trio_moe_format", settings)
            tensors = load_file(str(converted / "adapter_model.safetensors"))
            self.assertEqual(len(tensors), 4)

            # Decode PEFT's published tensor layout and check every expert.
            for name, prefix, expected in (
                ("gate_up_proj", f"{source}.base_layer", torch.cat((gate_b @ gate_a * 3, up_b @ up_a * 2), dim=1)),
                ("down_proj", source, down_b @ down_a * 2),
            ):
                key = f"{parent}.{name}"
                rank = settings["rank_pattern"][key]
                scale = settings["alpha_pattern"][key] / rank
                a = tensors[f"{prefix}.lora_A.weight"].reshape(3, rank, -1)
                b = tensors[f"{prefix}.lora_B.weight"].reshape(-1, rank, 3).permute(2, 0, 1)
                torch.testing.assert_close((b @ a) * scale, expected, rtol=0, atol=0)

            config["trio_moe_format"] = "unknown"
            config_path.write_text(json.dumps(config))
            unsupported = root / "unsupported"
            with (
                patch.object(weights_adapter, "resolve_huggingface_model", return_value=base),
                self.assertRaisesRegex(WeightsBuildError, "Unsupported PyTRIO Qwen4 expert adapter layout"),
            ):
                weights_adapter.build_lora_adapter(
                    base_model="Qwen/Qwen4-35B-A3B", adapter_path=adapter, output_path=unsupported,
                )
            self.assertFalse(unsupported.exists())
