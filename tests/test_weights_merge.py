"""Numerical and failure tests for LoRA model merging."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

from tests.weights_fixtures import write_adapter
from triotune.weights import WeightsBuildError, merge


class MergeApiTests(unittest.TestCase):
    """Verify numerical dense and expert LoRA merges on tiny safe fixtures."""

    def _run_merge(
        self, base: Path, adapter: Path, output: Path, *, strategy: str = "shard",
        show_progress: bool = False,
    ) -> None:
        merge.build_hf_model(
            base_model=str(base), adapter_path=adapter, output_path=output,
            dtype="float32", merge_strategy=strategy, show_progress=show_progress,
        )

    def test_dense_merge_applies_scaled_delta_and_preserves_sidecars(self):
        import torch
        from safetensors.torch import load_file, save_file

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            base, adapter, output = root / "base", root / "adapter", root / "merged"
            base.mkdir()
            (base / "config.json").write_text('{"model_type":"qwen3"}', encoding="utf-8")
            sidecars = {
                "tokenizer.json": "{}",
                "chat_template.jinja": "{{ messages }}",
                "processor_config.json": "{}",
                "generation_config.json": "{}",
            }
            for name, content in sidecars.items():
                (base / name).write_text(content, encoding="utf-8")
            module = "model.layers.0.q_proj"
            weight = f"{module}.weight"
            save_file({weight: torch.ones((2, 2))}, str(base / "model.safetensors"))
            write_adapter(adapter, {
                f"base_model.model.{module}.lora_A.weight": torch.tensor([[1., 2.], [3., 4.]]),
                f"base_model.model.{module}.lora_B.weight": torch.tensor([[1., 0.], [0., 2.]]),
            })

            self._run_merge(base, adapter, output)

            # Expected values are computed by hand from W + (B @ A) * (4 / 2).
            result = load_file(str(output / "model.safetensors"))[weight]
            torch.testing.assert_close(result, torch.tensor([[3., 5.], [13., 17.]]))
            for name, content in sidecars.items():
                self.assertEqual((output / name).read_text(encoding="utf-8"), content)

    def test_qwen35_tied_head_is_saved_separately_from_input_embeddings(self):
        import torch
        from safetensors.torch import load_file, save_file

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            base, adapter, output = root / "base", root / "adapter", root / "merged"
            base.mkdir()
            config = {
                "model_type": "qwen3_5",
                "tie_word_embeddings": True,
                "text_config": {"tie_word_embeddings": True},
            }
            (base / "config.json").write_text(json.dumps(config), encoding="utf-8")
            embedding_key = "model.language_model.embed_tokens.weight"
            shard = "model-00001-of-00001.safetensors"
            index = "model.safetensors.index.json"
            embedding = torch.tensor([[1., 2.], [3., 4.]])
            save_file({embedding_key: embedding}, str(base / shard))
            (base / index).write_text(json.dumps({"weight_map": {embedding_key: shard}}), encoding="utf-8")
            write_adapter(adapter, {
                "base_model.model.lm_head.lora_A.weight": torch.eye(2),
                "base_model.model.lm_head.lora_B.weight": torch.eye(2),
            })

            self._run_merge(base, adapter, output, strategy="auto")

            tensors = load_file(str(output / shard))
            torch.testing.assert_close(tensors[embedding_key], embedding)
            torch.testing.assert_close(tensors["lm_head.weight"], embedding + 2 * torch.eye(2))
            self.assertEqual(json.loads((output / index).read_text())["weight_map"], {
                embedding_key: shard,
                "lm_head.weight": shard,
            })
            merged_config = json.loads((output / "config.json").read_text())
            self.assertFalse(merged_config["tie_word_embeddings"])
            self.assertFalse(merged_config["text_config"]["tie_word_embeddings"])
            self.assertEqual(json.loads((base / "config.json").read_text()), config)

    def test_moe_merge_updates_every_expert_projection_across_shards(self):
        import torch
        from safetensors.torch import load_file, save_file

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            base, adapter, output = root / "base", root / "adapter", root / "merged"
            base.mkdir()
            (base / "config.json").write_text('{"model_type":"qwen4_moe"}', encoding="utf-8")
            weight_map = {}
            adapter_tensors = {}
            expected = {}
            # Synthetic, individually named experts exercise merge coverage.
            # Each projection has a different delta so a swapped key cannot pass.
            for expert in range(2):
                shard = f"model-{expert + 1:05d}-of-00002.safetensors"
                base_tensors = {}
                for index, projection in enumerate(("gate_proj", "up_proj", "down_proj"), 1):
                    module = f"model.layers.0.mlp.experts.{expert}.{projection}"
                    weight = f"{module}.weight"
                    value = expert * 3 + index
                    base_tensors[weight] = torch.zeros((2, 2))
                    weight_map[weight] = shard
                    adapter_tensors[f"base_model.model.{module}.lora_A.weight"] = torch.eye(2)
                    adapter_tensors[f"base_model.model.{module}.lora_B.weight"] = torch.full((2, 2), float(value))
                    expected[weight] = torch.full((2, 2), float(2 * value))
                save_file(base_tensors, str(base / shard))
            index_file = "model.safetensors.index.json"
            (base / index_file).write_text(json.dumps({"weight_map": weight_map}), encoding="utf-8")
            write_adapter(adapter, adapter_tensors, model="Qwen/Qwen4-35B-A3B")

            progress = io.StringIO()
            with redirect_stderr(progress):
                self._run_merge(base, adapter, output, strategy="auto", show_progress=True)

            written = sum((output / shard).stat().st_size for shard in set(weight_map.values()))
            self.assertIn("Merging LoRA shards", progress.getvalue())
            self.assertIn("2/2", progress.getvalue())
            self.assertIn(f"{written:,} B written", progress.getvalue())
            self.assertEqual(json.loads((output / index_file).read_text())["weight_map"], weight_map)
            result = {}
            for shard in set(weight_map.values()):
                result.update(load_file(str(output / shard)))
            self.assertEqual(set(result), set(expected))
            for weight, tensor in expected.items():
                with self.subTest(weight=weight):
                    torch.testing.assert_close(result[weight], tensor)

    def test_qwen4_merges_packed_pytrio_experts_and_dense_overrides_across_shards(self):
        import torch
        from safetensors.torch import load_file, save_file

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            base, adapter, output = root / "base", root / "adapter", root / "merged"
            base.mkdir()
            (base / "config.json").write_text('{"model_type":"qwen4_moe"}', encoding="utf-8")
            # Native Qwen4 export needs both its tokenizer code and vocabulary.
            for name in ("encoding_qwen4.py", "tokenization_qwen4.py", "tiktoken.model",
                         "video_preprocessor_config.json", "tokenizer-compat/tokenizer.json"):
                path = base / name
                path.parent.mkdir(exist_ok=True)
                path.write_text(name, encoding="utf-8")

            module = "model.language_model.layers.0"
            experts = f"{module}.mlp.experts"
            dense = f"{module}.linear_attn.in_proj_qkv"
            gate_up_key, down_key = f"{experts}.gate_up_proj", f"{experts}.down_proj"
            dense_key = f"{dense}.weight"
            first, second = "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"
            weight_map = {gate_up_key: first, down_key: second, dense_key: second}
            index = "model.safetensors.index.json"
            (base / index).write_text(json.dumps({"weight_map": weight_map}), encoding="utf-8")

            # Nine experts cross the application batch boundary. Use a base
            # value between BF16 representable values to check cast timing.
            gate_up = torch.full((9, 4, 3), 1.002)
            down = torch.full((9, 3, 2), 0.75)
            dense_weight = torch.eye(3)
            save_file({gate_up_key: gate_up}, str(base / first))
            save_file({down_key: down, dense_key: dense_weight}, str(base / second))
            adapter_tensors = {}
            factors = {
                "w1": (torch.ones((1, 2, 3)), torch.arange(1, 37).reshape(9, 2, 2).float() * 0.00025),
                "w3": (torch.full((1, 2, 3), -0.5), torch.arange(37, 73).reshape(9, 2, 2).float() * 0.00025),
                "w2": (torch.arange(1, 37).reshape(9, 2, 2).float() * 0.01, torch.full((1, 3, 2), 0.5)),
            }
            for projection, (a, b) in factors.items():
                adapter_tensors[f"base_model.model.{experts}.{projection}.lora_A.weight"] = a
                adapter_tensors[f"base_model.model.{experts}.{projection}.lora_B.weight"] = b
            dense_a = torch.tensor([[1., 2., 3.]])
            dense_b = torch.tensor([[1.], [2.], [3.]])
            adapter_tensors[f"base_model.model.{dense}.lora_A.weight"] = dense_a
            adapter_tensors[f"base_model.model.{dense}.lora_B.weight"] = dense_b
            write_adapter(adapter, adapter_tensors, model="Qwen/Qwen4-35B-A3B")
            config_path = adapter / "adapter_config.json"
            config = json.loads(config_path.read_text())
            config.update(trio_moe_format="vllm_shared_outer_v1",
                          rank_pattern={dense: 1}, alpha_pattern={dense: 3})
            config_path.write_text(json.dumps(config), encoding="utf-8")

            merge.build_ms_model(base_model=str(base), adapter_path=adapter, output_path=output)

            def delta(projection, expert):
                a, b = factors[projection]
                return (b[0 if b.shape[0] == 1 else expert] @ a[0 if a.shape[0] == 1 else expert]) * 2

            merged_gate_up = load_file(str(output / first))[gate_up_key]
            merged_second = load_file(str(output / second))
            for expert in range(9):
                expected = gate_up[expert] + torch.cat((delta("w1", expert), delta("w3", expert)))
                torch.testing.assert_close(merged_gate_up[expert], expected.bfloat16(), atol=0, rtol=0)
                expected = down[expert] + delta("w2", expert)
                torch.testing.assert_close(merged_second[down_key][expert], expected.bfloat16(), atol=0, rtol=0)
            torch.testing.assert_close(merged_second[dense_key], (dense_weight + 3 * dense_b @ dense_a).bfloat16())
            torch.testing.assert_close(load_file(str(base / first))[gate_up_key], gate_up)
            self.assertEqual(json.loads((output / index).read_text())["weight_map"], weight_map)
            for name in ("encoding_qwen4.py", "tokenization_qwen4.py", "tiktoken.model",
                         "video_preprocessor_config.json", "tokenizer-compat/tokenizer.json"):
                self.assertEqual((output / name).read_text(), name)

    def test_qwen4_rejects_invalid_expert_layouts_without_leaving_output(self):
        import torch
        from safetensors.torch import save_file

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            base, adapter, output = root / "base", root / "adapter", root / "merged"
            base.mkdir()
            (base / "config.json").write_text('{"model_type":"qwen4_moe"}', encoding="utf-8")
            prefix = "model.language_model.layers.0.mlp.experts"
            save_file({f"{prefix}.gate_up_proj": torch.zeros((3, 4, 3))}, str(base / "model.safetensors"))
            a = torch.ones((1, 2, 3))
            for projection, b, strategy, message in (
                ("w1", torch.ones((2, 2, 2)), "shard", "expert LoRA shapes"),
                ("w1", torch.ones((1, 2, 2)), "auto", "expert LoRA shapes"),
                ("w2", torch.ones((3, 3, 2)), "shard", "No Qwen4 expert tensor"),
            ):
                with self.subTest(projection=projection, shape=tuple(b.shape), strategy=strategy):
                    write_adapter(adapter, {
                        f"base_model.model.{prefix}.{projection}.lora_A.weight": a,
                        f"base_model.model.{prefix}.{projection}.lora_B.weight": b,
                    }, model="Qwen/Qwen4-35B-A3B")
                    with self.assertRaisesRegex(WeightsBuildError, message):
                        self._run_merge(base, adapter, output, strategy=strategy)
                    self.assertEqual(set(root.iterdir()), {base, adapter})

            transformers = ModuleType("transformers")
            transformers.CONFIG_MAPPING = {}
            with patch.dict("sys.modules", {"transformers": transformers}):
                with self.assertRaisesRegex(WeightsBuildError, "runtime with qwen4_moe support"):
                    self._run_merge(base, adapter, output, strategy="full")
            self.assertFalse(output.exists())

    def test_full_strategy_writes_one_unindexed_safe_tensor_file(self):
        import torch
        from safetensors.torch import save_file

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            base, adapter, output = root / "base", root / "adapter", root / "merged"
            base.mkdir()
            (base / "config.json").write_text('{"model_type":"qwen3"}', encoding="utf-8")
            save_file({"model.layers.0.q_proj.weight": torch.zeros((2, 2))}, str(base / "model.safetensors"))
            write_adapter(
                adapter,
                {
                    "base_model.model.model.layers.0.q_proj.lora_A.weight": torch.ones((2, 2)),
                    "base_model.model.model.layers.0.q_proj.lora_B.weight": torch.ones((2, 2)),
                },
            )
            parameter = torch.nn.Parameter(torch.zeros((2, 2)))

            class TinyModel:
                def named_parameters(self):
                    return [("model.layers.0.q_proj.weight", parameter)]

                def save_pretrained(self, directory, *, safe_serialization):
                    if not safe_serialization:
                        raise AssertionError("Full merge must save safetensors.")
                    save_file(
                        {"model.layers.0.q_proj.weight": parameter.detach()},
                        str(Path(directory) / "model.safetensors"),
                    )

            transformers = ModuleType("transformers")
            transformers.AutoModel = SimpleNamespace(
                from_pretrained=Mock(return_value=TinyModel())
            )
            with patch.dict("sys.modules", {"transformers": transformers}):
                self._run_merge(base, adapter, output, strategy="full")
            self.assertEqual([path.name for path in output.glob("model*.safetensors")], ["model.safetensors"])
            self.assertEqual(parameter[0, 0].item(), 4)

    def test_qwen35_full_merge_keeps_original_input_embedding(self):
        import torch
        from safetensors.torch import load_file, save_file

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            base, adapter, output = root / "base", root / "adapter", root / "merged"
            base.mkdir()
            data = torch.tensor([[1., 2.], [3., 4.]])
            embedding = "model.language_model.embed_tokens.weight"
            (base / "config.json").write_text('{"model_type":"qwen3_5","tie_word_embeddings":true}')
            save_file({embedding: data}, str(base / "model.safetensors"))
            write_adapter(adapter, {
                "base_model.model.lm_head.lora_A.weight": torch.eye(2),
                "base_model.model.lm_head.lora_B.weight": torch.eye(2),
            })
            tied = torch.nn.Parameter(data.clone())
            text_config = SimpleNamespace(tie_word_embeddings=True)

            class TinyModel(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.lm_head = torch.nn.Linear(2, 2, bias=False)
                    self.lm_head.weight = tied
                    self.config = SimpleNamespace(
                        tie_word_embeddings=True, get_text_config=lambda: text_config,
                    )

                def get_output_embeddings(self):
                    return self.lm_head

                def save_pretrained(self, directory, *, safe_serialization):
                    assert not self.config.tie_word_embeddings and not text_config.tie_word_embeddings
                    save_file({embedding: tied.detach(), "lm_head.weight": self.lm_head.weight.detach()},
                              str(Path(directory) / "model.safetensors"))

            transformers = ModuleType("transformers")
            transformers.AutoModelForImageTextToText = SimpleNamespace(from_pretrained=Mock(return_value=TinyModel()))
            with patch.dict("sys.modules", {"transformers": transformers}):
                self._run_merge(base, adapter, output, strategy="full")
            tensors = load_file(str(output / "model.safetensors"))
            torch.testing.assert_close(tensors[embedding], data)
            torch.testing.assert_close(tensors["lm_head.weight"], data + 2 * torch.eye(2))

    def test_invalid_adapter_tensors_fail_without_publishing_an_output(self):
        import torch
        from safetensors.torch import save_file

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            base, adapter = root / "base", root / "adapter"
            base.mkdir()
            (base / "config.json").write_text('{"model_type":"qwen3"}', encoding="utf-8")
            module = "model.layers.0.mlp.experts.0.gate_proj"
            missing_expert = "base_model.model.model.layers.0.mlp.experts.1.gate_proj"
            prefix = f"base_model.model.{module}"
            output = root / "merged"
            save_file({f"{module}.weight": torch.zeros((2, 2))}, str(base / "model.safetensors"))
            pair = {
                f"{prefix}.lora_A.weight": torch.eye(2),
                f"{prefix}.lora_B.weight": torch.eye(2),
            }
            for tensors, message in (
                ({**pair, "unexpected": torch.ones(1)}, "Unrecognized adapter tensor key"),
                ({f"{prefix}.lora_A.weight": torch.eye(2)}, "matching LoRA A/B tensor pairs"),
                ({**pair, f"{prefix}.lora_B.weight": torch.zeros((3, 2))}, "does not match base tensor"),
                ({
                    **pair,
                    f"{missing_expert}.lora_A.weight": torch.eye(2),
                    f"{missing_expert}.lora_B.weight": torch.eye(2),
                }, "No base-model tensor matches adapter module"),
            ):
                with self.subTest(message=message):
                    write_adapter(adapter, tensors, model="Qwen/Qwen4-35B-A3B")
                    with self.assertRaisesRegex(WeightsBuildError, message):
                        self._run_merge(base, adapter, output)
                    self.assertEqual(set(root.iterdir()), {base, adapter})
