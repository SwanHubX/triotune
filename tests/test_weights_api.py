"""Mocked tests for the first complete weights API implementation."""

from __future__ import annotations

import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import triotune.weights.adapter as weights_adapter
import triotune.weights.download as weights_download
import triotune.weights.merge as merge
import triotune.weights.model_card as model_card
import triotune.weights.models as models
import triotune.weights.publish as publish
from triotune.weights.errors import WeightsArtifactError, WeightsBuildError


def _write_adapter(root: Path, tensors: dict[str, object], *, model: str = "Qwen/Qwen3.5-4B") -> None:
    """Create the minimal on-disk PEFT structure used by local fixtures."""

    from safetensors.torch import save_file

    root.mkdir(parents=True, exist_ok=True)
    (root / "adapter_config.json").write_text(
        json.dumps({"r": 2, "lora_alpha": 4, "base_model_name_or_path": model}),
        encoding="utf-8",
    )
    save_file(tensors, str(root / "adapter_model.safetensors"))


class DownloadApiTests(unittest.TestCase):
    """Exercise validated extraction and reject archive traversal payloads."""

    def _archive(self, path: Path, member_name: str) -> None:
        with tarfile.open(path, "w") as archive:
            for name, payload in (
                (member_name, b"{}"),
                (member_name.rsplit("/", 1)[0] + "/adapter_model.safetensors", b"placeholder"),
            ):
                info = tarfile.TarInfo(name)
                info.size = len(payload)
                archive.addfile(info, io.BytesIO(payload))

    def test_extracts_single_adapter_from_checkpoint_archive(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root / "checkpoint.tar"
            self._archive(archive, "run/adapter_config.json")
            staging = root / "staging"
            staging.mkdir()
            result = weights_download._extract_archive(archive, staging)
            self.assertEqual(result, staging / "run")
            self.assertTrue((result / "adapter_model.safetensors").is_file())

    def test_rejects_parent_traversal_member(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root / "unsafe.tar"
            with tarfile.open(archive, "w") as tar:
                info = tarfile.TarInfo("../escaped")
                info.size = 1
                tar.addfile(info, io.BytesIO(b"x"))
            with self.assertRaises(WeightsArtifactError):
                weights_download._extract_archive(archive, root / "staging")


class ModelRegistryAndCardTests(unittest.TestCase):
    """Check exact deployment allowlisting and deterministic card generation."""

    def test_registry_maps_only_exact_supported_ids(self):
        self.assertEqual(
            models.resolve_model_id("Qwen/Qwen3.5-4B:peft:256k").hub_id,
            "Qwen/Qwen3.5-4B",
        )
        self.assertIsNone(models.resolve_model_id("Qwen/Qwen3.5-4B-custom"))
        with self.assertRaises(WeightsBuildError):
            models._base_model_reference("Qwen/Qwen3.5-4B-custom")

    def test_card_is_markdown_and_does_not_need_network_access(self):
        card = model_card.generate_model_card(
            config=model_card.ModelCardConfig(
                base_model="Qwen/Qwen3.5-4B", datasets=["org/data"], tags=["vision"]
            ),
            repo_id="org/model",
        )
        self.assertTrue(card.startswith("---\n"))
        self.assertIn('base_model: "Qwen/Qwen3.5-4B"', card)
        self.assertIn("AutoModelForCausalLM.from_pretrained", card)


class MergeApiTests(unittest.TestCase):
    """Verify numerical dense and expert LoRA merges on tiny safe fixtures."""

    def _run_merge(
        self, base: Path, adapter: Path, output: Path, *, strategy: str = "shard"
    ) -> None:
        merge.build_hf_model(
            base_model=str(base), adapter_path=adapter, output_path=output,
            dtype="float32", merge_strategy=strategy,
        )

    def test_merges_dense_and_all_present_expert_lora_pairs(self):
        import torch
        from safetensors.torch import load_file, save_file

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            base, adapter, output = root / "base", root / "adapter", root / "merged"
            base.mkdir()
            (base / "config.json").write_text('{"model_type":"qwen3"}', encoding="utf-8")
            save_file(
                {
                    "model.layers.0.q_proj.weight": torch.zeros((2, 2)),
                    "model.layers.0.experts.0.gate_proj.weight": torch.zeros((2, 2)),
                    "model.layers.0.experts.1.gate_proj.weight": torch.zeros((2, 2)),
                },
                str(base / "model.safetensors"),
            )
            _write_adapter(
                adapter,
                {
                    "base_model.model.model.layers.0.q_proj.lora_A.weight": torch.ones((2, 2)),
                    "base_model.model.model.layers.0.q_proj.lora_B.weight": torch.ones((2, 2)),
                    "base_model.model.model.layers.0.experts.0.gate_proj.lora_A.weight": torch.ones((2, 2)),
                    "base_model.model.model.layers.0.experts.0.gate_proj.lora_B.weight": torch.ones((2, 2)),
                    "base_model.model.model.layers.0.experts.1.gate_proj.lora_A.weight": torch.ones((2, 2)),
                    "base_model.model.model.layers.0.experts.1.gate_proj.lora_B.weight": torch.ones((2, 2)),
                },
            )
            self._run_merge(base, adapter, output)
            merged = load_file(str(output / "model.safetensors"))
            self.assertTrue(torch.equal(merged["model.layers.0.q_proj.weight"], torch.full((2, 2), 4.0)))
            self.assertTrue(
                torch.equal(merged["model.layers.0.experts.1.gate_proj.weight"], torch.full((2, 2), 4.0))
            )

    def test_full_strategy_writes_one_unindexed_safe_tensor_file(self):
        import torch
        from safetensors.torch import save_file

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            base, adapter, output = root / "base", root / "adapter", root / "merged"
            base.mkdir()
            (base / "config.json").write_text('{"model_type":"qwen3"}', encoding="utf-8")
            save_file({"model.layers.0.q_proj.weight": torch.zeros((2, 2))}, str(base / "model.safetensors"))
            _write_adapter(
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
                    self.assert_safe = safe_serialization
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

    def test_unknown_adapter_tensor_is_not_silently_discarded(self):
        import torch
        from safetensors.torch import save_file

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            base, adapter = root / "base", root / "adapter"
            base.mkdir()
            (base / "config.json").write_text('{"model_type":"qwen3"}', encoding="utf-8")
            save_file({"model.layers.0.q_proj.weight": torch.zeros((2, 2))}, str(base / "model.safetensors"))
            _write_adapter(adapter, {"unexpected": torch.ones((1,))})
            with self.assertRaises(WeightsBuildError):
                self._run_merge(base, adapter, root / "merged")


class AdapterBuildTests(unittest.TestCase):
    """Ensure PEFT adapters are copied only after config and tensor validation."""

    def test_writes_standard_peft_files_and_canonical_base_id(self):
        import torch

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            base, adapter, output = root / "base", root / "adapter", root / "output"
            base.mkdir()
            (base / "config.json").write_text('{"model_type":"qwen3"}', encoding="utf-8")
            _write_adapter(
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
            self.assertTrue((built / "adapter_model.safetensors").is_file())


class HubPublishTests(unittest.TestCase):
    """Mock SDK calls and ensure generated README files do not alter local input."""

    def test_huggingface_publish_creates_repo_and_cleans_temporary_card(self):
        with tempfile.TemporaryDirectory() as temporary:
            model_path = Path(temporary) / "model"
            model_path.mkdir()
            (model_path / "config.json").write_text("{}", encoding="utf-8")
            (model_path / "model.safetensors").write_bytes(b"placeholder")
            api = Mock()
            module = ModuleType("huggingface_hub")
            module.HfApi = Mock(return_value=api)
            with patch.dict("sys.modules", {"huggingface_hub": module}):
                url = publish.publish_to_hf_hub(
                    model_path=model_path,
                    repo_id="org/model",
                    model_card=model_card.ModelCardConfig(base_model="Qwen/Qwen3.5-4B"),
                )
            self.assertEqual(url, "https://huggingface.co/org/model")
            api.create_repo.assert_called_once_with(
                repo_id="org/model", repo_type="model", private=True, exist_ok=True
            )
            api.upload_folder.assert_called_once()
            self.assertFalse((model_path / "README.md").exists())

    def test_modelscope_publish_uses_visibility_contract(self):
        with tempfile.TemporaryDirectory() as temporary:
            model_path = Path(temporary) / "model"
            model_path.mkdir()
            (model_path / "config.json").write_text("{}", encoding="utf-8")
            (model_path / "model.safetensors").write_bytes(b"placeholder")
            api = Mock()
            module = ModuleType("modelscope_hub")
            module.HubApi = Mock(return_value=api)
            with patch.dict("sys.modules", {"modelscope_hub": module}):
                url = publish.publish_to_ms_hub(
                    model_path=model_path, repo_id="org/model", visibility="public"
                )
            self.assertEqual(url, "https://www.modelscope.cn/models/org/model")
            api.create_repo.assert_called_once_with(
                repo_id="org/model", repo_type="model", visibility="public"
            )
            api.upload_folder.assert_called_once_with(
                repo_id="org/model", repo_type="model", folder_path=str(model_path)
            )


if __name__ == "__main__":
    unittest.main()
