"""Local artifact contracts and base model resolution tests."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from triotune.weights import WeightsArtifactError, WeightsBuildError, artifacts, models


class ModelRegistryTests(unittest.TestCase):
    def test_registry_maps_only_exact_supported_ids(self):
        expected = {
            "Qwen/Qwen3.5-4B": ("Qwen/Qwen3.5-4B", "dense"),
            "Qwen/Qwen3.5-4B:peft:256k": ("Qwen/Qwen3.5-4B", "dense"),
            "Qwen/Qwen3.8-27B": ("Qwen/Qwen3.8-27B", "dense"),
            "Qwen/Qwen4-35B-A3B": ("Qwen/Qwen4-35B-A3B", "moe"),
        }
        self.assertEqual(set(models.MODEL_REGISTRY), set(expected))
        for deployment_id, (hub_id, architecture) in expected.items():
            with self.subTest(deployment_id=deployment_id):
                spec = models.resolve_model_id(deployment_id)
                self.assertEqual((spec.hub_id, spec.architecture), (hub_id, architecture))
        self.assertIsNone(models.resolve_model_id("Qwen/Qwen3.5-4B-custom"))
        with self.assertRaises(WeightsBuildError):
            models._base_model_reference("Qwen/Qwen3.5-4B-custom")

    def test_hub_resolvers_use_canonical_id_and_forward_credentials(self):
        deployment = "Qwen/Qwen3.5-4B:peft:256k"
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("huggingface_hub.snapshot_download", return_value=directory) as hf_download,
            patch("modelscope_hub.HubApi") as ms_api,
        ):
            ms_api.return_value.download_repo.return_value = Path(directory)
            for resolve in (models.resolve_huggingface_model, models.resolve_modelscope_model):
                self.assertEqual(resolve(deployment, token="fake-token"), Path(directory))
                self.assertEqual(resolve(directory), Path(directory).resolve())
        hf_download.assert_called_once_with(repo_id="Qwen/Qwen3.5-4B", token="fake-token")
        ms_api.assert_called_once_with(token="fake-token")
        ms_api.return_value.download_repo.assert_called_once_with(
            repo_id="Qwen/Qwen3.5-4B", repo_type="model"
        )


class ArtifactValidationTests(unittest.TestCase):
    def test_adapter_requires_safetensors_and_object_config(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "adapter_config.json"
            config.write_text("{}", encoding="utf-8")
            (root / "adapter_model.bin").touch()
            with self.assertRaisesRegex(WeightsArtifactError, "adapter_model.safetensors"):
                artifacts.validate_adapter_directory(root)

            weights = root / "adapter_model.safetensors"
            weights.touch()
            config.write_text("[]", encoding="utf-8")
            with self.assertRaisesRegex(WeightsArtifactError, "JSON object"):
                artifacts.validate_adapter_directory(root)

            config.write_text('{"r": 2}', encoding="utf-8")
            self.assertEqual(artifacts.validate_adapter_directory(root), (root, {"r": 2}, weights))

    def test_index_requires_all_shards_and_disallows_escaping_the_model(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "model"
            root.mkdir()
            (root / "config.json").write_text("{}", encoding="utf-8")
            (root / "model-00001.safetensors").touch()
            index = root / "model.safetensors.index.json"
            weight_map = {"weight_one": "model-00001.safetensors", "weight_two": "model-00002.safetensors"}
            index.write_text(json.dumps({"weight_map": weight_map}), encoding="utf-8")
            with self.assertRaisesRegex(WeightsArtifactError, "complete safetensors"):
                artifacts.validate_model_directory(root)

            (root / "model-00002.safetensors").touch()
            self.assertEqual(artifacts.validate_model_directory(root), root)

            root.with_name("outside.safetensors").touch()
            weight_map["weight_two"] = "../outside.safetensors"
            index.write_text(json.dumps({"weight_map": weight_map}), encoding="utf-8")
            with self.assertRaisesRegex(WeightsArtifactError, "index is invalid"):
                artifacts.validate_model_directory(root)

    def test_commit_keeps_preexisting_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "output"
            staging, destination = artifacts.temporary_output(destination)
            (staging / "new").touch()
            destination.mkdir()
            (destination / "existing").touch()
            with self.assertRaisesRegex(WeightsArtifactError, "appeared during build"):
                artifacts.commit_output(staging, destination)
            self.assertEqual({path.name for path in destination.iterdir()}, {"existing"})
            self.assertTrue((staging / "new").exists())
            with self.assertRaisesRegex(WeightsArtifactError, "already exists"):
                artifacts.temporary_output(destination)
