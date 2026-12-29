"""Hugging Face and ModelScope publishing tests with mocked SDKs."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

from modelscope_hub.constants import Visibility
from modelscope_hub.errors import AlreadyExistsError

from triotune.weights import WeightsArtifactError, WeightsPublishError, model_card, publish


class HubPublishTests(unittest.TestCase):
    """Mock SDK calls and ensure generated README files do not alter local input."""

    def test_huggingface_publish_creates_repo_and_cleans_temporary_card(self):
        with tempfile.TemporaryDirectory() as temporary:
            model_path = Path(temporary) / "model"
            model_path.mkdir()
            (model_path / "config.json").write_text("{}", encoding="utf-8")
            (model_path / "model.safetensors").write_bytes(b"placeholder")
            api = Mock()
            uploaded_cards = []
            api.upload_folder.side_effect = lambda **kwargs: uploaded_cards.append(
                (Path(kwargs["folder_path"]) / "README.md").read_text(encoding="utf-8")
            )
            module = ModuleType("huggingface_hub")
            module.HfApi = Mock(return_value=api)
            with patch.dict("sys.modules", {"huggingface_hub": module}):
                url = publish.publish_to_hf_hub(
                    model_path=model_path,
                    repo_id="org/model",
                    private=False,
                    model_card=model_card.ModelCardConfig(base_model="Qwen/Qwen3.5-4B"),
                )
            self.assertEqual(url, "https://huggingface.co/org/model")
            api.create_repo.assert_called_once_with(
                repo_id="org/model", repo_type="model", private=False, exist_ok=True
            )
            module.HfApi.assert_called_once_with(token=None)
            api.upload_folder.assert_called_once_with(
                folder_path=str(model_path), repo_id="org/model", repo_type="model"
            )
            self.assertIn("AutoModelForCausalLM.from_pretrained", uploaded_cards[0])
            self.assertFalse((model_path / "README.md").exists())

    def test_modelscope_publish_uses_visibility_contract(self):
        with tempfile.TemporaryDirectory() as temporary:
            model_path = Path(temporary) / "model"
            model_path.mkdir()
            (model_path / "adapter_config.json").write_text("{}", encoding="utf-8")
            (model_path / "adapter_model.safetensors").write_bytes(b"placeholder")
            api = Mock()
            with patch("modelscope_hub.HubApi", return_value=api) as constructor:
                url = publish.publish_to_ms_hub(
                    model_path=model_path, repo_id="org/model", visibility="public", token="fake-token"
                )
            self.assertEqual(url, "https://www.modelscope.cn/models/org/model")
            constructor.assert_called_once_with(token="fake-token")
            api.create_repo.assert_called_once_with(
                repo_id="org/model", repo_type="model", visibility="public"
            )
            api.upload_folder.assert_called_once_with(
                repo_id="org/model", repo_type="model", folder_path=str(model_path)
            )

    def test_modelscope_retry_reuses_a_repo_with_matching_visibility(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            (path / "config.json").write_text("{}", encoding="utf-8")
            (path / "model.safetensors").touch()
            api = Mock()
            api.create_repo.side_effect = AlreadyExistsError("Repo already exists")
            api.get_repo.return_value = SimpleNamespace(visibility=Visibility.PRIVATE)
            with patch("modelscope_hub.HubApi", return_value=api):
                self.assertEqual(
                    publish.publish_to_ms_hub(model_path=path, repo_id="org/model"),
                    "https://www.modelscope.cn/models/org/model",
                )
                api.get_repo.assert_called_once_with(repo_id="org/model", repo_type="model")
                api.upload_folder.assert_called_once()

                api.upload_folder.reset_mock()
                api.get_repo.return_value.visibility = Visibility.PUBLIC
                with self.assertRaisesRegex(WeightsPublishError, "different visibility"):
                    publish.publish_to_ms_hub(model_path=path, repo_id="org/model")
                api.upload_folder.assert_not_called()

    def test_upload_errors_keep_context_and_remove_temp_card_without_exposing_token(self):
        secret = "fake-hub-token"
        for module_name, client_name, publish_model in (
            ("huggingface_hub", "HfApi", publish.publish_to_hf_hub),
            ("modelscope_hub", "HubApi", publish.publish_to_ms_hub),
        ):
            with self.subTest(hub=module_name), tempfile.TemporaryDirectory() as directory:
                model_path = Path(directory)
                (model_path / "config.json").write_text("{}", encoding="utf-8")
                (model_path / "model.safetensors").touch()
                failure = RuntimeError(f"SDK request failed with credential {secret}")
                client = Mock()
                client.upload_folder.side_effect = failure
                with (
                    patch(f"{module_name}.{client_name}", return_value=client),
                    self.assertRaisesRegex(WeightsPublishError, "org/model") as caught,
                ):
                    publish_model(
                        model_path=model_path, repo_id="org/model", token=secret,
                        model_card=model_card.ModelCardConfig(base_model="Qwen/Qwen3.5-4B"),
                    )
                client.create_repo.assert_called_once()
                options = client.create_repo.call_args.kwargs
                if module_name == "huggingface_hub":
                    self.assertTrue(options["private"])
                else:
                    self.assertEqual(options["visibility"], "private")
                self.assertIs(caught.exception.__cause__, failure)
                self.assertNotIn(secret, str(caught.exception))
                self.assertFalse((model_path / "README.md").exists())

    def test_rejects_invalid_artifact_and_existing_card_before_creating_repo(self):
        config = model_card.ModelCardConfig(base_model="Qwen/Qwen3.5-4B")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            module = ModuleType("huggingface_hub")
            module.HfApi = Mock()
            with patch.dict("sys.modules", {"huggingface_hub": module}):
                with self.assertRaisesRegex(WeightsArtifactError, "config.json"):
                    publish.publish_to_hf_hub(model_path=path, repo_id="org/model")
                (path / "config.json").write_text("{}", encoding="utf-8")
                (path / "model.safetensors").touch()
                readme = path / "README.md"
                readme.write_text("Original model card", encoding="utf-8")
                with self.assertRaisesRegex(WeightsArtifactError, "existing model card"):
                    publish.publish_to_hf_hub(model_path=path, repo_id="org/model", model_card=config)
                self.assertEqual(readme.read_text(encoding="utf-8"), "Original model card")
            module.HfApi.assert_not_called()
