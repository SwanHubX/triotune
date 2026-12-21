from __future__ import annotations

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from triotune.api.media import inspect_local_media_adapter, require_media_dependencies
from triotune.api.tokenizer_api import tokenizer_resource_id


class LocalMediaPreflightTests(unittest.TestCase):
    def test_processor_resource_uses_control_source_then_tokenizer_metadata(self):
        tokenizer = SimpleNamespace(name_or_path="vendor/tokenizer-assets")
        client = SimpleNamespace(_download_config=SimpleNamespace(sources={
            "modelscope": SimpleNamespace(repo="vendor/control-selected-assets"),
        }))
        self.assertEqual(
            tokenizer_resource_id(client, tokenizer), "vendor/control-selected-assets",
        )
        self.assertEqual(
            tokenizer_resource_id(SimpleNamespace(), tokenizer), "vendor/tokenizer-assets",
        )
        self.assertIsNone(tokenizer_resource_id(SimpleNamespace(), SimpleNamespace()))

    def test_unknown_server_status_reports_local_processor_and_unverified_template(self):
        calls = []
        tokenizer = SimpleNamespace(apply_chat_template=lambda messages, **options: "<image>")

        class AutoProcessor:
            @classmethod
            def from_pretrained(cls, model_id, **kwargs):
                calls.append((model_id, kwargs))
                return SimpleNamespace(
                    __call__=lambda image: image,
                    preprocess=lambda image: image,
                    apply_chat_template=lambda messages, **options: "<image>",
                )

        class AutoTokenizer:
            @classmethod
            def from_pretrained(cls, model_id, **kwargs):
                calls.append((model_id, kwargs))
                return tokenizer

        transformer_module = SimpleNamespace(
            AutoProcessor=AutoProcessor,
            AutoTokenizer=AutoTokenizer,
        )
        with patch("triotune.api.media.find_spec", return_value=object()), patch.dict(
            sys.modules, {"transformers": transformer_module}
        ):
            report = inspect_local_media_adapter(
                "custom/vision",
                component="actor",
                template_name=None,
                processor_model_id="vendor/native-vision-assets",
            )

        self.assertEqual(report["server"], "unknown")
        self.assertEqual(report["processor"], "available_local")
        self.assertEqual(report["template"], "image_probe_passed")
        self.assertEqual(report["status"], "unverified")
        self.assertEqual(
            calls,
            [
                ("vendor/native-vision-assets", {"local_files_only": True}),
                ("vendor/native-vision-assets", {
                    "local_files_only": True, "tokenizer": tokenizer,
                }),
            ],
        )

    def test_unmapped_deployment_is_not_used_as_processor_resource(self):
        with patch("triotune.api.media.find_spec", return_value=object()), patch.dict(
            sys.modules, {"transformers": SimpleNamespace()}
        ):
            report = inspect_local_media_adapter(
                "Qwen/Qwen3.5-4B:peft:256k",
                component="actor",
                template_name=None,
            )

        self.assertEqual(report["processor"], "unresolved")
        self.assertEqual(report["template"], "unresolved")
        self.assertEqual(report["status"], "unverified")

    def test_missing_vision_dependency_fails_before_processor_load(self):
        with patch("triotune.api.media.find_spec", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "Install triotune\\[vision\\]"):
                require_media_dependencies(component="actor")

    def test_qwen4_template_without_explicit_processor_mapping_stays_unverified(self):
        with patch("triotune.api.media.find_spec", return_value=object()), patch.dict(
            sys.modules, {"transformers": SimpleNamespace()}
        ):
            report = inspect_local_media_adapter(
                "Qwen/Qwen4-35B-A3B",
                component="actor",
                template_name="qwen4_moe",
            )

        self.assertEqual(report["processor"], "unresolved")
        self.assertEqual(report["status"], "unverified")


if __name__ == "__main__":
    unittest.main()
