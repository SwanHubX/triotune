from __future__ import annotations

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from triotune.api.media import inspect_local_media_adapter, require_media_dependencies


class LocalMediaPreflightTests(unittest.TestCase):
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
            )

        self.assertEqual(report["server"], "unknown")
        self.assertEqual(report["processor"], "available_local")
        self.assertEqual(report["template"], "image_probe_passed")
        self.assertEqual(report["status"], "unverified")
        self.assertEqual(
            calls,
            [
                ("custom/vision", {"local_files_only": True}),
                ("custom/vision", {"local_files_only": True, "tokenizer": tokenizer}),
            ],
        )

    def test_missing_vision_dependency_fails_before_processor_load(self):
        with patch("triotune.api.media.find_spec", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "Install triotune\\[vision\\]"):
                require_media_dependencies(component="actor")

    def test_known_text_only_template_is_rejected(self):
        with patch("triotune.api.media.find_spec", return_value=object()):
            with self.assertRaisesRegex(ValueError, "qwen4_moe.*text-only"):
                inspect_local_media_adapter(
                    "custom/vision",
                    component="actor",
                    template_name="qwen4_moe",
                )


if __name__ == "__main__":
    unittest.main()
