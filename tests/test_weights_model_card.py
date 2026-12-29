"""Offline Markdown model-card tests."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import yaml

from triotune.weights import model_card


class ModelCardTests(unittest.TestCase):
    def test_card_is_markdown_and_does_not_need_network_access(self):
        card = model_card.generate_model_card(
            config=model_card.ModelCardConfig(
                base_model="Qwen/Qwen3.5-4B",
                datasets=["org/data"],
                tags=["vision", "triotune"],
                license="apache-2.0",
                language=["zh", "en"],
                description="A model card for the test fixture.",
            ),
            repo_id="org/model",
        )
        self.assertTrue(card.startswith("---\n"))
        _, header, markdown = card.split("---\n", 2)
        self.assertEqual(yaml.safe_load(header), {
            "base_model": "Qwen/Qwen3.5-4B",
            "datasets": ["org/data"],
            "tags": ["triotune", "pytrio", "vision"],
            "license": "apache-2.0",
            "language": ["zh", "en"],
            "pipeline_tag": "text-generation",
        })
        self.assertIn("# org/model", markdown)
        self.assertIn("A model card for the test fixture.", markdown)
        self.assertIn("AutoModelForCausalLM.from_pretrained", markdown)

    def test_adapter_card_uses_peft_loading_example(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "adapter_config.json").write_text("{}", encoding="utf-8")
            card = model_card.generate_model_card(
                config=model_card.ModelCardConfig(base_model="Qwen/Qwen3.5-4B"),
                model_path=path,
            )
            self.assertIn("AutoPeftModelForCausalLM.from_pretrained", card)
            self.assertFalse((path / "README.md").exists())
