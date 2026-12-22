"""Shared resolver contracts without SDK requests or model downloads."""

import base64
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from test_dataset_processing import Tokenizer as TextTokenizer
from test_multimodal_prepare import ContractProcessor, ContractTokenizer, Image, png
from triotune.dataset import prepare_preference, prepare_prompt, prepare_rows, prepare_sft
from triotune.dataset.processor_resolver import (
    ProcessorAdapterMapping, ProcessorAdapterRegistry, ProcessorIdentity,
    ProcessorResolutionError, ProcessorResolver,
)


class ResolverBindingTests(unittest.TestCase):
    def setUp(self):
        self.client = Mock(spec=["get_tokenizer", "get_image_processor"])
        self.tokenizer = TextTokenizer()
        self.resolver = ProcessorResolver(self.client, "custom/deployment", self.tokenizer)

    def test_text_paths_match_existing_preparation_without_image_initialization(self):
        for prepare, row in (
            (prepare_sft, {"text": "QA"}),
            (prepare_prompt, {"messages": [{"role": "user", "content": "Q"}]}),
            (prepare_preference, {"messages": "Q", "chosen": "A", "rejected": "B"}),
        ):
            with self.subTest(prepare=prepare.__name__), patch(
                "triotune.dataset.processor_resolver._ResolverContext.get_processor",
                side_effect=AssertionError("Text must not initialize image components"),
            ):
                self.assertEqual(
                    prepare(row, self.tokenizer, resolver=self.resolver),
                    prepare(row, self.tokenizer),
                )
        self.client.get_tokenizer.assert_not_called()
        self.client.get_image_processor.assert_not_called()
        self.assertIsNone(self.resolver.context.processor)

    def test_conflicting_overrides_and_different_tokenizer_are_rejected(self):
        for prepare in (prepare_sft, prepare_prompt, prepare_preference):
            with self.subTest(prepare=prepare.__name__):
                with self.assertRaisesRegex(ValueError, "same client tokenizer"):
                    prepare({}, ContractTokenizer(), resolver=self.resolver)
                with self.assertRaisesRegex(ValueError, "not again on prepare"):
                    prepare({}, self.tokenizer, resolver=self.resolver, media={})
        with self.assertRaisesRegex(ValueError, "not again on prepare"):
            prepare_rows([], self.tokenizer, format="sft", resolver=self.resolver, processor=object())

    def test_default_resolver_never_guesses_asset_id_or_uses_legacy_loader(self):
        self.tokenizer.name_or_path = "should/not-be-loaded"
        with patch.dict(sys.modules, {"transformers": SimpleNamespace()}):
            with self.assertRaisesRegex(ValueError, "custom/deployment"):
                self.resolver.context.get_processor(self.tokenizer)
        self.client.get_tokenizer.assert_not_called()

    def test_sdk_image_processor_is_preferred_and_reuses_client_tokenizer(self):
        component = ContractProcessor(self.tokenizer, [3])
        self.client.get_image_processor.return_value = component
        resolver = ProcessorResolver(self.client, "custom/deployment", self.tokenizer)

        resolved = resolver.resolve_processor()

        self.assertIs(resolved, component)
        self.client.get_image_processor.assert_called_once_with()
        self.assertEqual(resolver.resolution["source"], "sdk.get_image_processor")
        self.assertEqual(resolver.resolution["adapter"], "native")
        self.assertIs(resolved.tokenizer, self.tokenizer)

    def test_qwen4_mapping_adapts_sdk_component_with_model_scoped_metadata(self):
        qwen4_model = "Qwen/" + "Qwen4-35B-A3B"
        component = SimpleNamespace(
            image_token="<|image_pad|>",
            get_num_image_tokens=lambda *, image_sizes: {"num_image_tokens": [4]},
        )
        tokenizer = ContractTokenizer()
        tokenizer.image_token = "<|image_pad|>"
        client = SimpleNamespace(
            get_image_processor=lambda: component,
            workspace_cuid="workspace-a",
            deployment_id=qwen4_model,
        )
        resolver = ProcessorResolver(client, qwen4_model, tokenizer)

        resolved = resolver.resolve_processor()

        self.assertIs(resolved.tokenizer, tokenizer)
        self.assertEqual(resolver.resolution["mapping"], "qwen4-moe-sdk-image-component")
        self.assertEqual(resolver.resolution["template"], "qwen4_moe")
        self.assertEqual(resolver.identity.workspace_id, "workspace-a")
        self.assertEqual(resolver.identity.deployment_id, qwen4_model)

    def test_incomplete_sdk_component_reports_attempted_sources_and_scope(self):
        self.client.get_image_processor.return_value = SimpleNamespace(image_token="<image>")
        resolver = ProcessorResolver(
            self.client, "custom/deployment", self.tokenizer,
            workspace_id="workspace-a", deployment_id="deployment-a", revision="rev-a",
        )

        with self.assertRaisesRegex(ProcessorResolutionError, "Attempted:.*get_image_processor.*scoped framework.*workspace='workspace-a'.*revision='rev-a'"):
            resolver.resolve_processor()
        self.assertIsNone(resolver.resolution)

    def test_explicit_processor_resource_failure_reports_override_and_model(self):
        resolver = ProcessorResolver(
            self.client, "custom/deployment", self.tokenizer,
            media={"processor_model_id": "cached/processor"},
        )
        with patch.dict(sys.modules, {"transformers": SimpleNamespace(
            AutoProcessor=SimpleNamespace(
                from_pretrained=Mock(side_effect=OSError("missing cache")),
            ),
        )}):
            with self.assertRaisesRegex(ProcessorResolutionError, "custom/deployment.*processor_model_id"):
                resolver.context.get_processor(self.tokenizer)

    def test_registry_rejects_catch_all_and_duplicate_mapping_names(self):
        with self.assertRaisesRegex(ValueError, "at least one scope"):
            ProcessorAdapterMapping("catch-all", lambda component, tokenizer: component)
        registry = ProcessorAdapterRegistry()
        mapping = ProcessorAdapterMapping(
            "scoped", lambda component, tokenizer: component, model_ids=("custom/model",),
        )
        registry.register(mapping)
        with self.assertRaisesRegex(ValueError, "already registered"):
            registry.register(mapping)
        self.assertIs(
            registry.resolve(ProcessorIdentity("custom/model")).adapter_factory,
            mapping.adapter_factory,
        )
        self.assertIsNone(registry.resolve(ProcessorIdentity("other/model")))


@unittest.skipIf(Image is None, "Install triotune[vision].")
class ResolverImageTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = ContractTokenizer()
        self.processor = ContractProcessor(self.tokenizer, [3])
        self.image = png("red")

    def resolver(self, **kwargs):
        return ProcessorResolver(
            Mock(), "custom/deployment", self.tokenizer, processor=self.processor, **kwargs,
        )

    def row(self, source):
        return {"messages": [
            {"role": "user", "content": [
                {"type": "image", "image": source}, {"type": "text", "text": "Q"},
            ]},
            {"role": "assistant", "content": "A"},
        ]}

    def test_shared_context_handles_all_preparation_formats_and_image_sources(self):
        resolver = self.resolver()
        context = resolver.context
        for source in (self.image, "data:image/png;base64," + base64.b64encode(self.image).decode()):
            with self.subTest(source_type=type(source).__name__):
                result = prepare_sft(self.row(source), self.tokenizer, resolver=resolver)
                chunks = [chunk for chunk in result.input.model_input.chunks if chunk.type == "image"]
                self.assertEqual([chunk.data for chunk in chunks], [self.image])
                self.assertEqual([chunk.expected_tokens for chunk in chunks], [3])
        prompt = self.row(self.image)["messages"][:1]
        self.assertTrue(prepare_prompt(
            {"messages": prompt}, self.tokenizer, resolver=resolver,
        ).input.image_spans)
        self.assertTrue(prepare_preference(
            {"messages": prompt, "chosen": "A", "rejected": "B"}, self.tokenizer,
            resolver=resolver,
        ).prompt.image_spans)
        self.assertIs(resolver.context, context)
        self.assertIs(context.processor, self.processor)

    def test_each_file_retains_its_image_base_in_a_shared_resolver(self):
        resolver = self.resolver()
        with tempfile.TemporaryDirectory() as directory:
            for name in ("train", "validation"):
                root = Path(directory) / name
                root.mkdir()
                (root / "sample.png").write_bytes(self.image)
                source = root / "rows.jsonl"
                source.write_text(json.dumps(self.row("sample.png")) + "\n", encoding="utf-8")
                result = prepare_rows(source, self.tokenizer, format="sft", resolver=resolver)
                self.assertEqual(len(result), 1)
                chunks = result[0].input.model_input.chunks
                self.assertEqual([c.data for c in chunks if c.type == "image"], [self.image])
        self.assertIsNone(resolver.context.config.base_dir)

    def test_memory_relative_paths_need_a_base_and_remote_access_remains_opt_in(self):
        resolver = self.resolver()
        with self.assertRaisesRegex(ValueError, "base_dir"):
            prepare_sft(self.row("sample.png"), self.tokenizer, resolver=resolver)
        with patch("triotune.dataset.images._download_image") as download:
            with self.assertRaisesRegex(ValueError, "allow_remote=True"):
                prepare_sft(self.row("https://example.test/a.png"), self.tokenizer, resolver=resolver)
        download.assert_not_called()

    def test_disabled_images_fail_before_processor_or_image_io(self):
        resolver = self.resolver(media={"enabled": False})
        with patch.object(self.processor, "apply_chat_template") as template, patch(
            "triotune.dataset.vision.resolve_image",
        ) as resolve:
            with self.assertRaisesRegex(ValueError, "enabled=False"):
                prepare_sft(self.row(self.image), self.tokenizer, resolver=resolver)
        template.assert_not_called()
        resolve.assert_not_called()

    def test_explicit_cached_asset_uses_existing_tokenizer(self):
        loader = Mock(return_value=self.processor)
        resolver = ProcessorResolver(
            Mock(), "custom/deployment", self.tokenizer,
            media={"processor_model_id": "explicit/asset"},
        )
        with patch.dict(sys.modules, {"transformers": SimpleNamespace(
            AutoProcessor=SimpleNamespace(from_pretrained=loader),
        )}):
            prepare_sft(self.row(self.image), self.tokenizer, resolver=resolver)
        loader.assert_called_once_with("explicit/asset", local_files_only=True, tokenizer=self.tokenizer)
