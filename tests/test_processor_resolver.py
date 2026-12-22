"""Shared resolver contracts without SDK requests or model downloads."""

import base64
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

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
        self.assertIs(resolver.resolve_processor(), resolved)
        self.client.get_image_processor.assert_called_once_with()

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

    def test_known_models_select_their_adapter_before_native_or_shared_paths(self):
        models = (
            ("Qwen/Qwen3.5-4B", "qwen35-sdk-image-component", "_Qwen35SDKImageProcessorAdapter"),
            ("Qwen/Qwen3.5-4B:peft:256k", "qwen35-sdk-image-component", "_Qwen35SDKImageProcessorAdapter"),
            (" qWeN/QwEn3.8-27B ", "qwen38-sdk-image-component", "_Qwen38SDKImageProcessorAdapter"),
            ("Qwen/Qwen4-35B-A3B", "qwen4-moe-sdk-image-component", "_Qwen4SDKImageProcessorAdapter"),
        )
        for model_id, mapping_name, adapter_type in models:
            for complete in (False, True):
                for deployment_id in (None, "opaque-deployment-id"):
                    with self.subTest(model=model_id, complete=complete, deployment=deployment_id):
                        tokenizer = ContractTokenizer()
                        component = ContractProcessor(tokenizer, [4]) if complete else SimpleNamespace(
                            image_token=tokenizer.image_token,
                            get_num_multimodal_tokens=lambda *, image_sizes: {"num_image_tokens": [4]},
                        )
                        client = SimpleNamespace(
                            get_image_processor=Mock(return_value=component),
                            deployment_id=deployment_id,
                        )
                        resolver = ProcessorResolver(client, model_id, tokenizer)
                        with patch(
                            "triotune.dataset.processor_resolver._sdk_component_adapter",
                            side_effect=AssertionError("Known models must use their selected mapping"),
                        ):
                            processor = resolver.resolve_processor()
                            self.assertIs(resolver.resolve_processor(), processor)
                            self.assertIs(resolver.context.get_processor(tokenizer), processor)
                        self.assertEqual(type(processor).__name__, adapter_type)
                        self.assertIs(processor.component, component)
                        self.assertIs(processor.tokenizer, tokenizer)
                        self.assertEqual(resolver.resolution["mapping"], mapping_name)
                        self.assertEqual(
                            processor._get_num_multimodal_tokens(image_sizes=[(32, 64)]),
                            {"num_image_tokens": [4]},
                        )
                        client.get_image_processor.assert_called_once_with()

    def test_unknown_model_ids_use_shared_adapter_without_matching_substrings(self):
        for model_id in (
            "custom/deployment", "Qwen/Qwen3.8-27B-fork",
            "Qwen/Qwen4-35B-A3B-custom", "Qwen/Qwen3.5-4B:unknown",
        ):
            with self.subTest(model=model_id):
                component = SimpleNamespace(
                    get_num_multimodal_tokens=lambda *, image_sizes: {"num_image_tokens": [4]},
                )
                client = SimpleNamespace(get_image_processor=Mock(return_value=component))
                resolver = ProcessorResolver(client, model_id, ContractTokenizer())
                processor = resolver.resolve_processor()
                self.assertEqual(type(processor).__name__, "_SDKImageProcessorAdapter")
                self.assertEqual(resolver.resolution["adapter"], "shared-sdk-component")
                self.assertIsNone(resolver.resolution["mapping"])
                self.assertIs(resolver.resolve_processor(), processor)
                client.get_image_processor.assert_called_once_with()

    def test_qwen35_and_qwen4_use_native_patch_counts_and_validate_merge(self):
        for model_id in ("Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-4B:peft:256k", "Qwen/Qwen4-35B-A3B"):
            for merge_size, count in ((2, 24), (2, 0), (2, -4), (2, 6), (2, True), (2, 4.0), (0, 4), (True, 4)):
                with self.subTest(model=model_id, merge_size=merge_size, count=count):
                    patches = Mock(return_value=count)
                    component = SimpleNamespace(get_number_of_image_patches=patches, merge_size=merge_size)
                    resolver = ProcessorResolver(
                        SimpleNamespace(get_image_processor=Mock(return_value=component)),
                        model_id, ContractTokenizer(),
                    )
                    if merge_size != 2:
                        with self.assertRaisesRegex(ValueError, "positive integer merge_size"):
                            resolver.resolve_processor()
                        patches.assert_not_called()
                    else:
                        processor = resolver.resolve_processor()
                        if type(count) is int and count == 24:
                            self.assertEqual(
                                processor._get_num_multimodal_tokens(image_sizes=[(32, 64)]),
                                {"num_image_tokens": [6]},
                            )
                        else:
                            with self.assertRaisesRegex(ValueError, "native image patch count"):
                                processor._get_num_multimodal_tokens(image_sizes=[(32, 64)])
                        patches.assert_called_once_with(32, 64)

    def test_selected_mapping_failure_does_not_fall_back_to_native_or_shared(self):
        for factory in (Mock(side_effect=ValueError("incompatible SDK")), Mock(return_value=object())):
            with self.subTest(factory=factory):
                tokenizer = ContractTokenizer()
                component = ContractProcessor(tokenizer, [4])
                client = SimpleNamespace(get_image_processor=Mock(return_value=component))
                mapping = ProcessorAdapterMapping(
                    "selected", factory, model_ids=("custom/deployment",),
                )
                resolver = ProcessorResolver(client, "custom/deployment", tokenizer)
                with patch(
                    "triotune.dataset.processor_resolver.PROCESSOR_ADAPTERS",
                    ProcessorAdapterRegistry([mapping]),
                ), patch("triotune.dataset.processor_resolver._sdk_component_adapter") as shared:
                    with self.assertRaisesRegex(ValueError, "Processor mapping 'selected'"):
                        resolver.resolve_processor()
                factory.assert_called_once_with(component, tokenizer)
                shared.assert_not_called()
                self.assertIsNone(resolver.resolution)
                self.assertIsNone(resolver.context.processor)
                client.get_image_processor.assert_called_once_with()

    def test_selected_mapping_keeps_sdk_failure_without_calling_factory(self):
        for through_prepare in (False, True):
            for getter in (Mock(return_value=None), Mock(side_effect=RuntimeError("backend unavailable"))):
                with self.subTest(through_prepare=through_prepare, getter=getter):
                    factory = Mock()
                    mapping = ProcessorAdapterMapping("selected", factory, model_ids=("custom/deployment",))
                    tokenizer = ContractTokenizer()
                    resolver = ProcessorResolver(
                        SimpleNamespace(get_image_processor=getter), "custom/deployment", tokenizer,
                    )
                    with patch(
                        "triotune.dataset.processor_resolver.PROCESSOR_ADAPTERS",
                        ProcessorAdapterRegistry([mapping]),
                    ), patch("triotune.dataset.processor_resolver._sdk_component_adapter") as shared, patch(
                        "triotune.dataset.vision.resolve_image",
                    ) as resolve_image:
                        with self.assertRaisesRegex(ValueError, "Processor mapping 'selected'") as caught:
                            if through_prepare:
                                prepare_prompt({"messages": [{"role": "user", "content": [
                                    {"type": "image", "image": b"not opened"},
                                ]}]}, tokenizer, resolver=resolver, row_index=7)
                            else:
                                resolver.resolve_processor()
                    self.assertIn(resolver._sdk_error, str(caught.exception))
                    if through_prepare:
                        self.assertIn("Dataset row 7", str(caught.exception))
                    factory.assert_not_called()
                    shared.assert_not_called()
                    resolve_image.assert_not_called()
                    getter.assert_called_once_with()

    def test_qwen38_mapping_uses_native_patch_estimator_and_merge_size(self):
        patches = Mock(side_effect=[8, 24])
        component = SimpleNamespace(get_number_of_image_patches=patches, merge_size=2)
        client = SimpleNamespace(get_image_processor=Mock(return_value=component))
        tokenizer = ContractTokenizer()
        resolver = ProcessorResolver(client, "Qwen/Qwen3.8-27B", tokenizer)

        processor = resolver.resolve_processor()

        self.assertIs(processor.tokenizer, tokenizer)
        self.assertEqual(resolver.resolution["mapping"], "qwen38-sdk-image-component")
        self.assertEqual(
            processor._get_num_multimodal_tokens(image_sizes=[(32, 64), (64, 96)]),
            {"num_image_tokens": [2, 6]},
        )
        self.assertEqual(patches.call_args_list, [call(32, 64), call(64, 96)])
        client.get_image_processor.assert_called_once_with()

        other = ProcessorResolver(client, "other/deployment", tokenizer)
        with self.assertRaisesRegex(ProcessorResolutionError, "no scoped framework mapping"):
            other.resolve_processor()

    def test_qwen38_mapping_rejects_invalid_patch_counts(self):
        for count in (0, -4, 6, True, 4.0, "4"):
            with self.subTest(count=count):
                component = SimpleNamespace(
                    get_number_of_image_patches=lambda height, width: count, merge_size=2,
                )
                resolver = ProcessorResolver(
                    SimpleNamespace(get_image_processor=lambda: component),
                    "Qwen/Qwen3.8-27B", ContractTokenizer(),
                )
                processor = resolver.resolve_processor()
                with self.assertRaisesRegex(ValueError, "native image patch count"):
                    processor._get_num_multimodal_tokens(image_sizes=[(32, 64)])

    def test_qwen38_mapping_requires_native_patch_estimator_and_valid_merge_size(self):
        for merge_size in (0, -1, True, 2.0, None):
            with self.subTest(merge_size=merge_size):
                component = SimpleNamespace(
                    get_number_of_image_patches=Mock(return_value=4), merge_size=merge_size,
                )
                resolver = ProcessorResolver(
                    SimpleNamespace(get_image_processor=lambda: component),
                    "Qwen/Qwen3.8-27B", ContractTokenizer(),
                )
                with self.assertRaisesRegex(ValueError, "positive integer merge_size"):
                    resolver.resolve_processor()
                component.get_number_of_image_patches.assert_not_called()
        resolver = ProcessorResolver(
            SimpleNamespace(get_image_processor=lambda: SimpleNamespace(merge_size=2)),
            "Qwen/Qwen3.8-27B", ContractTokenizer(),
        )
        with self.assertRaisesRegex(ValueError, "get_number_of_image_patches"):
            resolver.resolve_processor()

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

    def test_prepare_preserves_processor_failure_details_and_row_location(self):
        prompt = [{"role": "user", "content": [
            {"type": "image", "image": b"not opened when processor resolution fails"},
        ]}]
        for prepare, row in (
            (prepare_prompt, {"messages": prompt}),
            (prepare_sft, {"prompt": prompt, "completion": [{"role": "assistant", "content": "A"}]}),
            (prepare_preference, {"messages": prompt, "chosen": "A", "rejected": "B"}),
        ):
            with self.subTest(prepare=prepare.__name__):
                client = SimpleNamespace(
                    get_image_processor=Mock(side_effect=RuntimeError("backend unavailable")),
                )
                resolver = ProcessorResolver(
                    client, "custom/deployment", self.tokenizer,
                    workspace_id="workspace-a", deployment_id="deployment-a", revision="rev-a",
                )
                with self.assertRaises(ProcessorResolutionError) as caught:
                    prepare(row, self.tokenizer, resolver=resolver, row_index=7)
                error = caught.exception
                self.assertIn("Dataset row 7", str(error))
                self.assertIn("backend unavailable", str(error))
                self.assertEqual(error.model_id, "custom/deployment")
                self.assertIn("PyTRIO client.get_image_processor()", error.attempts)
                self.assertIn("get_image_processor failed: RuntimeError: backend unavailable", error.missing)
                self.assertIs(error.identity, resolver.identity)
                client.get_image_processor.assert_called_once_with()

    def test_prepare_preserves_explicit_processor_failure_and_cause(self):
        resolver = ProcessorResolver(
            self.client, "custom/deployment", self.tokenizer,
            media={"processor_model_id": "cached/processor"},
        )
        row = {"messages": [{"role": "user", "content": [
            {"type": "image", "image": b"not opened"},
        ]}]}
        cause = ValueError("cached processor unavailable")
        with patch("triotune.dataset.vision.MediaContext.get_processor", side_effect=cause):
            with self.assertRaises(ProcessorResolutionError) as caught:
                prepare_prompt(row, self.tokenizer, resolver=resolver, row_index=3)
        self.assertIn("Dataset row 3", str(caught.exception))
        self.assertIn("explicit data.media.processor_model_id", caught.exception.attempts)
        self.assertEqual(caught.exception.missing, (str(cause),))
        self.assertIs(caught.exception.__cause__, cause)

    def test_prepare_preserves_import_error_metadata_and_adds_row_location(self):
        error = ModuleNotFoundError("missing image backend", name="transformers")
        row = {"messages": [{"role": "user", "content": [
            {"type": "image", "image": b"not opened"},
        ]}]}
        with patch.object(type(self.resolver.context), "get_processor", side_effect=error):
            with self.assertRaises(ModuleNotFoundError) as caught:
                prepare_prompt(row, self.tokenizer, resolver=self.resolver, row_index=9)
        self.assertIs(caught.exception, error)
        self.assertEqual(error.name, "transformers")
        self.assertIn("Dataset row 9", str(error))
        self.assertIn("missing image backend", str(error))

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

    def test_qwen38_patch_adapter_preserves_images_and_completion_labels(self):
        component = SimpleNamespace(
            get_number_of_image_patches=lambda height, width: height * width,
            merge_size=2,
        )
        getter = Mock(return_value=component)
        resolver = ProcessorResolver(
            SimpleNamespace(get_image_processor=getter), "Qwen/Qwen3.8-27B", self.tokenizer,
        )
        images = [png("red"), png("blue")]
        result = prepare_sft({
            "prompt": [{"role": "user", "content": [
                {"type": "image", "image": images[0]},
                {"type": "image", "image": images[1]},
            ]}],
            "completion": [{"role": "assistant", "content": "A"}],
        }, self.tokenizer, resolver=resolver)

        chunks = [chunk for chunk in result.input.model_input.chunks if chunk.type == "image"]
        self.assertEqual([chunk.data for chunk in chunks], images)
        self.assertEqual([chunk.expected_tokens for chunk in chunks], [144, 144])
        for start, end in result.input.image_spans:
            self.assertEqual(result.labels[start:end], [-100] * (end - start))
        self.assertEqual(
            [label for label in result.labels if label != -100],
            self.tokenizer.encode("A") + [self.tokenizer.eos_token_id],
        )
        self.assertEqual(len(result.target_tokens), len(result.model_input))
        getter.assert_called_once_with()

    def test_qwen38_patch_estimator_matches_native_preprocessing_grid(self):
        try:
            from transformers import Qwen2VLImageProcessor
        except ImportError:
            self.skipTest("Install triotune[vision] for native processor integration.")
        component = Qwen2VLImageProcessor(
            patch_size=16, merge_size=2, min_pixels=65536, max_pixels=16777216,
        )
        resolver = ProcessorResolver(
            SimpleNamespace(get_image_processor=lambda: component),
            "Qwen/Qwen3.8-27B", self.tokenizer,
        )
        processor = resolver.resolve_processor()
        with Image.new("RGB", (56, 56), "red") as first, Image.new("RGB", (320, 96), "blue") as second:
            native = component(images=[first, second], return_tensors="np")
            estimated = processor._get_num_multimodal_tokens(image_sizes=[(56, 56), (96, 320)])
        self.assertEqual(
            estimated["num_image_tokens"],
            [int(grid.prod()) // component.merge_size**2 for grid in native["image_grid_thw"]],
        )

    @unittest.skipUnless(
        os.environ.get("TRIOTUNE_TEST_NATIVE_IMAGE_MODELS") == "1",
        "Set TRIOTUNE_TEST_NATIVE_IMAGE_MODELS=1 with trusted local Qwen model caches.",
    )
    def test_cached_qwen_models_prepare_images_with_real_sdk_and_tokenizer(self):
        from modelscope import AutoTokenizer
        from pytrio.model.image_processor import get_image_processor
        from triotune.template import select_template

        for model_id in ("Qwen/Qwen3.5-4B", "Qwen/Qwen3.8-27B", "Qwen/Qwen4-35B-A3B"):
            with self.subTest(model=model_id):
                is_qwen4 = model_id == "Qwen/Qwen4-35B-A3B"
                tokenizer = AutoTokenizer.from_pretrained(
                    model_id, local_files_only=True, trust_remote_code=is_qwen4,
                )
                component = get_image_processor(model_id, local_files_only=True)
                getter = Mock(return_value=component)
                resolver = ProcessorResolver(SimpleNamespace(get_image_processor=getter), model_id, tokenizer)
                template = select_template(tokenizer, "qwen4_moe" if is_qwen4 else None)
                images = [png("red"), png("blue")]
                with patch(
                    "triotune.dataset.processor_resolver._sdk_component_adapter",
                    side_effect=AssertionError("Known models must select their own adapter"),
                ):
                    example = prepare_sft({
                        "prompt": [{"role": "user", "content": [
                            {"type": "image", "image": images[0]},
                            {"type": "text", "text": "Name the colors."},
                            {"type": "image", "image": images[1]},
                        ]}],
                        "completion": [{"role": "assistant", "content": "Red and blue."}],
                    }, tokenizer, resolver=resolver, template=template,
                        assistant_only_loss=is_qwen4, completion_only_loss=True,
                        chat_template_kwargs={"enable_thinking": False})
                with Image.new("RGB", (24, 24), "red") as first, Image.new("RGB", (24, 24), "blue") as second:
                    processed = component(images=[first, second], return_tensors="np")
                chunks = [chunk for chunk in example.model_input.chunks if chunk.type == "image"]
                self.assertEqual([chunk.data for chunk in chunks], images)
                self.assertEqual(
                    [chunk.expected_tokens for chunk in chunks],
                    [int(grid.prod()) // component.merge_size**2 for grid in processed["image_grid_thw"]],
                )
                self.assertEqual(len(example.labels), len(example.input))
                self.assertEqual(len(example.target_tokens), len(example.model_input))
                self.assertTrue(any(label != -100 for label in example.labels))
                for start, end in example.input.image_spans:
                    self.assertEqual(example.labels[start:end], [-100] * (end - start))
                self.assertIs(resolver.resolve_processor(), resolver.context.processor)
                getter.assert_called_once_with()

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
