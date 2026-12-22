"""Offline image preparation, actual SDK datums, CLI dispatch, and HTTP routes."""

import asyncio
import base64
import copy
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx

try:
    from PIL import Image
except ImportError:
    Image = None

from triotune.api import MediaConfig, SFTConfig, SupervisedLossInput
from triotune.dataset import (
    ImageLimits, ImagePromptExample, ImageSupervisedExample, MediaContext, PreparedInput,
    get_prepared_input, load_registered_dataset, load_rows, prepare_prompt, prepare_rows,
    prepare_sft, prepare_preference,
)
from triotune.template import Qwen4MoeTemplate


class VisionTokenizer:
    image_token = "<image>"
    chat_template = "native image test"
    eos_token_id = 2
    unk_token_id = 0

    def encode(self, text, **kwargs):
        return [999] if text == self.image_token else [ord(char) + 1000 for char in text]

    def decode(self, tokens, **kwargs):
        return "".join(chr(token - 1000) for token in tokens)

    def apply_chat_template(
        self, messages, *, tokenize=True, return_dict=False,
        return_assistant_tokens_mask=False, add_generation_prompt=False,
        chat_template=None, **kwargs,
    ):
        tokens, mask = [], []

        def append(piece, trainable=False):
            tokens.extend(piece)
            mask.extend([int(trainable)] * len(piece))

        for message in messages:
            assistant = message["role"] == "assistant"
            append(self.encode(message["role"] + ":"))
            content = message["content"]
            if isinstance(content, str):
                append(self.encode(content), assistant)
            else:
                for block in content:
                    if block["type"] == "text":
                        append(self.encode(block["text"]), assistant)
                    else:
                        append(self.encode(self.image_token))
            append(self.encode(";"), assistant)
        if add_generation_prompt:
            append(self.encode("assistant:"))
        if not tokenize:
            return self.decode(tokens)
        if return_dict or return_assistant_tokens_mask:
            result = {"input_ids": tokens}
            if return_assistant_tokens_mask:
                result["assistant_masks"] = mask
            return result
        return tokens


class VisionProcessor:
    """An expanded native processor double with an exact assistant token mask."""

    image_token = "<image>"

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.seen = []
        self.calls = 0
        self.omit_mask = False
        self.image_tokens = 3

    def apply_chat_template(self, messages, *, return_assistant_tokens_mask=False,
                            add_generation_prompt=False, **kwargs):
        tokens, mask = [], []
        self.calls += 1
        def append(piece, trainable=False):
            tokens.extend(piece)
            mask.extend([int(trainable)] * len(piece))
        for message in messages:
            append(self.tokenizer.encode(message["role"] + ":"))
            content = message["content"]
            if isinstance(content, str):
                append(self.tokenizer.encode(content), message["role"] == "assistant")
            else:
                for block in content:
                    if block["type"] == "text":
                        append(self.tokenizer.encode(block["text"]), message["role"] == "assistant")
                    else:
                        image = block["image"]
                        self.seen.append((image, image.getpixel((0, 0))))
                        append([999] * self.image_tokens)
            append(self.tokenizer.encode(";"), message["role"] == "assistant")
        if add_generation_prompt:
            append(self.tokenizer.encode("assistant:"))
        result = {"input_ids": tokens}
        if return_assistant_tokens_mask and not self.omit_mask:
            result["assistant_masks"] = mask
        return result


class Qwen4VisionTokenizer(VisionTokenizer):
    image_token = "<|image_pad|>"

    def tokenize_segment(self, text, *, allow_special):
        controls = {
            "<|vision_start|>": 998,
            "<|image_pad|>": 999,
            "<|vision_end|>": 997,
        }
        result, index = [], 0
        while index < len(text):
            control = next((value for marker, value in controls.items()
                            if allow_special and text.startswith(marker, index)), None)
            if control is not None:
                result.append(control)
                index += len(next(marker for marker, value in controls.items() if value == control))
            else:
                result.append(ord(text[index]) + 1000)
                index += 1
        return result


class Qwen4ChatEncoder:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def encode(self, messages, *, add_generation_prompt=False, **kwargs):
        segments = []

        def add(text, *, special=False, trainable=False):
            segments.append(SimpleNamespace(
                text=text, allow_special=special, trainable=trainable,
            ))

        for message in messages:
            assistant = message["role"] == "assistant"
            add(message["role"] + ":")
            content = message["content"]
            if isinstance(content, str):
                add(content, trainable=assistant)
            else:
                for block in content:
                    if block["type"] == "text":
                        add(block["text"], trainable=assistant)
                    else:
                        add("<|vision_start|><|image_pad|><|vision_end|>", special=True)
            add(";", trainable=assistant)
        if add_generation_prompt:
            add("assistant:")
        return segments


class Qwen4VisionProcessor:
    """Qwen4 contract double: native processor expands one image pad per image."""

    image_token = "<|image_pad|>"
    chat_template = None

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.template = Qwen4MoeTemplate(tokenizer)
        self.image_tokens = 3

    def apply_chat_template(self, messages, *, tokenize, return_dict,
                            add_generation_prompt=False, **kwargs):
        tokens = self.template.render(
            messages, add_generation_prompt=add_generation_prompt, **kwargs,
        )
        expanded = []
        for token in tokens:
            expanded.extend([token] * self.image_tokens if token == 999 else [token])
        return {"input_ids": expanded, "pixel_values": ["processed"]}


def png(color="red"):
    with Image.new("RGB", (56, 56), color) as image, io.BytesIO() as buffer:
        image.save(buffer, format="PNG")
        return buffer.getvalue()


def messages(source):
    return [{"role": "user", "content": [
        {"type": "text", "text": "before"}, {"type": "image", "image": source},
        {"type": "text", "text": "after"},
    ]}, {"role": "assistant", "content": "A"}]


@unittest.skipIf(Image is None, "Install triotune[vision].")
class ImagePreparePipelineTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = VisionTokenizer()
        self.processor = VisionProcessor(self.tokenizer)
        self.media = MediaContext(MediaConfig(enabled=True), processor=self.processor)

    def test_single_prepare_processor_and_sdk_see_identical_bytes(self):
        data = png()
        row = {"messages": messages(data), "answer": "preserved"}
        original = copy.deepcopy(row)
        example = prepare_sft(row, self.tokenizer, media=self.media, assistant_only_loss=True)
        self.assertIsInstance(example, ImageSupervisedExample)
        chunk = next(chunk for chunk in example.model_input.chunks if chunk.type == "image")
        self.assertEqual(chunk.data, data)
        self.assertEqual(chunk.expected_tokens, 3)
        with Image.open(io.BytesIO(chunk.data)) as image:
            self.assertEqual(image.getpixel((0, 0)), self.processor.seen[0][1])
        with self.assertRaises(ValueError):
            self.processor.seen[0][0].getpixel((0, 0))  # Decoder handles closed.
        for start, end in example.input.image_spans:
            self.assertEqual(example.labels[start:end], [-100] * (end - start))
        datum = SupervisedLossInput(example.model_input, example.target_tokens).to_datum()
        self.assertEqual(len(datum.model_input), len(datum.loss_fn_inputs["target_tokens"].data))
        self.assertTrue(datum.model_input.has_images)
        self.assertEqual(row, original)
        with self.assertRaisesRegex(ValueError, "converted"):
            _ = example.input_ids

    def test_prompt_pair_preference_and_batch_share_image_context(self):
        data = png()
        dialogue = messages(data)
        prompt = prepare_prompt({"messages": dialogue[:1]}, self.tokenizer, media=self.media)
        self.assertIsInstance(prompt, ImagePromptExample)
        self.assertIs(get_prepared_input(prompt), prompt.input)
        with self.assertRaises(ValueError):
            _ = prompt.tokens
        text_prompt = prepare_prompt({"messages": "plain"}, self.tokenizer)
        text_input = get_prepared_input(text_prompt)
        self.assertEqual(text_input.text_tokens(), text_prompt.tokens)
        self.assertEqual(text_input.text, text_prompt.text)
        self.assertEqual(text_input.image_spans, ())
        pair = {"prompt": dialogue[:1], "completion": dialogue[1:]}
        example = prepare_sft(pair, self.tokenizer, media=self.media)
        self.assertTrue(all(label == -100 for label in example.labels[:len(prompt.input)]))
        self.assertEqual(example.labels[len(prompt.input):], self.tokenizer.encode("A;"))
        preference = prepare_preference(
            {"messages": dialogue[:1], "chosen": "A", "rejected": "B"},
            self.tokenizer, media=self.media,
        )
        self.assertTrue(preference.sequence("chosen").model_input.has_images)
        prepared = prepare_rows([pair], self.tokenizer, format="sft", media=self.media)
        self.assertEqual(prepared[0].input.model_input, example.input.model_input)

    def test_file_context_survives_registry_and_direct_prepare(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "a.png").write_bytes(png())
            path = root / "train.jsonl"
            path.write_text(json.dumps({"messages": messages("a.png")}) + "\n")
            direct = prepare_rows(path, self.tokenizer, format="sft", media=self.media)[0]
            loaded = load_registered_dataset(str(path)).data[0]
            registered = prepare_sft(loaded, self.tokenizer, media=self.media)
            self.assertEqual(direct.model_input, registered.model_input)
            (root / "a.png").write_bytes(b"bad")
            for row in (loaded, list(load_rows(path))[0]):
                with self.assertRaisesRegex(ValueError, r"train.jsonl:1.messages\[0\].content\[1\].*corrupt"):
                    prepare_sft(row, self.tokenizer, media=self.media)

    def test_masks_truncation_policy_and_limits_fail_with_context(self):
        row = {"messages": messages(png())}
        with self.assertRaisesRegex(ValueError, "Dataset row 8.messages.*media.enabled"):
            prepare_sft(row, self.tokenizer, row_index=8, media={"enabled": False})
        with self.assertRaisesRegex(ValueError, "Dataset row 9.messages.*max_bytes=1"):
            prepare_sft(row, self.tokenizer, row_index=9,
                        media=MediaContext(MediaConfig(enabled=True), self.processor, limits=ImageLimits(max_bytes=1)))
        self.processor.omit_mask = True
        tokenizer_template = self.tokenizer.apply_chat_template
        self.tokenizer.apply_chat_template = None
        try:
            with self.assertRaisesRegex(ValueError, "assistant_masks"):
                prepare_sft(row, self.tokenizer, media=self.media, assistant_only_loss=True)
        finally:
            self.tokenizer.apply_chat_template = tokenizer_template
        self.processor.omit_mask = False
        full = prepare_sft(row, self.tokenizer, media=self.media)
        start, end = full.input.image_spans[0]
        for maximum in (start + 1, end - 1):
            with self.assertRaisesRegex(ValueError, r"text tokens=.*visual tokens=.*not truncated"):
                prepare_sft(row, self.tokenizer, media=self.media, max_length=maximum)
        self.processor.image_tokens = 0
        with self.assertRaisesRegex(ValueError, "marker count"):
            prepare_sft(row, self.tokenizer, media=self.media)
        self.processor.image_tokens = 1
        with self.assertRaisesRegex(ValueError, "native per-image"):
            prepare_sft(row, self.tokenizer, media=self.media)

    def test_multiple_images_and_native_single_marker_lengths(self):
        red, blue = png("red"), png("blue")
        row = {"messages": messages(red)}
        row["messages"][0]["content"].extend([
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(blue).decode()}},
            {"type": "text", "text": "last"},
        ])
        self.processor.image_tokens = 1
        self.processor._get_num_multimodal_tokens = lambda **kwargs: {"num_image_tokens": [3, 5]}
        result = prepare_sft(row, self.tokenizer, media=self.media, assistant_only_loss=True)
        chunks = [chunk for chunk in result.input.model_input.chunks if chunk.type == "image"]
        self.assertEqual([chunk.data for chunk in chunks], [red, blue])
        self.assertEqual([chunk.expected_tokens for chunk in chunks], [3, 5])
        self.processor.image_tokens = 4
        with self.assertRaisesRegex(ValueError, "disagrees"):
            prepare_sft(row, self.tokenizer, media=self.media)
        row["messages"][0]["content"][0]["text"] = "literal <image> marker"
        with self.assertRaisesRegex(ValueError, r"messages\[0\].content\[0\].*reserved"):
            prepare_sft(row, self.tokenizer, media=self.media)

    def test_adjacent_images_use_native_per_image_lengths(self):
        red, blue = png("red"), png("blue")
        self.processor.image_tokens = 1
        self.processor._get_num_multimodal_tokens = lambda **kwargs: {"num_image_tokens": [3, 5]}
        row = {"messages": [
            {"role": "user", "content": [
                {"type": "image", "image": red}, {"type": "image", "image": blue},
            ]},
            {"role": "assistant", "content": "A"},
        ]}

        result = prepare_sft(row, self.tokenizer, media=self.media, assistant_only_loss=True)

        chunks = [chunk for chunk in result.input.model_input.chunks if chunk.type == "image"]
        self.assertEqual([chunk.data for chunk in chunks], [red, blue])
        self.assertEqual([chunk.expected_tokens for chunk in chunks], [3, 5])
        self.assertEqual([end - start for start, end in result.input.image_spans], [3, 5])
        for start, end in result.input.image_spans:
            self.assertEqual(result.labels[start:end], [-100] * (end - start))

        self.processor.image_tokens = 4
        self.processor._get_num_multimodal_tokens = lambda **kwargs: {"num_image_tokens": [4, 4]}
        expanded = prepare_sft(row, self.tokenizer, media=self.media, assistant_only_loss=True)
        self.assertEqual(
            [end - start for start, end in expanded.input.image_spans], [4, 4],
        )
        self.assertEqual(
            [chunk.expected_tokens for chunk in expanded.input.model_input.chunks if chunk.type == "image"],
            [4, 4],
        )

    def test_qwen4_native_segments_align_with_expanded_processor_images(self):
        tokenizer = Qwen4VisionTokenizer()
        processor = Qwen4VisionProcessor(tokenizer)
        template = Qwen4MoeTemplate(tokenizer)
        media = MediaContext(MediaConfig(enabled=True), processor=processor)
        row = {"messages": messages(png())[:1] + [
            {"role": "assistant", "content": "prior answer"},
            {"role": "user", "content": "follow-up"},
            {"role": "assistant", "content": "A"},
        ]}

        result = prepare_sft(
            row, tokenizer, media=media, template=template, assistant_only_loss=True,
        )

        self.assertEqual([end - start for start, end in result.input.image_spans], [3])
        image_start, image_end = result.input.image_spans[0]
        self.assertEqual(result.labels[image_start:image_end], [-100] * 3)
        expected = template.encode_with_mask(row["messages"])
        expanded_ids = []
        expanded_mask = []
        for token, bit in zip(expected["input_ids"], expected["assistant_mask"]):
            if token == 999:
                expanded_ids.extend([-1] * 3)
                expanded_mask.extend([0] * 3)
            else:
                expanded_ids.append(token)
                expanded_mask.append(bit)
        actual_input = []
        for chunk in result.input.model_input.chunks:
            if chunk.type == "image":
                actual_input.extend([-1] * chunk.expected_tokens)
            else:
                actual_input.extend(chunk.tokens)
        self.assertEqual(actual_input, expanded_ids)
        causal_input = []
        for chunk in result.model_input.chunks:
            if chunk.type == "image":
                causal_input.extend([-1] * chunk.expected_tokens)
            else:
                causal_input.extend(chunk.tokens)
        self.assertEqual(causal_input, expanded_ids[:-1])
        self.assertEqual(result.loss_mask, expanded_mask)
        self.assertEqual(result.labels, [
            token if bit else -100 for token, bit in zip(expanded_ids, expanded_mask)
        ])
        self.assertEqual(result.target_tokens, result.labels[1:])
        self.assertEqual(len(result.model_input), len(result.target_tokens))

        full_text = prepare_sft(row, tokenizer, media=media, template=template)
        offset = 0
        for chunk in full_text.input.model_input.chunks:
            expected_labels = [-100] * chunk.expected_tokens if chunk.type == "image" else chunk.tokens
            self.assertEqual(
                full_text.labels[offset:offset + len(expected_labels)], expected_labels,
            )
            offset += len(expected_labels)

        prompt_messages, completion_messages = row["messages"][:-1], row["messages"][-1:]
        prompt = prepare_prompt(
            {"messages": prompt_messages}, tokenizer, media=media, template=template,
        )
        completion_only = prepare_sft(
            {"prompt": prompt_messages, "completion": completion_messages},
            tokenizer, media=media, template=template, completion_only_loss=True,
        )
        self.assertTrue(all(label == -100 for label in completion_only.labels[:len(prompt.input)]))
        self.assertTrue(any(label != -100 for label in completion_only.labels[len(prompt.input):]))
        combined = prepare_sft(
            {"prompt": prompt_messages, "completion": completion_messages},
            tokenizer, media=media, template=template,
            completion_only_loss=True, assistant_only_loss=True,
        )
        self.assertTrue(all(label == -100 for label in combined.labels[:len(prompt.input)]))
        self.assertEqual(combined.labels[len(prompt.input):], result.labels[len(prompt.input):])

        with self.assertRaisesRegex(ValueError, r"text tokens=.*visual tokens=.*total tokens=.*not truncated"):
            prepare_sft(
                row, tokenizer, media=media, template=template,
                assistant_only_loss=True, max_length=len(result.input) - 1,
            )

        processor.image_tokens = 1
        one_token_image = prepare_sft(
            row, tokenizer, media=media, template=template, assistant_only_loss=True,
        )
        self.assertEqual([end - start for start, end in one_token_image.input.image_spans], [1])

        prompt = prepare_prompt(
            {"messages": row["messages"][:1]}, tokenizer,
            media=media, template=template,
        )
        self.assertIsInstance(prompt, ImagePromptExample)
        self.assertEqual([end - start for start, end in prompt.input.image_spans], [1])

    def test_generic_processor_loading_does_not_filter_model_names(self):
        calls = []
        processor = VisionProcessor(self.tokenizer)

        class AutoProcessor:
            @classmethod
            def from_pretrained(cls, model_id, **kwargs):
                calls.append((model_id, kwargs))
                return processor

        model_id = "ExampleOrg/vision-chat-custom"
        resource_id = "ExampleOrg/native-vision-assets"
        self.tokenizer.name_or_path = "ExampleOrg/different-tokenizer-assets"
        media = MediaContext(
            MediaConfig(enabled=True, processor_model_id=resource_id), model_id=model_id,
        )
        with patch.dict(sys.modules, {"transformers": SimpleNamespace(AutoProcessor=AutoProcessor)}):
            result = prepare_sft(
                {"messages": messages(png())}, self.tokenizer,
                media=media, assistant_only_loss=True,
            )

        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], resource_id)
        self.assertTrue(calls[0][1]["local_files_only"])
        self.assertIs(calls[0][1]["tokenizer"], self.tokenizer)
        self.assertEqual([end - start for start, end in result.input.image_spans], [3])
        start, end = result.input.image_spans[0]
        self.assertEqual(result.labels[start:end], [-100] * 3)

    def test_processor_resource_comes_from_tokenizer_before_deployment_id(self):
        calls = []
        processor = VisionProcessor(self.tokenizer)
        tokenizer_resource = "ExampleOrg/native-tokenizer-and-processor"
        self.tokenizer.name_or_path = tokenizer_resource

        class AutoProcessor:
            @classmethod
            def from_pretrained(cls, model_id, **kwargs):
                calls.append((model_id, kwargs))
                return processor

        media = MediaContext(
            MediaConfig(enabled=True), model_id="Qwen/Qwen3.5-4B:peft:256k",
        )
        with patch.dict(sys.modules, {"transformers": SimpleNamespace(AutoProcessor=AutoProcessor)}):
            result = prepare_sft(
                {"messages": messages(png())}, self.tokenizer,
                media=media, assistant_only_loss=True,
            )

        self.assertEqual(calls[0][0], tokenizer_resource)
        self.assertEqual([end - start for start, end in result.input.image_spans], [3])

    def test_resolved_client_resource_precedes_tokenizer_name_and_deployment_alias(self):
        calls = []
        processor = VisionProcessor(self.tokenizer)
        self.tokenizer.name_or_path = "ExampleOrg/tokenizer-fallback"

        class AutoProcessor:
            @classmethod
            def from_pretrained(cls, model_id, **kwargs):
                calls.append(model_id)
                return processor

        media = MediaContext(
            MediaConfig(enabled=True),
            model_id="Qwen/Qwen3.5-4B:peft:256k",
            processor_model_id="ControlOrg/resolved-model-assets",
        )
        with patch.dict(sys.modules, {"transformers": SimpleNamespace(AutoProcessor=AutoProcessor)}):
            prepare_sft({"messages": messages(png())}, self.tokenizer, media=media)

        self.assertEqual(calls, ["ControlOrg/resolved-model-assets"])

    def test_control_resolved_processor_resource_uses_same_tokenizer(self):
        calls = []
        processor = VisionProcessor(self.tokenizer)

        class AutoProcessor:
            @classmethod
            def from_pretrained(cls, model_id, **kwargs):
                calls.append((model_id, kwargs))
                return processor

        transformers = SimpleNamespace(AutoProcessor=AutoProcessor)
        with patch.dict(sys.modules, {"transformers": transformers}):
            media = MediaContext(
                MediaConfig(enabled=True),
                model_id="Qwen/Qwen3.5-4B:peft:256k",
                processor_model_id="ControlOrg/qwen35-assets",
            )
            result = prepare_sft(
                {"messages": messages(png())}, self.tokenizer,
                media=media, assistant_only_loss=True,
            )

        self.assertEqual(calls[0][0], "ControlOrg/qwen35-assets")
        self.assertIs(calls[0][1]["tokenizer"], self.tokenizer)
        self.assertEqual([end - start for start, end in result.input.image_spans], [3])

    def test_deployment_id_without_resource_mapping_fails_before_processor_load(self):
        calls = []

        class AutoProcessor:
            @classmethod
            def from_pretrained(cls, model_id, **kwargs):
                calls.append(model_id)
                raise AssertionError("deployment IDs must not be loaded as processor resources")

        tokenizer = VisionTokenizer()
        media = MediaContext(
            MediaConfig(enabled=True), model_id="Qwen/Qwen3.5-4B:peft:256k",
        )
        with patch.dict(sys.modules, {"transformers": SimpleNamespace(AutoProcessor=AutoProcessor)}):
            with self.assertRaisesRegex(ValueError, "processor_model_id.*name_or_path.*not assumed"):
                prepare_sft({"messages": messages(png())}, tokenizer, media=media)

        self.assertEqual(calls, [])

    def test_shift_rejects_a_final_image_chunk_without_text_tail(self):
        class NoTrailingTextProcessor(VisionProcessor):
            def apply_chat_template(self, *args, **kwargs):
                output = super().apply_chat_template(*args, **kwargs)
                suffix = self.tokenizer.encode(";")
                if output["input_ids"][-len(suffix):] == suffix:
                    del output["input_ids"][-len(suffix):]
                    if "assistant_masks" in output:
                        del output["assistant_masks"][-len(suffix):]
                return output

        processor = NoTrailingTextProcessor(self.tokenizer)
        media = MediaContext(MediaConfig(enabled=True), processor=processor)
        row = {"messages": [
            {"role": "assistant", "content": "A"},
            {"role": "user", "content": [{"type": "image", "image": png()}]},
        ]}
        with self.assertRaisesRegex(ValueError, "split an image"):
            prepare_sft(row, self.tokenizer, media=media)

    def test_image_length_limits_report_text_and_visual_counts(self):
        image_row = {"messages": messages(png())}
        prompt = prepare_prompt(image_row, self.tokenizer, media=self.media)
        text_tokens = len(prompt.input) - sum(end - start for start, end in prompt.input.image_spans)
        visual_tokens = sum(end - start for start, end in prompt.input.image_spans)
        total = len(prompt.input)
        with self.assertRaisesRegex(
            ValueError,
            rf"text tokens={text_tokens}, visual tokens={visual_tokens}, total tokens={total}",
        ):
            prepare_prompt(image_row, self.tokenizer, media=self.media, max_length=total - 1)

        sft_row = {"messages": messages(png())}
        full = prepare_sft(sft_row, self.tokenizer, media=self.media)
        sft_visual = sum(end - start for start, end in full.input.image_spans)
        sft_text = len(full.input) - sft_visual
        sft_total = len(full.input)
        with self.assertRaisesRegex(
            ValueError,
            rf"text tokens={sft_text}, visual tokens={sft_visual}, total tokens={sft_total}.*not truncated",
        ):
            prepare_sft(sft_row, self.tokenizer, media=self.media, max_length=sft_total - 1)

        preference_row = {
            "messages": messages(png()), "chosen": "chosen", "rejected": "rejected",
        }
        completion_tokens = len(self.tokenizer.encode("chosen")) + 1  # appended EOS
        with self.assertRaisesRegex(
            ValueError,
            rf"text tokens={text_tokens}, visual tokens={visual_tokens}, total tokens={total} "
            rf"\+ completion tokens={completion_tokens}, total tokens={total + completion_tokens}",
        ):
            prepare_preference(
                preference_row, self.tokenizer, media=self.media,
                max_length=total + completion_tokens - 1,
            )

    def test_prepared_input_never_loses_images_during_append_or_slice(self):
        example = prepare_sft({"messages": messages(png())}, self.tokenizer, media=self.media)
        prepared = example.input
        appended = prepared.append_text([77, 78])
        self.assertEqual(appended.image_spans, prepared.image_spans)
        self.assertTrue(appended.starts_with(prepared))
        self.assertEqual(appended.prefix(len(prepared)).model_input, prepared.model_input)
        self.assertEqual(PreparedInput.from_payload(prepared.to_payload()).model_input, prepared.model_input)
        with self.assertRaisesRegex(ValueError, "split an image"):
            prepared.prefix(prepared.image_spans[0][0] + 1)

@unittest.skipIf(Image is None, "Install triotune[vision].")
class SFTImageEntryTests(unittest.TestCase):
    def assert_matches_public_api(self, datum, tokenizer, processor):
        from triotune.api import causal_datum, prepare_sft

        prepared = prepare_sft(
            {"messages": messages(png())}, tokenizer,
            media=MediaContext(MediaConfig(enabled=True), processor=processor),
        )
        expected = causal_datum(prepared.input, prepared.target_tokens)
        self.assertEqual(datum.model_dump(), expected.model_dump())

    def test_python_trainer_submits_real_image_datums(self):
        from test_sft_trainer import _Client, _Run
        from triotune.trainer import SFTTrainer

        client = _Client()
        tokenizer = VisionTokenizer()
        client.get_tokenizer = lambda: tokenizer
        processor = VisionProcessor(tokenizer)
        with patch("triotune.trainer.sft_trainer.trio.ServiceClient") as service, patch(
            "triotune.utils.metrics.swanlab.init", return_value=_Run()
        ):
            service.return_value.create_lora_training_client.return_value = client
            trainer = SFTTrainer(
                "test-model", args=SFTConfig(data={"media": {"enabled": True}}),
                train_dataset=[{"messages": messages(png())}], processor=processor,
            )
            async def run():
                try:
                    await trainer.train()
                    await trainer.evaluate([{"messages": messages(png())}])
                finally:
                    await trainer.close()
            asyncio.run(run())
        self.assertEqual(client.optim_calls, 1)
        self.assertEqual(client.eval_calls, 1)
        self.assert_matches_public_api(client.datums[0], tokenizer, processor)
        self.assertTrue(client.datums[0].model_input.has_images)
        self.assertEqual(next(c.data for c in client.datums[0].model_input.chunks if c.type == "image"), png())

    def test_cli_loads_processor_and_submits_same_image_bytes(self):
        from importlib.util import find_spec
        if find_spec("transformers") is None:
            self.skipTest("Install vision processor dependencies.")
        from test_sft_trainer import _Client, _Run
        from triotune.cli.main import main

        client = _Client()
        tokenizer = VisionTokenizer()
        client.get_tokenizer = lambda: tokenizer
        processor = VisionProcessor(tokenizer)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "a.png").write_bytes(png())
            (root / "train.jsonl").write_text(json.dumps({"messages": messages("a.png")}) + "\n")
            (root / "recipe.yaml").write_text(
                "model: {name: test-model}\ndata:\n  train_dataset: [./train.jsonl]\n"
                "  media: {enabled: true, processor_model_id: test-model-assets}\n"
                "training: {max_steps: 1}\n"
                "evaluation: {after_train: false}\nreporting: {report_to: null}\n"
            )
            with patch("triotune.trainer.sft_trainer.trio.ServiceClient") as service, patch(
                "triotune.trainer.sft_trainer.inspect_local_media_adapter", return_value={"status": "unverified"}
            ), patch("triotune.trainer.sft_trainer.require_media_dependencies"), patch(
                "triotune.utils.metrics.swanlab.init", return_value=_Run()
            ), patch("transformers.AutoProcessor.from_pretrained", return_value=processor) as load:
                service.return_value.create_lora_training_client.return_value = client
                result = main(["sft", "--config", str(root / "recipe.yaml"), "--output-format", "json"])
            self.assertEqual(result, 0)
            load.assert_called_once()
            self.assertEqual(load.call_args.args[0], "test-model-assets")
            self.assertTrue(load.call_args.kwargs["local_files_only"])
            self.assertIs(load.call_args.kwargs["tokenizer"], tokenizer)
        self.assert_matches_public_api(client.datums[0], tokenizer, processor)
        self.assertTrue(client.datums[0].model_input.has_images)
        self.assertEqual(next(c.data for c in client.datums[0].model_input.chunks if c.type == "image"), png())


@unittest.skipIf(Image is None, "Install triotune[vision].")
class HTTPImageEntryTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        try:
            import fastapi, openai
        except ImportError:
            self.skipTest("Install openai-proxy dependencies.")
        from triotune.agentrl import PyTRIOAgentSampler, SamplingSnapshot
        from triotune.agentrl.integrations.openai import PyTRIOBackend, OpenAIProxyServer, OpenAISession
        from triotune.agentrl.types import ExecutionContext

        self.tokenizer = VisionTokenizer()
        self.processor = VisionProcessor(self.tokenizer)
        self.prompts = []
        async def sample_async(*, prompt, **kwargs):
            self.prompts.append(prompt)
            output = self.tokenizer.encode("A;")
            return SimpleNamespace(sequences=[SimpleNamespace(
                tokens=output, logprobs=[-0.2] * len(output), stop_reason="stop",
            )], input_tokens=len(prompt), output_tokens=len(output))
        self.snapshot = SamplingSnapshot("image-snapshot", PyTRIOAgentSampler(
            SimpleNamespace(sample_async=sample_async), self.tokenizer, inline_decode=True,
        ), self.tokenizer, policy_version=0)
        self.backend = PyTRIOBackend(
            self.snapshot, model="test-model", media={"enabled": True}, processor=self.processor,
        )
        def session_factory(session_id):
            return OpenAISession(session_id=session_id, training=True, context=ExecutionContext(
                rollout_id="image-rollout", group_id="image-group", task_id="image-task",
                episode_id="image-episode", sample_index=0,
                snapshot_id="image-snapshot", policy_version=0,
            ))
        self.proxy = OpenAIProxyServer(backend=self.backend, session_factory=session_factory)
        self.http = httpx.AsyncClient(transport=httpx.ASGITransport(app=self.proxy.create_app()), base_url="http://test")
        self.data_url = "data:image/png;base64," + base64.b64encode(png()).decode()

    async def asyncTearDown(self):
        if hasattr(self, "http"):
            await self.http.aclose()

    def payload(self, endpoint, source=None):
        source = self.data_url if source is None else source
        if endpoint == "/v1/chat/completions":
            return {"model": "test-model", "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": source}}, {"type": "text", "text": "Q"},
            ]}]}
        return {"model": "test-model", "input": [{"role": "user", "content": [
            {"type": "input_image", "image_url": source}, {"type": "input_text", "text": "Q"},
        ]}]}

    async def test_both_http_protocols_preserve_images_and_session_evidence(self):
        for endpoint in ("/v1/chat/completions", "/v1/responses"):
            response = await self.http.post(endpoint, json=self.payload(endpoint))
            self.assertEqual(response.status_code, 200, response.text)
            self.assertTrue(self.prompts[-1].has_images)
            self.assertEqual(next(c.data for c in self.prompts[-1].chunks if c.type == "image"), png())
            session = self.proxy.sessions[response.headers["X-Triotune-Session-Id"]]
            interaction = session.interactions[0]
            self.assertIsNone(interaction.input_ids)
            self.assertIsNotNone(interaction.prepared_input)
            self.assertEqual(response.json()["_triotune_sampling"]["input_length"], len(self.prompts[-1]))
            self.assertNotIn("data", response.json()["_triotune_sampling"])
            session.finish()
            json.dumps(session._jsonable(session.export_trajectory()))

    async def test_local_paths_bad_images_and_remote_policy_are_clear_400s(self):
        for endpoint in ("/v1/chat/completions", "/v1/responses"):
            for source, expected in (("/etc/passwd", "HTTP(S)"), ("https://user:secret@example.org/a", "allow_remote"),
                                     ("data:image/png;base64,YmFk", "corrupt")):
                response = await self.http.post(endpoint, json=self.payload(endpoint, source))
                self.assertEqual(response.status_code, 400, response.text)
                self.assertIn(expected, response.text)
                self.assertIn("content[0]", response.text)
                self.assertNotIn("secret", response.text)
        self.assertEqual(self.prompts, [])

    async def test_continuation_retains_exact_images_and_rejects_changed_history(self):
        for endpoint in ("/v1/chat/completions", "/v1/responses"):
            first = await self.http.post(endpoint, json=self.payload(endpoint))
            self.assertEqual(first.status_code, 200, first.text)
            session_id = first.headers["X-Triotune-Session-Id"]
            payload = self.payload(endpoint)
            key = "messages" if endpoint == "/v1/chat/completions" else "input"
            output = [first.json()["choices"][0]["message"]] if key == "messages" else first.json()["output"]
            payload[key] += output + [{"role": "user", "content": "next"}]
            second = await self.http.post(endpoint, json=payload, headers={"X-Triotune-Session-Id": session_id})
            self.assertEqual(second.status_code, 200, second.text)
            self.assertEqual(next(c.data for c in self.prompts[-2].chunks if c.type == "image"),
                             next(c.data for c in self.prompts[-1].chunks if c.type == "image"))
            bad = copy.deepcopy(payload)
            bad[key][0]["content"][-1]["text"] = "tampered"
            count = len(self.prompts)
            rejected = await self.http.post(endpoint, json=bad, headers={
                "X-Triotune-Session-Id": session_id,
                "X-Triotune-Parent-Interaction-Id": first.headers["X-Triotune-Interaction-Id"],
            })
            self.assertEqual(rejected.status_code, 400, rejected.text)
            self.assertIn("changed the parent", rejected.text)
            self.assertEqual(len(self.prompts), count)

    async def test_remote_timeout_and_cancellation_close_response_and_client(self):
        self.backend.media.config.allow_remote = True
        started = asyncio.Event()
        released = asyncio.Event()

        class Stream(httpx.AsyncByteStream):
            def __init__(self, error=None):
                self.closed = False
                self.error = error

            async def __aiter__(self):
                started.set()
                if self.error:
                    raise self.error
                await released.wait()
                yield png()

            async def aclose(self):
                self.closed = True

        for error in (httpx.ReadTimeout("secret download URL"), None):
            with self.subTest(error=type(error).__name__):
                started.clear()
                stream = Stream(error)
                downloader = httpx.AsyncClient(transport=httpx.MockTransport(
                    lambda request: httpx.Response(200, stream=stream, headers={"content-type": "image/png"})
                ))
                with patch("httpx.AsyncClient", return_value=downloader):
                    task = asyncio.create_task(self.http.post(
                        "/v1/chat/completions", json=self.payload("/v1/chat/completions", "https://user:secret@example.org/a")
                    ))
                    await asyncio.wait_for(started.wait(), 3)
                    if error:
                        response = await task
                        self.assertEqual(response.status_code, 400)
                        self.assertIn("timeout=10.0s", response.text)
                        self.assertNotIn("secret", response.text)
                    else:
                        task.cancel()
                        with self.assertRaises(asyncio.CancelledError):
                            await task
                self.assertTrue(stream.closed)
                self.assertTrue(downloader.is_closed)
        self.assertEqual(self.prompts, [])
