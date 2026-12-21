"""Structural adapter checks without model downloads or remote clients."""

import copy
import sys
import unittest
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from triotune.agentrl.runtime.conversation import ChatTemplateRenderer, PrefixCache
from triotune.api.cli_args import SFTConfig
from triotune.dataset import prepare_prompt, prepare_sft
from triotune.template import Qwen4MoeTemplate, select_template
from triotune.utils.checkpoint import TrainingCheckpoint


class SegmentTokenizer:
    """Make native data/control encodings distinct; forbid flattened encoding."""

    def tokenize_segment(self, text, *, allow_special):
        controls = {
            "<|im_end|>": 1,
            "<think>": 2,
            "</think>": 3,
            "<tool_call>": 4,
            "</tool_call>": 5,
        }
        if allow_special and text in controls:
            return [controls[text]]
        return [ord(char) + 10 for char in text]

    def apply_chat_template(self, *args, **kwargs):
        raise AssertionError("The selected template must own chat rendering.")

    def encode(self, *args, **kwargs):
        raise AssertionError("Native segments must never pass through encode().")


def segment(text, *, special=False, trainable=False):
    return SimpleNamespace(text=text, allow_special=special, trainable=trainable)


class Qwen4TemplateTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = SegmentTokenizer()
        # A fixed structural fixture lets the adapter tests inspect alignment
        # independently of the production Qwen4 serializer's implementation.
        self.segments = [
            segment("<|im_start|>system\n", special=True),
            segment("same <|im_end|>"),
            segment("<|im_end|>", special=True),
            segment("<|im_start|>user\n", special=True),
            segment("same <|im_end|>"),
            segment("<|im_end|>", special=True),
            segment("<|im_start|>assistant\n", special=True),
            segment("<think>", special=True),
            segment("reason", trainable=True),
            segment("</think>", special=True, trainable=True),
            segment("same <|im_end|>", trainable=True),
            segment("<tool_call>", special=True, trainable=True),
            segment("<function=echo>\n", trainable=True),
            segment("literal <tool_call>", trainable=True),
            segment("</tool_call>", special=True, trainable=True),
            segment("<|im_end|>", special=True, trainable=True),
            segment("\n"),
            segment("<|im_start|>tool\n", special=True),
            segment("same <|im_end|>"),
            segment("<|im_end|>", special=True),
        ]
        self.encoder = Mock()
        self.encoder.encode.return_value = self.segments
        encoder_type = patch.object(
            sys.modules[__name__], "Qwen4ChatEncoder",
            return_value=self.encoder, create=True,
        )
        encoder_type.start()
        self.addCleanup(encoder_type.stop)
        self.messages = [
            {"role": role, "content": "same <|im_end|>"}
            for role in ("system", "user", "assistant", "tool")
        ]
        self.template = select_template(self.tokenizer, "qwen4_moe")

    def test_masks_follow_structural_segments_not_repeated_content(self):
        output = self.template.encode_with_mask(self.messages)
        expected = [
            token
            for piece in self.segments if piece.trainable
            for token in self.tokenizer.tokenize_segment(piece.text, allow_special=piece.allow_special)
        ]
        self.assertEqual(len(output["input_ids"]), len(output["assistant_mask"]))
        self.assertEqual(
            [token for token, bit in zip(output["input_ids"], output["assistant_mask"]) if bit],
            expected,
        )
        self.assertEqual(
            output["input_ids"], self.template.render(self.messages, add_generation_prompt=False),
        )
        # Literal content contains the spelling of EOS but not its control ID.
        self.assertEqual(expected.count(1), 1)

    def test_native_thinking_and_tool_control_markers_keep_segment_boundaries(self):
        output = self.template.encode_with_mask(self.messages)
        ids = output["input_ids"]
        self.assertEqual(ids.count(2), 1)  # Native <think> control.
        self.assertEqual(ids.count(3), 1)  # Native </think> control.
        self.assertEqual(ids.count(4), 1)  # Native tool-call opener.
        self.assertEqual(ids.count(5), 1)  # Native tool-call closer.
        literal = self.tokenizer.tokenize_segment("literal <tool_call>", allow_special=False)
        self.assertTrue(any(
            ids[index:index + len(literal)] == literal
            for index in range(len(ids) - len(literal) + 1)
        ))

    def test_sft_uses_mask_and_truncates_labels_in_lockstep(self):
        output = self.template.encode_with_mask(self.messages)
        example = prepare_sft(
            {"messages": self.messages}, self.tokenizer,
            template=self.template, assistant_only_loss=True,
        )
        self.assertEqual(example.input_ids, output["input_ids"])
        self.assertEqual(example.loss_mask, output["assistant_mask"])
        self.assertEqual(example.labels, [
            token if bit else -100
            for token, bit in zip(output["input_ids"], output["assistant_mask"])
        ])
        limit = next(i for i, bit in enumerate(output["assistant_mask"]) if bit) + 2
        shorter = prepare_sft(
            {"messages": self.messages}, self.tokenizer,
            template=self.template, assistant_only_loss=True, max_length=limit,
        )
        self.assertEqual(shorter.input_ids, example.input_ids[:limit])
        self.assertEqual(shorter.labels, example.labels[:limit])
        with self.assertRaisesRegex(ValueError, "no next-token labels"):
            prepare_sft(
                {"messages": self.messages}, self.tokenizer,
                template=self.template, assistant_only_loss=True, max_length=2,
            )

    def test_generation_and_full_loss_never_construct_an_assistant_mask(self):
        with patch.object(Qwen4MoeTemplate, "encode_with_mask", side_effect=AssertionError("SFT only")):
            renderer = ChatTemplateRenderer(self.tokenizer, template_name="qwen4_moe")
            tokens = renderer.render(self.messages, [])
            prompt = prepare_prompt({"messages": self.messages}, self.tokenizer, template=self.template)
            self.assertEqual(tokens, prompt.input_ids)
            example = prepare_sft({"messages": self.messages}, self.tokenizer, template=self.template)
            self.assertEqual(example.input_ids, tokens)
            self.assertEqual(example.labels, tokens)
        self.assertFalse(any(
            "return_assistant_tokens_mask" in call.kwargs
            for call in self.encoder.encode.call_args_list
        ))

    def test_explicit_selection_config_and_cache(self):
        self.assertIsNone(select_template(self.tokenizer))
        self.assertIsNone(SFTConfig().data.template_name)
        self.assertEqual(SFTConfig(template_name="qwen4_moe").data.template_name, "qwen4_moe")
        configured = SFTConfig.from_modules({"data": {"template_name": "qwen4_moe"}})
        self.assertEqual(configured.data.template_name, "qwen4_moe")
        for invalid in ("qwen3", "auto", "", True):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    select_template(self.tokenizer, invalid)
                with self.assertRaises(ValueError):
                    SFTConfig(template_name=invalid)
        with self.assertRaisesRegex(TypeError, "native Qwen4 tokenizer"):
            select_template(object(), "qwen4_moe")
        cache = PrefixCache()
        renderer = ChatTemplateRenderer(self.tokenizer, template_name="qwen4_moe", prefix_cache=cache)
        first = renderer.render(self.messages, [])
        self.assertEqual(renderer.render(self.messages, []), first)
        self.assertEqual(cache.hits, 1)

    def test_bad_masks_and_messages_fail_without_guessing(self):
        for mask in ([1], [0, 2]):
            with patch.object(self.template, "encode_with_mask", return_value={
                "input_ids": [10, 11], "assistant_mask": mask,
            }), self.assertRaisesRegex(ValueError, "assistant token mask"):
                prepare_sft(
                    {"messages": self.messages}, self.tokenizer,
                    template=self.template, assistant_only_loss=True,
                )
        self.encoder.encode.return_value = [segment("only a user")]
        with self.assertRaisesRegex(ValueError, "assistant token mask"):
            prepare_sft(
                {"messages": [{"role": "user", "content": "hello"}]}, self.tokenizer,
                template=self.template, assistant_only_loss=True,
            )
        for invalid in ([], [{"role": "invalid", "content": "x"}], [{"role": "user", "content": [{"type": "image"}]}]):
            with self.subTest(invalid=invalid), self.assertRaises((TypeError, ValueError)):
                self.template.render(invalid)
        original = copy.deepcopy(self.messages)
        self.template.render(self.messages)
        self.assertEqual(self.messages, original)

    def test_checkpoint_identity_retains_only_an_explicit_template(self):
        with TemporaryDirectory() as root:
            for name in (None, "qwen4_moe"):
                config = SFTConfig(
                    template_name=name, checkpoint={"state_dir": root}, output={"enabled": False},
                )
                checkpoint = TrainingCheckpoint(
                    config, "sft", [{"text": "hello"}], None, identity={"model": "test"},
                )
                data = checkpoint.identity["config"]["data"]
                if name is None:
                    self.assertNotIn("template_name", data)
                else:
                    self.assertEqual(data["template_name"], name)


if __name__ == "__main__":
    unittest.main()
