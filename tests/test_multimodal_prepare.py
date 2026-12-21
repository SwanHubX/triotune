"""Mock-contract tests for shared image preparation and causal supervision."""

import io
import unittest

try:
    from PIL import Image
except ImportError:
    Image = None

from triotune.api import MediaConfig
from triotune.dataset import MediaContext, prepare_sft


def png(color):
    with Image.new("RGB", (24, 24), color) as image, io.BytesIO() as buffer:
        image.save(buffer, format="PNG")
        return buffer.getvalue()


class ContractTokenizer:
    image_token = "<image>"
    eos_token_id = 2
    unk_token_id = 0

    def encode(self, text, **kwargs):
        return [999] if text == self.image_token else [ord(char) + 1000 for char in text]

    def apply_chat_template(
        self, messages, *, tokenize=True, return_dict=False,
        return_assistant_tokens_mask=False, add_generation_prompt=False, **kwargs,
    ):
        tokens, mask = [], []

        def append(piece, assistant=False):
            tokens.extend(piece)
            mask.extend([int(assistant)] * len(piece))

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
                        append([999])
            if assistant:
                append([self.eos_token_id], True)
        if add_generation_prompt:
            append(self.encode("assistant:"))
        if return_dict or return_assistant_tokens_mask:
            output = {"input_ids": tokens}
            if return_assistant_tokens_mask:
                output["assistant_masks"] = mask
            return output
        return tokens


class ContractProcessor:
    image_token = "<image>"
    chat_template = None

    def __init__(self, tokenizer, image_lengths):
        self.tokenizer = tokenizer
        self.image_lengths = list(image_lengths)

    def _get_num_multimodal_tokens(self, *, image_sizes):
        if len(image_sizes) != len(self.image_lengths):
            raise ValueError("image count mismatch")
        return {"num_image_tokens": self.image_lengths}

    def apply_chat_template(self, messages, *, tokenize, return_dict,
                            add_generation_prompt=False, **kwargs):
        base = self.tokenizer.apply_chat_template(
            messages, tokenize=True, return_dict=True,
            return_assistant_tokens_mask=True,
            add_generation_prompt=add_generation_prompt,
        )
        token_iter, mask_iter = iter(self.image_lengths), iter(base["assistant_masks"])
        token_ids, masks = [], []
        for token in base["input_ids"]:
            bit = next(mask_iter)
            if token == 999:
                count = next(token_iter)
                token_ids.extend([999] * count)
                masks.extend([0] * count)
            else:
                token_ids.append(token)
                masks.append(bit)
        return {"input_ids": token_ids, "assistant_masks": masks}


@unittest.skipIf(Image is None, "Install triotune[vision].")
class MultimodalPrepareTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = ContractTokenizer()

    def prepare(self, messages, image_lengths):
        processor = ContractProcessor(self.tokenizer, image_lengths)
        media = MediaContext(MediaConfig(enabled=True), processor=processor)
        return prepare_sft(
            {"messages": messages}, self.tokenizer, media=media,
            assistant_only_loss=True,
        )

    def test_image_bytes_order_visual_lengths_targets_and_eos(self):
        first, second = png("red"), png("blue")
        result = self.prepare([
            {"role": "user", "content": [
                {"type": "image", "image": first},
                {"type": "text", "text": " compare "},
                {"type": "image", "image": second},
            ]},
            {"role": "assistant", "content": "A"},
        ], [2, 4])

        image_chunks = [chunk for chunk in result.input.model_input.chunks if chunk.type == "image"]
        self.assertEqual([chunk.data for chunk in image_chunks], [first, second])
        self.assertEqual([chunk.expected_tokens for chunk in image_chunks], [2, 4])
        self.assertEqual([end - start for start, end in result.input.image_spans], [2, 4])
        for start, end in result.input.image_spans:
            self.assertEqual(result.labels[start:end], [-100] * (end - start))

        answer = self.tokenizer.encode("A") + [self.tokenizer.eos_token_id]
        answer_start = next(index for index, label in enumerate(result.labels) if label != -100)
        self.assertEqual(result.labels[answer_start:], answer)
        self.assertEqual(result.target_tokens, result.labels[1:])
        self.assertEqual(len(result.target_tokens), len(result.model_input))
        self.assertEqual(result.target_tokens[answer_start - 1], answer[0])
        self.assertEqual(result.target_tokens[-1], self.tokenizer.eos_token_id)

    def test_multiturn_assistant_mask_and_plain_text_contract(self):
        first, second = png("green"), png("yellow")
        result = self.prepare([
            {"role": "user", "content": [{"type": "image", "image": first}]},
            {"role": "assistant", "content": "first"},
            {"role": "user", "content": [{"type": "image", "image": second}]},
            {"role": "assistant", "content": "final"},
        ], [3, 5])
        supervised = [label for label in result.labels if label != -100]
        expected = (
            self.tokenizer.encode("first") + [self.tokenizer.eos_token_id]
            + self.tokenizer.encode("final") + [self.tokenizer.eos_token_id]
        )
        self.assertEqual(supervised, expected)
        for start, end in result.input.image_spans:
            self.assertFalse(any(result.loss_mask[start:end]))

        text = prepare_sft({"text": "plain"}, self.tokenizer)
        plain_ids = self.tokenizer.encode("plain") + [self.tokenizer.eos_token_id]
        self.assertEqual(text.input_ids, plain_ids)
        self.assertEqual(text.labels, plain_ids)
        self.assertEqual(text.model_input, plain_ids[:-1])
        self.assertEqual(text.target_tokens, plain_ids[1:])


if __name__ == "__main__":
    unittest.main()
