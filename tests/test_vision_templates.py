"""Integration tests for a real Transformers processor class, without weights."""

import io
import unittest

try:
    from PIL import Image
except ImportError:
    Image = None

from triotune.dataset import prepare_sft


def png():
    with Image.new("RGB", (56, 56), "red") as image, io.BytesIO() as buffer:
        image.save(buffer, format="PNG")
        return buffer.getvalue()


@unittest.skipIf(Image is None, "Install triotune[vision].")
class HuggingFaceVisionProcessorTests(unittest.TestCase):
    """Exercise Qwen2VLProcessor itself with a local synthetic tokenizer/vocab.

    This verifies the Transformers processor API without downloading a model
    checkpoint. Mock adapter tests live in test_multimodal_prepare.py.
    """

    def test_real_processor_expands_images_and_returns_assistant_supervision(self):
        try:
            from transformers import (
                PreTrainedTokenizerFast, Qwen2VLImageProcessor, Qwen2VLProcessor,
            )
            from tokenizers import Tokenizer
            from tokenizers.models import WordLevel
            from tokenizers.pre_tokenizers import Whitespace
        except ImportError:
            self.skipTest("Install triotune[vision] for the real processor integration test.")

        vocabulary = {
            "[UNK]": 0, "<image>": 1, "<u>": 2, "<a>": 3,
            "<e>": 4, "Q": 5, "A": 6, "<video>": 7,
        }
        backend = Tokenizer(WordLevel(vocabulary, unk_token="[UNK]"))
        backend.pre_tokenizer = Whitespace()
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend, unk_token="[UNK]",
            additional_special_tokens=["<image>", "<u>", "<a>", "<e>", "<video>"],
        )
        tokenizer.image_token = "<image>"
        tokenizer.video_token = "<video>"
        chat_template = (
            "{% for m in messages %}{{ '<a>' if m.role == 'assistant' else '<u>' }}"
            "{% if m.role == 'assistant' %}{% generation %}{{ m.content }}<e>{% endgeneration %}"
            "{% else %}{% for b in m.content %}{% if b.type == 'image' %}<image>"
            "{% else %}{{ b.text }}{% endif %}{% endfor %}<e>{% endif %}{% endfor %}"
            "{% if add_generation_prompt %}<a>{% endif %}"
        )
        processor_options = {}
        try:
            from transformers import Qwen2VLVideoProcessor
        except ImportError:
            pass
        else:
            processor_options["video_processor"] = Qwen2VLVideoProcessor()
        processor = Qwen2VLProcessor(
            tokenizer=tokenizer,
            image_processor=Qwen2VLImageProcessor(min_pixels=3136, max_pixels=3136),
            chat_template=chat_template,
            image_token="<image>",
            **processor_options,
        )
        dialogue = [
            {"role": "user", "content": [
                {"type": "image", "image": png()},
                {"type": "text", "text": "Q"},
            ]},
            {"role": "assistant", "content": "A"},
        ]

        result = prepare_sft(
            {"messages": dialogue}, tokenizer,
            media={"enabled": True}, processor=processor,
            assistant_only_loss=True,
        )

        self.assertEqual(result.input.image_spans, ((1, 5),))
        self.assertEqual([label for label in result.labels if label != -100], [6, 4])
        image = next(chunk for chunk in result.input.model_input.chunks if chunk.type == "image")
        self.assertEqual(image.data, png())
        self.assertEqual(image.expected_tokens, 4)


if __name__ == "__main__":
    unittest.main()
