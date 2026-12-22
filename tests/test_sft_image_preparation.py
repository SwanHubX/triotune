"""SFT trainer preparation with local images and native processor contracts."""

import unittest
from unittest.mock import patch

from pytrio.types import ModelInput

from test_multimodal_prepare import ContractProcessor, ContractTokenizer, Image, png
from test_sft_trainer import _Client
from triotune.api.loss_api import LossSpec
from triotune.dataset import ImageSupervisedExample
from triotune.trainer import SFTConfig, SFTTrainer


@unittest.skipIf(Image is None, "Install triotune[vision].")
class SFTImagePreparationTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = ContractTokenizer()
        self.client = _Client()
        self.client.get_tokenizer = lambda: self.tokenizer
        service = patch("triotune.trainer.sft_trainer.trio.ServiceClient")
        self.service = service.start()
        self.addCleanup(service.stop)
        self.service.return_value.create_lora_training_client.return_value = self.client
        self.image = png("red")
        self.prompt = [{"role": "user", "content": [
            {"type": "image", "image": self.image},
            {"type": "text", "text": "Q"},
        ]}]
        self.completion = [{"role": "assistant", "content": "A"}]

    def trainer(self, *, image_lengths=(3,), media_enabled=True, **kwargs):
        return SFTTrainer(
            "test-model",
            args=SFTConfig(
                data={"media": {"enabled": media_enabled}},
                output={"enabled": False}, **kwargs,
            ),
            processor=ContractProcessor(self.tokenizer, image_lengths),
        )

    def assert_alignment(self, example, datum, images):
        self.assertIsInstance(example, ImageSupervisedExample)
        original = [c for c in example.input.model_input.chunks if c.type == "image"]
        actual = [c for c in datum.model_input.chunks if c.type == "image"]
        self.assertEqual([c.data for c in actual], images)
        for before, after in zip(original, actual, strict=True):
            self.assertIs(before, after)
        targets = datum.loss_fn_inputs["target_tokens"].data
        self.assertEqual(targets, example.labels[1:])
        self.assertEqual(len(datum.model_input), len(targets))
        self.assertEqual(len(datum.model_input), len(example.input) - 1)
        self.assertEqual(targets[-1], self.tokenizer.eos_token_id)
        for start, end in example.input.image_spans:
            self.assertEqual(example.labels[start:end], [-100] * (end - start))
            self.assertTrue(all(t == -100 for t in targets[max(0, start - 1):end - 1]))
        first = next(i for i, label in enumerate(example.labels[1:], 1) if label != -100)
        self.assertEqual(targets[first - 1], example.labels[first])
        LossSpec("cross_entropy").validate_datum(datum)

    def test_prompt_completion_preserves_images_and_completion_policy(self):
        row = {"prompt": self.prompt, "completion": self.completion}
        for policy in (None, True, False):
            with self.subTest(completion_only_loss=policy):
                trainer = self.trainer(completion_only_loss=policy)
                # Flattening mixed input loses its image and must fail.
                with (
                    patch.object(ModelInput, "to_ints", side_effect=AssertionError),
                    patch.object(ModelInput, "from_ints", side_effect=AssertionError),
                ):
                    examples, datums = trainer._prepare_datums([row])
                example, datum = examples[0], datums[0]
                self.assert_alignment(example, datum, [self.image])
                active = [t for t in datum.loss_fn_inputs["target_tokens"].data if t != -100]
                answer = self.tokenizer.encode("A") + [self.tokenizer.eos_token_id]
                if policy is False:
                    self.assertGreater(len(active), len(answer))
                    self.assertEqual(active[-len(answer):], answer)
                else:
                    self.assertEqual(active, answer)

    def test_automatic_images_match_explicit_enablement(self):
        row = {"prompt": self.prompt, "completion": self.completion}
        expected, _ = self.trainer()._prepare_datums([row])
        trainer = SFTTrainer(
            "test-model", args=SFTConfig(output={"enabled": False}),
            processor=ContractProcessor(self.tokenizer, (3,)),
        )
        examples, datums = trainer._prepare_datums([row])
        self.assert_alignment(examples[0], datums[0], [self.image])
        self.assertEqual(examples[0].labels, expected[0].labels)
        self.assertIsNone(trainer.args.data.media.enabled)

    def test_automatic_text_does_not_probe_image_support_or_processor(self):
        trainer = self.trainer(media_enabled=None)
        with patch("triotune.trainer.sft_trainer.validate_operation_sync") as capability, \
             patch("triotune.dataset.vision.MediaContext.get_processor") as processor:
            trainer._prepare_datums([{"text": "QA"}])
        capability.assert_not_called()
        processor.assert_not_called()

    def test_automatic_images_reject_unsupported_service_before_decoding(self):
        trainer = self.trainer(media_enabled=None)
        with patch("triotune.trainer.sft_trainer.validate_image_operation",
                   side_effect=ValueError("image_training=unsupported")), \
             patch("triotune.dataset.vision.resolve_image") as resolve:
            with self.assertRaisesRegex(ValueError, "image_training=unsupported"):
                trainer._prepare_datums([{"messages": self.prompt + self.completion}])
        resolve.assert_not_called()

    def test_messages_preserve_full_sequence_or_assistant_only_policy(self):
        row = {"messages": self.prompt + self.completion}
        for assistant_only in (False, True):
            with self.subTest(assistant_only_loss=assistant_only):
                examples, datums = self.trainer(
                    assistant_only_loss=assistant_only,
                )._prepare_datums([row])
                example, datum = examples[0], datums[0]
                self.assert_alignment(example, datum, [self.image])
                if assistant_only:
                    self.assertEqual(
                        [t for t in example.target_tokens if t != -100],
                        self.tokenizer.encode("A") + [self.tokenizer.eos_token_id],
                    )
                else:
                    self.assertEqual(example.labels, example.input.labels())

    def test_multiturn_assistant_supervision_and_intersected_pair_mask(self):
        second_image = png("blue")
        second_turn = [{"role": "user", "content": [
            {"type": "image", "image": second_image},
            {"type": "text", "text": "Q2"},
        ]}, {"role": "assistant", "content": "B"}]
        history = self.prompt + self.completion
        rows = [
            {"messages": history + second_turn},
            {"prompt": history + second_turn[:1], "completion": second_turn[1:]},
        ]
        for index, row in enumerate(rows):
            with self.subTest(paired=bool(index)):
                trainer = self.trainer(image_lengths=(2, 4), assistant_only_loss=True)
                examples, datums = trainer._prepare_datums([row])
                self.assert_alignment(examples[0], datums[0], [self.image, second_image])
                expected = [] if index else self.tokenizer.encode("A") + [self.tokenizer.eos_token_id]
                expected += self.tokenizer.encode("B") + [self.tokenizer.eos_token_id]
                self.assertEqual([t for t in examples[0].target_tokens if t != -100], expected)

    def test_invalid_image_supervision_fails_before_remote_submission(self):
        row = {"messages": self.prompt + self.completion}
        cases = [
            (self.trainer(media_enabled=False), row, "media.enabled"),
            (self.trainer(completion_only_loss=True), row, "requires prompt/completion"),
            (self.trainer(assistant_only_loss=True), {"messages": self.prompt}, "assistant mask"),
            (self.trainer(max_length=2), row, "exceeds max_length"),
        ]
        for trainer, invalid_row, error in cases:
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                trainer._prepare_datums([invalid_row])
        self.assertEqual(self.client.events, [])
        self.assertEqual(self.client.optim_calls, 0)

    def test_single_visual_position_and_exact_length_keep_first_answer_and_eos(self):
        row = {"prompt": self.prompt, "completion": self.completion}
        initial = self.trainer(image_lengths=(1,))._prepare_example(row)
        trainer = self.trainer(image_lengths=(1,), max_length=len(initial.input))
        examples, datums = trainer._prepare_datums([row])
        self.assert_alignment(examples[0], datums[0], [self.image])
        self.assertEqual(
            [t for t in examples[0].target_tokens if t != -100],
            self.tokenizer.encode("A") + [self.tokenizer.eos_token_id],
        )
        with self.assertRaisesRegex(ValueError, "exceeds max_length"):
            self.trainer(image_lengths=(1,), max_length=len(initial.input) - 1)._prepare_datums([row])

    def test_mixed_image_and_text_batch_preserves_each_input_kind(self):
        image_row = {"prompt": self.prompt, "completion": self.completion}
        text_row = {"text": "plain text"}
        trainer = self.trainer(image_lengths=(2,), completion_only_loss=False)
        examples, datums = trainer._prepare_datums([image_row, text_row])

        self.assertEqual(len(examples), 2)
        self.assertTrue(datums[0].model_input.has_images)
        self.assertFalse(datums[1].model_input.has_images)
        image_chunks = [chunk for chunk in datums[0].model_input.chunks if chunk.type == "image"]
        self.assertEqual(len(image_chunks), 1)
        self.assertEqual(image_chunks[0].data, self.image)
        self.assertEqual(
            [token for token in datums[1].loss_fn_inputs["target_tokens"].data if token != -100],
            [token for token in examples[1].target_tokens if token != -100],
        )


if __name__ == "__main__":
    unittest.main()
