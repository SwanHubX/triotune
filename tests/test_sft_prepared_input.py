"""Explicit full-input SFT contracts and mixed-batch train/eval behavior."""

import unittest
from unittest.mock import patch

from pytrio.types import EncodedTextChunk, ImageChunk, ModelInput

from test_multimodal_prepare import ContractProcessor, ContractTokenizer, Image, png
from test_sft_trainer import _Client
from triotune.dataset import PreparedInput, prepare_sft
from triotune.trainer import SFTConfig, SFTTrainer
from triotune.utils.datums import causal_datum


class PreparedSFTInputTests(unittest.TestCase):
    def setUp(self):
        # These tests exercise the SDK contract, not image decoding.
        self.image = ImageChunk(data=b"image", format="png", expected_tokens=3)
        self.full = PreparedInput(ModelInput(chunks=[
            EncodedTextChunk(tokens=[10]), self.image,
            EncodedTextChunk(tokens=[11, 12, 2]),
        ]))
        self.labels = [-100] * 4 + [11, 12, 2]
        self.tokenizer = ContractTokenizer()

    def prepare(self, row, **kwargs):
        return prepare_sft(row, self.tokenizer, media={"enabled": True}, **kwargs)

    def test_full_labels_and_shifted_targets_produce_identical_datums(self):
        for source in (self.full, self.full.model_input):
            for field, values in (("labels", self.labels), ("target_tokens", self.labels[1:])):
                with (
                    self.subTest(source=type(source), field=field),
                    patch.object(ModelInput, "to_ints", side_effect=AssertionError),
                    patch.object(ModelInput, "from_ints", side_effect=AssertionError),
                ):
                    example = self.prepare({"model_input": source, field: values})
                    datum = causal_datum(example.input, example.target_tokens)
                self.assertIs(example.input.model_input, self.full.model_input)
                self.assertIs(datum.model_input.chunks[1], self.image)
                self.assertEqual(example.labels[1:], self.labels[1:])
                self.assertEqual(datum.loss_fn_inputs["target_tokens"].data, self.labels[1:])
                self.assertEqual(datum.model_input.chunks[-1].tokens, [11, 12])
                self.assertEqual(len(datum.model_input), len(self.full) - 1)
        self.assertEqual(self.labels, [-100] * 4 + [11, 12, 2])

    def test_text_model_input_and_legacy_ids_keep_eos_and_truncation_rules(self):
        tokens, labels = [10, 11, 12], [-100, 11, 12]
        for source in (PreparedInput.from_tokens(tokens), ModelInput.from_ints(tokens)):
            for field, values in (("labels", labels), ("target_tokens", labels[1:])):
                example = self.prepare({"model_input": source, field: values}, max_length=2)
                self.assertEqual(example.input_ids, [10, 11])
                self.assertEqual(example.target_tokens, [11])
        legacy = prepare_sft({"input_ids": tokens, "labels": labels}, self.tokenizer)
        explicit = self.prepare({"model_input": PreparedInput.from_tokens(tokens), "labels": labels})
        self.assertEqual(legacy, explicit)
        self.assertEqual(explicit.input_ids, tokens)  # No automatic EOS.

    def test_rejects_ambiguous_fields_and_untyped_payloads(self):
        valid = {"model_input": self.full, "labels": self.labels}
        for field in ("input_ids", "messages", "prompt", "completion", "loss_mask"):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "cannot be combined"):
                self.prepare({**valid, field: []})
        for row in (
            {"model_input": self.full},
            {**valid, "target_tokens": self.labels[1:]},
        ):
            with self.assertRaisesRegex(ValueError, "exactly one"):
                self.prepare(row)
        for source in ([], self.full.model_input.model_dump(), None):
            with self.subTest(source=type(source)), self.assertRaisesRegex(TypeError, "PreparedInput or SDK ModelInput"):
                self.prepare({**valid, "model_input": source})

    def test_rejects_wrong_lengths_shift_and_image_supervision(self):
        for field, values in (
            ("labels", self.labels[1:]),
            ("target_tokens", self.labels),
            ("labels", [-100] * 3 + [11, 12, 2, -100]),
            ("labels", [-100, 9, -100, -100, 11, 12, 2]),
            ("target_tokens", [-100] * 3 + [12, 11, 2]),
        ):
            with self.subTest(field=field, values=values), self.assertRaises(ValueError):
                self.prepare({"model_input": self.full, field: values})
        with self.assertRaisesRegex(ValueError, "no next-token labels"):
            self.prepare({"model_input": self.full, "labels": [-100] * len(self.full)})

    def test_limits_media_and_raw_assistant_policy_are_enforced(self):
        row = {"model_input": self.full, "labels": self.labels}
        self.assertEqual(len(self.prepare(row, max_length=len(self.full)).input), len(self.full))
        with self.assertRaisesRegex(ValueError, "exceeds max_length"):
            self.prepare(row, max_length=len(self.full) - 1)
        with self.assertRaisesRegex(ValueError, "media.enabled"):
            prepare_sft(row, self.tokenizer, media={"enabled": False})
        automatic = prepare_sft(row, self.tokenizer)
        self.assertEqual(automatic.labels, self.labels)
        self.assertIs(automatic.input.model_input, self.full.model_input)
        with self.assertRaisesRegex(ValueError, "raw conversational"):
            self.prepare(row, assistant_only_loss=True)
        example = self.prepare(row, completion_only_loss=True)
        self.assertEqual(example.labels, self.labels)

    def test_image_final_condition_predicts_single_answer_without_extra_shift(self):
        for count in (1, 3):
            full = PreparedInput(ModelInput(chunks=[
                ImageChunk(data=b"image", format="png", expected_tokens=count),
                EncodedTextChunk(tokens=[12]),
            ]))
            targets = [-100] * (count - 1) + [12]
            with self.subTest(count=count):
                example = self.prepare({"model_input": full, "target_tokens": targets})
                datum = causal_datum(example.input, example.target_tokens)
                self.assertEqual(datum.loss_fn_inputs["target_tokens"].data, targets)
                self.assertEqual(len(datum.model_input), count)
                self.assertTrue(all(c.type == "image" for c in datum.model_input.chunks))

    def test_already_shortened_input_cannot_be_shifted_again(self):
        example = self.prepare({"model_input": self.full, "labels": self.labels})
        with self.assertRaisesRegex(ValueError, "target_tokens must contain"):
            self.prepare({"model_input": example.model_input,
                          "target_tokens": example.target_tokens})

    def test_rejects_too_short_input_and_final_image_even_one_position(self):
        for tokens in ([], [10]):
            with self.subTest(tokens=tokens), self.assertRaisesRegex(ValueError, "at least two"):
                self.prepare({"model_input": PreparedInput.from_tokens(tokens), "labels": tokens})
        for count in (1, 3):
            full = ModelInput(chunks=[
                EncodedTextChunk(tokens=[10, 11]),
                ImageChunk(data=b"image", format="png", expected_tokens=count),
            ])
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, "end with a text"):
                self.prepare({"model_input": full, "labels": [-100, 11] + [-100] * count})


@unittest.skipIf(Image is None, "Install triotune[vision].")
class MixedSFTBatchTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tokenizer = ContractTokenizer()
        self.processor = ContractProcessor(self.tokenizer, (3,))
        self.client = _Client()
        self.client.get_tokenizer = lambda: self.tokenizer
        service = patch("triotune.trainer.sft_trainer.trio.ServiceClient")
        self.service = service.start()
        self.addCleanup(service.stop)
        self.service.return_value.create_lora_training_client.return_value = self.client
        self.image = png("green")
        raw = {"prompt": [{"role": "user", "content": [
            {"type": "image", "image": self.image}, {"type": "text", "text": "Q"},
        ]}], "completion": [{"role": "assistant", "content": "A"}]}
        prepared = prepare_sft(
            raw, self.tokenizer, media={"enabled": True}, processor=self.processor,
        )
        self.rows = [
            {"text": "ab"}, raw,
            {"model_input": prepared.input, "labels": prepared.labels},
            {"model_input": prepared.input.model_input, "target_tokens": prepared.target_tokens},
            {"input_ids": [10, 11, 12], "labels": [-100, 11, 12]},
        ]

    def trainer(self, **kwargs):
        kwargs.setdefault("batch_size", 6)
        return SFTTrainer(
            "test-model",
            args=SFTConfig(data={"media": {"enabled": True}}, output={"enabled": False}, **kwargs),
            train_dataset=self.rows, processor=self.processor,
        )

    async def test_train_and_eval_share_identical_mixed_datums_and_eval_only_forwards(self):
        trainer = self.trainer()
        try:
            await trainer.step(self.rows)
            training = self.client.datums
            step, optim_calls = trainer.state.global_step, self.client.optim_calls
            with patch.object(self.client, "forward", wraps=self.client.forward) as forward:
                metrics = await trainer.evaluate(self.rows)
            evaluation = forward.call_args.args[0]
            self.assertEqual([d.model_dump() for d in training], [d.model_dump() for d in evaluation])
            self.assertEqual(self.client.events, ["forward", "optim", "evaluate"])
            self.assertEqual(trainer.state.global_step, step)
            self.assertEqual(self.client.optim_calls, optim_calls)
            self.assertEqual(metrics["eval/examples"], 5)
            self.assertEqual(metrics["eval/tokens"], 10)
            self.assertEqual([d.model_input.has_images for d in training], [False, True, True, True, False])
            for datum in training[1:4]:
                self.assertEqual(next(c.data for c in datum.model_input.chunks if c.type == "image"), self.image)
                self.assertEqual([t for t in datum.loss_fn_inputs["target_tokens"].data if t != -100],
                                 self.tokenizer.encode("A") + [self.tokenizer.eos_token_id])
        finally:
            await trainer.close()

    async def test_mixed_training_preserves_forward_optim_save_order(self):
        trainer = self.trainer(batch_size=5, max_steps=1, save_every=1)
        try:
            await trainer.train()
            self.assertEqual(self.client.events, ["forward", "optim", "sft-trainer-step-00000001"])
            self.assertEqual(trainer.state.global_step, 1)
            self.assertEqual(len(self.client.datums), 5)
        finally:
            await trainer.close()

    async def test_invalid_prepared_row_prevents_whole_mixed_batch_submission(self):
        trainer = self.trainer()
        invalid = [*self.rows, {"model_input": PreparedInput.from_tokens([10, 11]), "labels": [11]}]
        try:
            with self.assertRaisesRegex(ValueError, "Dataset row 5"):
                await trainer.step(invalid)
            with self.assertRaisesRegex(ValueError, "Dataset row 5"):
                await trainer.evaluate(invalid)
            self.assertEqual(self.client.events, [])
            self.assertEqual(trainer.state.global_step, 0)
        finally:
            await trainer.close()


if __name__ == "__main__":
    unittest.main()
