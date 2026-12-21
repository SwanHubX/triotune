"""Model-input materialization preserves SDK chunks and raw-token adapters."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from pytrio.types import EncodedTextChunk, ImageChunk, ModelInput

from triotune.dataset import ImageSupervisedExample, PreparedInput
from triotune.api.loss_api import LossSpec
from triotune.trainer.dpo.datum import build_dpo_datum
from triotune.trainer.opd.datum import build_opd_datum
from triotune.trainer.ppo.datum import build_datum as build_ppo_datum
from triotune.trainer.sft_trainer import SFTTrainer
from triotune.utils.datums import (
    causal_datum,
    completion_datum,
    materialize_datum,
    materialize_model_input,
)


class ModelInputMaterializationTests(unittest.TestCase):
    def test_raw_integer_sequences_use_sdk_conversion(self):
        for tokens in ([10, 11], (10, 11), range(10, 12), []):
            with self.subTest(tokens=tokens):
                model_input = materialize_model_input(tokens)
                self.assertIsInstance(model_input, ModelInput)
                self.assertEqual(model_input.to_ints(), list(tokens))

    def test_raw_sequence_factory_receives_original_input(self):
        tokens = range(10, 12)
        expected = object()
        factory = Mock(return_value=expected)
        with patch.object(ModelInput, "from_ints", side_effect=AssertionError):
            self.assertIs(
                materialize_model_input(tokens, model_input_factory=factory), expected
            )
        self.assertIs(factory.call_args.args[0], tokens)
        factory.assert_called_once()

    def test_sdk_and_prepared_inputs_keep_exact_chunks_without_conversion(self):
        for with_image in (False, True):
            chunks = [EncodedTextChunk(tokens=[10])]
            if with_image:
                chunks.append(ImageChunk(data=b"image", format="png", expected_tokens=3))
            chunks.append(EncodedTextChunk(tokens=[11]))
            model_input = ModelInput(chunks=chunks)
            prepared = PreparedInput(model_input)
            factory = Mock(side_effect=AssertionError("Must preserve SDK input"))
            for value in (model_input, prepared):
                with self.subTest(with_image=with_image, prepared=value is prepared):
                    with (
                        patch.object(ModelInput, "from_ints", side_effect=AssertionError),
                        patch.object(ModelInput, "to_ints", side_effect=AssertionError),
                    ):
                        self.assertIs(materialize_model_input(value), model_input)
                        datum = materialize_datum(
                            value,
                            {"target_tokens": [-100] * len(model_input)},
                            model_input_factory=factory,
                        )
                    self.assertIs(datum.model_input, model_input)
                    for actual, original in zip(datum.model_input.chunks, chunks):
                        self.assertIs(actual, original)
            factory.assert_not_called()


class CompletionDatumTests(unittest.TestCase):
    def setUp(self):
        self.image = ImageChunk(data=b"image", format="png", expected_tokens=3)

    def test_text_causal_and_completion_builders_keep_legacy_alignment(self):
        for prompt in ([10], [10, 11]):
            for completion in ([12], [12, 13]):
                with self.subTest(prompt=prompt, completion=completion):
                    targets = [-100] * (len(prompt) - 1) + completion
                    a = causal_datum(prompt + completion, targets)
                    b = completion_datum(prompt, completion)
                    self.assertEqual(a.model_dump(), b.model_dump())
                    self.assertEqual(b.model_input.to_ints(), (prompt + completion)[:-1])
                    self.assertEqual(b.loss_fn_inputs["target_tokens"].data, targets)

    def test_mixed_chunks_and_image_final_prompt_keep_first_text_target(self):
        for suffix in ([], [EncodedTextChunk(tokens=[11])]):
            sdk_input = ModelInput(chunks=[EncodedTextChunk(tokens=[10]), self.image, *suffix])
            for prompt in (sdk_input, PreparedInput(sdk_input)):
                for completion in ([12], [12, 13]):
                    with self.subTest(suffix=bool(suffix), completion=completion, source=type(prompt)):
                        factory = Mock(side_effect=AssertionError("Must preserve image chunks"))
                        with (
                            patch.object(ModelInput, "from_ints", side_effect=AssertionError),
                            patch.object(ModelInput, "to_ints", side_effect=AssertionError),
                        ):
                            datum = completion_datum(
                                prompt, completion, model_input_factory=factory
                            )
                            LossSpec("cross_entropy").validate_datum(datum)
                        self.assertIs(datum.model_input.chunks[1], self.image)
                        padding = len(sdk_input) - 1
                        self.assertEqual(datum.loss_fn_inputs["target_tokens"].data,
                                         [-100] * padding + completion)
                        self.assertEqual(len(datum.model_input), len(sdk_input) + len(completion) - 1)
                        factory.assert_not_called()

    def test_multiple_images_and_causal_builder_share_expanded_alignment(self):
        full = PreparedInput(ModelInput(chunks=[
            self.image, EncodedTextChunk(tokens=[10]), self.image,
            EncodedTextChunk(tokens=[12, 13]),
        ]))
        targets = [-100] * 6 + [12, 13]
        # SFT can supervise a text target between images as well as completion.
        sft_targets = targets.copy()
        sft_targets[2] = 10
        datum = causal_datum(full, sft_targets)
        self.assertEqual(len(datum.model_input), 8)
        self.assertEqual(datum.loss_fn_inputs["target_tokens"].data, sft_targets)
        prompt = full.prefix(7)
        self.assertEqual(
            completion_datum(prompt, [12, 13]).loss_fn_inputs["target_tokens"].data,
            targets,
        )
        with self.assertRaisesRegex(ValueError, "final text position"):
            causal_datum(prompt, [-100] * 6)

    def test_causal_datum_rejects_image_final_position_before_materialization(self):
        for positions in (1, 3):
            for empty_tail in (False, True):
                sdk_input = ModelInput(chunks=[
                    EncodedTextChunk(tokens=[10]),
                    ImageChunk(data=b"image", format="png", expected_tokens=positions),
                    *([EncodedTextChunk(tokens=[])] if empty_tail else []),
                ])
                for source in (sdk_input, PreparedInput(sdk_input)):
                    for targets in ([-100] * positions, [-100] * (positions - 1) + [11]):
                        with self.subTest(positions=positions, empty_tail=empty_tail, source=type(source), targets=targets):
                            factory = Mock(side_effect=AssertionError("Invalid input reached factory"))
                            with self.assertRaisesRegex(ValueError, "final text position"):
                                causal_datum(source, targets, datum_factory=factory)
                            factory.assert_not_called()
                            self.assertEqual(len(sdk_input), 1 + positions)
                            self.assertEqual(sdk_input.chunks[1].type, "image")

    def test_image_final_prompt_remains_valid_with_a_single_text_completion(self):
        for positions in (1, 3):
            sdk_input = ModelInput(chunks=[ImageChunk(
                data=b"image", format="png", expected_tokens=positions,
            ), EncodedTextChunk(tokens=[])])
            prepared = PreparedInput(sdk_input)
            for source in (sdk_input, prepared):
                with self.subTest(positions=positions, source=type(source)):
                    with (
                        patch.object(ModelInput, "from_ints", side_effect=AssertionError),
                        patch.object(ModelInput, "to_ints", side_effect=AssertionError),
                    ):
                        datum = completion_datum(source, [12])
                        full = prepared.append_text([12])
                        causal = causal_datum(full, [-100] * (positions - 1) + [12])
                    self.assertEqual(datum.model_dump(), causal.model_dump())
                    self.assertIs(datum.model_input.chunks[0], sdk_input.chunks[0])
                    self.assertEqual(datum.loss_fn_inputs["target_tokens"].data,
                                     [-100] * (positions - 1) + [12])

    def test_supervised_and_policy_fields_mask_condition_and_tool_targets(self):
        prompt = PreparedInput(ModelInput(chunks=[self.image]))
        mask = [True, False, True]
        supervised = completion_datum(
            prompt, [12, 13, 14], completion_mask=mask, weights=[1.0, 2.0, 3.0]
        )
        policy = completion_datum(
            prompt, [12, 13, 14], completion_mask=mask,
            logprobs=[-0.1, -0.2, -0.3], advantages=[1.0, 2.0, 3.0],
        )
        self.assertEqual(supervised.loss_fn_inputs["target_tokens"].data, [-100, -100, 12, -100, 14])
        self.assertEqual(supervised.loss_fn_inputs["weights"].data, [0.0, 0.0, 1.0, 0.0, 3.0])
        self.assertEqual(policy.loss_fn_inputs["advantages"].data, [0.0, 0.0, 1.0, 0.0, 3.0])
        for actual, expected in zip(
            policy.loss_fn_inputs["logprobs"].data, [0.0, 0.0, -0.1, 0.0, -0.3], strict=True
        ):
            self.assertAlmostEqual(actual, expected)
        LossSpec("ppo").validate_datum(policy)

    def test_all_masked_completion_has_no_effective_targets(self):
        datum = completion_datum(
            [10], [12, 13], completion_mask=[False, False],
            logprobs=[-0.1, -0.2], advantages=[1.0, 2.0],
        )
        self.assertEqual(datum.loss_fn_inputs["target_tokens"].data, [-100, -100])
        self.assertEqual(datum.loss_fn_inputs["logprobs"].data, [0.0, 0.0])
        self.assertEqual(datum.loss_fn_inputs["advantages"].data, [0.0, 0.0])

    def test_invalid_completion_contracts_fail_before_materialization(self):
        for extra in (
            {"completion_mask": [True]}, {"completion_mask": [1, 0]},
            {"weights": [1.0]}, {"weights": [-1.0, 1.0]},
            {"logprobs": [-0.1, -0.2]}, {"advantages": [1.0, 1.0]},
            {"logprobs": [-0.1], "advantages": [1.0, 1.0]},
            {"logprobs": [-0.1, -0.2], "advantages": [1.0]},
            {"weights": [1.0, 1.0], "logprobs": [-0.1, -0.2], "advantages": [1.0, 1.0]},
            {"completion_mask": [False, False], "weights": [float("nan"), 1.0]},
            {"completion_mask": [False, False], "logprobs": [None, -0.2], "advantages": [1.0, 1.0]},
        ):
            with self.subTest(extra=extra):
                factory = Mock(side_effect=AssertionError("Invalid input reached factory"))
                with self.assertRaises((ValueError, TypeError)):
                    completion_datum([10], [12, 13], datum_factory=factory, **extra)
                factory.assert_not_called()
        for prompt, completion in (([], [12]), ([10], []), ([True], [12]), ([10], [-1])):
            with self.subTest(prompt=prompt, completion=completion):
                with self.assertRaises((ValueError, TypeError)):
                    completion_datum(prompt, completion)
        with self.assertRaises(ValueError):
            completion_datum(PreparedInput(ModelInput(chunks=[])), [12])
        for inputs, targets in (([], []), ([10], []), ([10, 11], [11, 12])):
            with self.assertRaises(ValueError):
                causal_datum(inputs, targets)

    def test_raw_completion_keeps_factory_adapters(self):
        model_factory = Mock(return_value="model input")
        datum_factory = Mock(return_value="datum")
        result = completion_datum(
            [10, 11], [12], model_input_factory=model_factory, datum_factory=datum_factory,
        )
        self.assertEqual(result, "datum")
        model_factory.assert_called_once_with([10, 11])
        datum_factory.assert_called_once_with(
            model_input="model input", loss_fn_inputs={"target_tokens": [-100, 12]},
        )

    def test_dpo_opd_and_ppo_builders_share_mixed_prompt_alignment(self):
        prompt = PreparedInput(ModelInput(chunks=[self.image]))
        dpo = build_dpo_datum(prompt, [12, 13])
        opd = build_opd_datum(prompt, [12, 13], [-0.1, -0.2], [1.0, 2.0])
        ppo = build_ppo_datum(SimpleNamespace(
            prompt_tokens=prompt, completion_tokens=[12, 13], loss_mask=[True, True],
        ), advantages=[1.0, 2.0], old_logprobs=[-0.1, -0.2])
        for datum in (dpo, opd, ppo):
            self.assertIs(datum.model_input.chunks[0], self.image)
            self.assertEqual(datum.loss_fn_inputs["target_tokens"].data, [-100, -100, 12, 13])
        self.assertEqual(opd.model_dump(), ppo.model_dump())

    def test_sft_trainer_keeps_image_chunks_and_prepared_supervision(self):
        full = PreparedInput(ModelInput(chunks=[
            EncodedTextChunk(tokens=[10]), self.image, EncodedTextChunk(tokens=[12, 13]),
        ]))
        example = ImageSupervisedExample(full, [-100] * 4 + [12, 13])
        trainer = SFTTrainer.__new__(SFTTrainer)
        with (
            patch.object(trainer, "_prepare_example", return_value=example),
            patch.object(ModelInput, "to_ints", side_effect=AssertionError),
            patch.object(ModelInput, "from_ints", side_effect=AssertionError),
        ):
            examples, datums = trainer._prepare_datums([{}])
        self.assertIs(examples[0], example)
        self.assertIs(datums[0].model_input.chunks[1], self.image)
        self.assertEqual(datums[0].loss_fn_inputs["target_tokens"].data,
                         [-100, -100, -100, 12, 13])


if __name__ == "__main__":
    unittest.main()
