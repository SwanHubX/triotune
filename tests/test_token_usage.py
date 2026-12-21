import unittest
from types import SimpleNamespace
from unittest.mock import patch

from pytrio.types import EncodedTextChunk, ImageChunk, ModelInput, SampleResponse, SampleSequence

from triotune.dataset import ImagePreferenceExample, PreparedInput
from triotune.utils.datums import completion_datum

from triotune.utils.token_usage import (
    SampleTokens,
    compute_sample_tokens,
    compute_train_tokens,
    compute_target_tokens,
)


class TokenUsageTests(unittest.TestCase):
    def image_prompt(self):
        return PreparedInput(ModelInput(chunks=[
            EncodedTextChunk(tokens=[10]),
            ImageChunk(data=b"image", format="png", expected_tokens=3),
        ]))

    def test_visual_compute_and_effective_text_targets_are_separate(self):
        prompt = self.image_prompt()
        supervised = completion_datum(prompt, [11, 12], weights=[1.0, 0.0])
        policy = completion_datum(
            prompt, [11, 12], completion_mask=[False, True],
            logprobs=[-0.5, -0.5], advantages=[2.0, 0.0],
        )
        with patch.object(ModelInput, "to_ints", side_effect=AssertionError):
            self.assertEqual(compute_train_tokens([supervised, policy]), 10)
            self.assertEqual(compute_target_tokens([supervised, policy]), 2)
            # Zero advantage is still a valid text action; it is not a mask.
            self.assertEqual(compute_target_tokens([policy]), 1)
            self.assertEqual(compute_train_tokens([
                SimpleNamespace(model_input=prompt), SimpleNamespace(model_input=prompt.model_input)
            ]), 8)

    def test_sampling_fallback_counts_visual_input_and_only_generated_text(self):
        prompt = self.image_prompt()
        response = SimpleNamespace(sequences=[
            SimpleNamespace(tokens=[11, 12]), SimpleNamespace(tokens=[13]),
        ])
        self.assertEqual(compute_sample_tokens(response, prompt=prompt), SampleTokens(4, 3))
        self.assertEqual(compute_sample_tokens(response, prompt=prompt.model_input), SampleTokens(4, 3))
        response.input_tokens = 8
        response.output_tokens = 3
        self.assertEqual(compute_sample_tokens(response, prompt=prompt), SampleTokens(8, 3))
        with self.assertRaisesRegex(TypeError, "either prompt or prompt_tokens"):
            compute_sample_tokens(response, prompt=prompt, prompt_tokens=4)

    def test_preference_counts_exclude_images_and_condition_positions(self):
        pair = ImagePreferenceExample(self.image_prompt(), [11, 12], [13])
        datums = [completion_datum(pair.prompt, tokens) for tokens in (pair.chosen, pair.rejected)]
        self.assertEqual(compute_train_tokens(datums), 9)
        self.assertEqual(compute_target_tokens(datums), 3)
        self.assertEqual(sum(pair.chosen_loss_mask), 2)
        self.assertEqual(sum(pair.rejected_loss_mask), 1)

    def test_no_active_text_targets_and_invalid_alignment(self):
        datum = completion_datum(self.image_prompt(), [11], completion_mask=[False])
        self.assertEqual(compute_train_tokens([datum]), 4)
        self.assertEqual(compute_target_tokens([datum]), 0)
        self.assertEqual(compute_target_tokens([]), 0)
        for fields in (
            {"target_tokens": [-100]},
            {"target_tokens": [-100, -100, -100, 11], "weights": [1.0]},
            {"target_tokens": [11, -100, -100, 11]},
        ):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                compute_target_tokens([SimpleNamespace(model_input=datum.model_input, loss_fn_inputs=fields)])

    def test_compute_train_tokens_counts_model_inputs(self) -> None:
        datums = [
            SimpleNamespace(model_input=SimpleNamespace(length=3)),
            SimpleNamespace(model_input=SimpleNamespace(length=5)),
        ]

        self.assertEqual(compute_train_tokens(datums), 8)

    def test_compute_train_tokens_handles_empty_and_rejects_invalid_lengths(self) -> None:
        self.assertEqual(compute_train_tokens([]), 0)
        with self.assertRaisesRegex(ValueError, "nonnegative integer"):
            compute_train_tokens(
                [SimpleNamespace(model_input=SimpleNamespace(length=-1))]
            )

    def test_compute_sample_tokens_prefers_sdk_usage(self) -> None:
        response = SimpleNamespace(
            input_tokens=7,
            output_tokens=9,
            sequences=[SimpleNamespace(tokens=[1])],
        )

        self.assertEqual(
            compute_sample_tokens(response, prompt_tokens=3),
            SampleTokens(input_tokens=7, output_tokens=9),
        )

    def test_compute_sample_tokens_supports_compatible_response(self) -> None:
        response = {
            "sequences": [
                {"tokens": [1, 2]},
                {"completion_tokens": [3, 4, 5]},
            ]
        }

        self.assertEqual(
            compute_sample_tokens(response, prompt_tokens=4),
            SampleTokens(input_tokens=4, output_tokens=5),
        )

    def test_compute_sample_tokens_requires_input_fallback(self) -> None:
        response = SimpleNamespace(sequences=[])

        with self.assertRaisesRegex(ValueError, "prompt_tokens is required"):
            compute_sample_tokens(response)

    def test_compute_sample_tokens_accepts_empty_generation(self) -> None:
        response = SimpleNamespace(input_tokens=3, output_tokens=0, sequences=[])

        self.assertEqual(
            compute_sample_tokens(response),
            SampleTokens(input_tokens=3, output_tokens=0),
        )

    def test_sdk_default_zero_output_usage_falls_back_to_generated_text(self):
        response = SampleResponse(sequences=[
            SampleSequence(tokens=[11, 12], logprobs=[-0.5, -0.5], stop_reason="stop"),
            SampleSequence(tokens=[13], logprobs=[-0.5], stop_reason="stop"),
        ])
        self.assertEqual(response.output_tokens, 0)
        self.assertEqual(compute_sample_tokens(response, prompt=self.image_prompt()), SampleTokens(4, 3))
        self.assertEqual(response.output_tokens, 0)

    def test_zero_output_usage_handles_compatible_shapes_and_empty_results(self):
        for response, expected in (
            ({"samples": [{"completion_tokens": [11, 12]}, {"tokens": [13]}]}, 3),
            ({"sequences": [{"tokens": []}]}, 0),
            ({"sequences": []}, 0),
            ({}, 0),
        ):
            response = {"input_tokens": 4, "output_tokens": 0, **response}
            with self.subTest(response=response):
                self.assertEqual(compute_sample_tokens(response), SampleTokens(4, expected))

    def test_reported_positive_output_usage_still_takes_precedence(self):
        response = SampleResponse(
            sequences=[SampleSequence(tokens=[11], logprobs=[-0.5], stop_reason="stop")],
            input_tokens=8, output_tokens=9,
        )
        self.assertEqual(compute_sample_tokens(response, prompt=self.image_prompt()), SampleTokens(8, 9))

    def test_invalid_output_usage_is_not_hidden_by_sequence_fallback(self):
        for value in (False, -1, 1.5, "0", float("nan")):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "nonnegative integer"):
                compute_sample_tokens({"input_tokens": 4, "output_tokens": value,
                                       "sequences": [{"tokens": [11, 12]}]})

    def test_fallback_rejects_sequences_without_token_information(self):
        for usage in (None, 0):
            with self.subTest(usage=usage), self.assertRaisesRegex(ValueError, "no token IDs"):
                compute_sample_tokens({"input_tokens": 4, "output_tokens": usage, "sequences": [{}]})


if __name__ == "__main__":
    unittest.main()
