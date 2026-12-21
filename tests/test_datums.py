"""Model-input materialization preserves SDK chunks and raw-token adapters."""

import unittest
from unittest.mock import Mock, patch

from pytrio.types import EncodedTextChunk, ImageChunk, ModelInput

from triotune.dataset import PreparedInput
from triotune.utils.datums import materialize_datum, materialize_model_input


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


if __name__ == "__main__":
    unittest.main()
