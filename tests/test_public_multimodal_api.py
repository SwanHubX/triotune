"""Public multimodal imports share implementations and validation contracts."""

import importlib
import unittest

from pytrio.types import EncodedTextChunk, ImageChunk, ModelInput

from triotune import api, dataset, utils


class PublicMultimodalAPITests(unittest.TestCase):
    def test_preparation_exports_are_shared_with_dataset(self):
        names = (
            "IGNORE_INDEX", "PreparedInput", "MediaContext", "PromptExample",
            "SupervisedExample", "PreferenceExample", "ImagePromptExample",
            "ImageSupervisedExample", "ImagePreferenceExample", "get_prepared_input",
            "prepare_prompt", "prepare_sft", "prepare_preference", "prepare_rows",
        )
        for name in names:
            with self.subTest(name=name):
                self.assertIn(name, api.__all__)
                self.assertIn(name, dataset.__all__)
                self.assertIs(getattr(api, name), getattr(dataset, name))

    def test_runtime_exports_are_shared_with_utils_and_original_modules(self):
        modules = {
            "datums": (
                "causal_datum", "completion_datum", "materialize_datum",
                "materialize_model_input",
            ),
            "scoring": ("completion_logprobs", "score_completion", "score_completion_async"),
            "token_usage": (
                "SampleTokens", "compute_sample_tokens", "compute_target_tokens",
                "compute_train_tokens",
            ),
        }
        for module, names in modules.items():
            original = importlib.import_module(f"triotune.utils.{module}")
            for name in names:
                with self.subTest(module=module, name=name):
                    self.assertIn(name, api.__all__)
                    self.assertIn(name, utils.__all__)
                    self.assertIs(getattr(api, name), getattr(original, name))
                    self.assertIs(getattr(utils, name), getattr(original, name))

    def test_all_public_exports_resolve_without_duplicates(self):
        for module in (api, dataset, utils):
            with self.subTest(module=module.__name__):
                self.assertEqual(len(module.__all__), len(set(module.__all__)))
                self.assertTrue(all(hasattr(module, name) for name in module.__all__))

    def test_public_helpers_preserve_images_and_count_only_active_text_targets(self):
        prompt = api.PreparedInput(ModelInput(chunks=[
            EncodedTextChunk(tokens=[10]),
            ImageChunk(data=b"image", format="png", expected_tokens=3),
        ]))
        self.assertIs(api.materialize_model_input(prompt), prompt.model_input)
        datum = api.completion_datum(prompt, [12, 13], completion_mask=[True, False])
        self.assertEqual(datum.model_input.chunks[:2], prompt.model_input.chunks)
        self.assertEqual(datum.loss_fn_inputs["target_tokens"].data, [-100] * 3 + [12, -100])
        self.assertEqual(api.compute_train_tokens([datum]), 5)
        self.assertEqual(api.compute_target_tokens([datum]), 1)
        self.assertEqual(
            api.completion_logprobs(
                [None] * 4 + [-0.5, -0.25], prompt=prompt, completion_length=2,
            ),
            [-0.5, -0.25],
        )
        masked = api.completion_datum(prompt, [12], completion_mask=[False])
        self.assertEqual(api.compute_target_tokens([masked]), 0)
        with self.assertRaisesRegex(ValueError, "completion_mask"):
            api.completion_datum(prompt, [12], completion_mask=[])
        with self.assertRaisesRegex(ValueError, "expanded position 4"):
            api.completion_logprobs([None] * 5, prompt=prompt, completion_length=1)


if __name__ == "__main__":
    unittest.main()
