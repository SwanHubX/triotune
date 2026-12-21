"""Sampling scores retain expanded image positions until completion selection."""

from __future__ import annotations

import asyncio
import itertools
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from pytrio.types import EncodedTextChunk, ImageChunk, ModelInput

from triotune.dataset import PreparedInput
from triotune.trainer.ppo.rollout import score_reference
from triotune.trainer.ppo.datum import completion_logprobs as forward_completion_logprobs
from triotune.utils.training_scores import training_logprobs
from triotune.utils.scoring import (
    completion_logprobs,
    score_completion,
    score_completion_async,
)


def image(positions=3):
    return ImageChunk(data=b"image", format="png", expected_tokens=positions)


def prompts():
    return (
        PreparedInput.from_tokens([10, 11]),
        PreparedInput(ModelInput(chunks=[image()])),
        PreparedInput(ModelInput(chunks=[EncodedTextChunk(tokens=[10]), image()])),
        PreparedInput(ModelInput(chunks=[image(), EncodedTextChunk(tokens=[11])])),
        PreparedInput(ModelInput(chunks=[
            image(2), EncodedTextChunk(tokens=[10]), image(4),
            EncodedTextChunk(tokens=[11]),
        ])),
    )


class CompletionLogprobTests(unittest.TestCase):
    def test_prepared_and_sdk_prompts_use_expanded_model_positions(self):
        for prepared in prompts():
            values = [None] * len(prepared) + [-0.5, -0.25]
            original = values.copy()
            for prompt in (prepared, prepared.model_input):
                with self.subTest(spans=prepared.image_spans, source=type(prompt)):
                    with (
                        patch.object(ModelInput, "from_ints", side_effect=AssertionError),
                        patch.object(ModelInput, "to_ints", side_effect=AssertionError),
                    ):
                        result = completion_logprobs(values, prompt=prompt, completion_length=2)
                    self.assertEqual(result, [-0.5, -0.25])
            self.assertEqual(values, original)

    def test_condition_none_distribution_never_moves_completion_boundary(self):
        prompt = prompts()[2]
        # Include all distributions, including a real zero next to missing
        # scores. None must never become a valid zero or shift the suffix.
        for prefix in itertools.product((None, 0.0, -9.0), repeat=len(prompt)):
            with self.subTest(prefix=prefix):
                self.assertEqual(
                    completion_logprobs(
                        [*prefix, -0.5, 0.0], prompt=prompt, completion_length=2,
                    ),
                    [-0.5, 0.0],
                )

    def test_missing_or_invalid_generated_text_fails_at_its_original_position(self):
        prompt = prompts()[2]
        for invalid in (None, float("nan"), float("inf"), -float("inf"), True, "-0.5", 0.5):
            for offset in range(2):
                values = [None] * len(prompt) + [-0.5, -0.25]
                values[len(prompt) + offset] = invalid
                with self.subTest(invalid=invalid, offset=offset):
                    with self.assertRaisesRegex(
                        ValueError, rf"Reference completion.*expanded position {len(prompt) + offset}"
                    ):
                        completion_logprobs(
                            values, prompt=prompt, completion_length=2, source="Reference",
                        )
        with self.assertRaisesRegex(ValueError, "completion token 0"):
            completion_logprobs([None] * (len(prompt) + 2), prompt=prompt, completion_length=2)

    def test_invalid_condition_values_are_excluded_before_text_scoring(self):
        prompt = prompts()[2]
        self.assertEqual(
            completion_logprobs(
                [None, float("nan"), float("inf"), None, -0.5],
                prompt=prompt, completion_length=1,
            ),
            [-0.5],
        )

    def test_compact_filtered_or_shifted_outputs_are_rejected(self):
        prompt = prompts()[2]
        for values in (
            [-0.5, -0.25],
            [None, -0.5, -0.25],
            [None] * (len(prompt) - 1) + [-0.5, -0.25],
            [None] * (len(prompt) + 1) + [-0.5, -0.25],
        ):
            with self.subTest(values=values):
                with self.assertRaisesRegex(ValueError, "full prompt plus completion"):
                    completion_logprobs(values, prompt=prompt, completion_length=2)

    def test_legacy_explicit_length_and_raw_prompt_remain_supported(self):
        for kwargs in ({"prompt_length": 2}, {"prompt": [10, 11]}, {"prompt": (10, 11)}):
            self.assertEqual(
                completion_logprobs([None, -9.0, -0.5], completion_length=1, **kwargs),
                [-0.5],
            )
        with self.assertRaisesRegex(TypeError, "either prompt or prompt_length"):
            completion_logprobs([None, -0.5], prompt=[10], prompt_length=1, completion_length=1)
        with self.assertRaisesRegex(TypeError, "required"):
            completion_logprobs([None, -0.5], completion_length=1)
        for kwargs in (
            {"prompt_length": 0, "completion_length": 1},
            {"prompt_length": True, "completion_length": 1},
            {"prompt_length": 1, "completion_length": 0},
            {"prompt_length": 1, "completion_length": True},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                completion_logprobs([None, -0.5], **kwargs)


class TrainingScoreTests(unittest.TestCase):
    def test_forward_contract_uses_shifted_targets_and_ignores_invalid_image_scores(self):
        # A three-position image prompt predicts text from its last position.
        targets = [-100, -100, 12, -100, 14]
        raw = SimpleNamespace(data=[None, float("nan"), -0.5, None, -0.25])
        self.assertEqual(training_logprobs(raw, targets, source="Forward"),
                         [0.0, 0.0, -0.5, 0.0, -0.25])
        for invalid in (None, float("nan"), float("inf")):
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(ValueError, "text target 2"):
                    training_logprobs([None, None, invalid, None, -0.25], targets, source="Forward")
        for raw in ([None] * 6, [[-0.5]] * 5):
            with self.assertRaises(ValueError):
                training_logprobs(raw, targets, source="Forward")
        self.assertEqual(training_logprobs([None, float("nan")], [-100, -100], source="Forward"),
                         [0.0, 0.0])

    def test_ppo_forward_and_native_metrics_only_consume_active_text(self):
        from triotune.api.cli_args import PPOConfig
        from triotune.trainer.ppo.actor import _native_policy_metrics

        trajectory = SimpleNamespace(prompt_tokens=prompts()[1], completion_tokens=[12, 13], loss_mask=[True, False])
        output = {"logprobs": SimpleNamespace(data=[None, float("nan"), -0.5, None])}
        result = SimpleNamespace(loss_fn_outputs=[output])
        self.assertEqual(forward_completion_logprobs(result, [trajectory]), [[-0.5, 0.0]])
        batch = SimpleNamespace(trajectories=[trajectory], proximal_logprobs=[[-0.5, -1]], masks=[[True, False]])
        self.assertEqual(_native_policy_metrics(result, batch, PPOConfig())["policy/ratio"], 1.0)
        output["logprobs"].data[2] = None
        with self.assertRaisesRegex(ValueError, "text target 2"):
            forward_completion_logprobs(result, [trajectory])
        with self.assertRaisesRegex(ValueError, "text target 2"):
            _native_policy_metrics(result, batch, PPOConfig())

    def test_opd_forward_diagnostics_reject_missing_active_scores(self):
        from triotune.trainer.opd_trainer import _importance_metrics
        from triotune.utils.datums import completion_datum

        datum = completion_datum(prompts()[1], [12], logprobs=[-0.5], advantages=[1.0])
        output = {"logprobs": SimpleNamespace(data=[None, float("nan"), -0.5])}
        result = SimpleNamespace(loss_fn_outputs=[output])
        self.assertEqual(_importance_metrics(result, [datum], None)["policy/importance_ratio_mean"], 1.0)
        output["logprobs"].data[2] = None
        with self.assertRaisesRegex(ValueError, "text target 2"):
            _importance_metrics(result, [datum], None)


class ScoreCompletionTests(unittest.IsolatedAsyncioTestCase):
    async def test_sync_and_async_preserve_chunks_and_return_the_same_text_scores(self):
        for prepared in prompts():
            for prompt in (prepared, prepared.model_input):
                for completion in ([12], [12, 13]):
                    with self.subTest(spans=prepared.image_spans, source=type(prompt), completion=completion):
                        expected = [-0.5, -0.25][:len(completion)]
                        values = [None] * len(prepared) + expected
                        client = SimpleNamespace(
                            compute_logprobs=Mock(return_value=values),
                            compute_logprobs_async=AsyncMock(return_value=values),
                        )
                        factory = Mock(side_effect=AssertionError("Must preserve chunks"))
                        with (
                            patch.object(ModelInput, "from_ints", side_effect=AssertionError),
                            patch.object(ModelInput, "to_ints", side_effect=AssertionError),
                        ):
                            sync = score_completion(client, prompt, completion, model_input_factory=factory)
                            async_ = await score_completion_async(
                                client, prompt, completion, model_input_factory=factory,
                            )
                        self.assertEqual(sync, expected)
                        self.assertEqual(async_, expected)
                        sync_input = client.compute_logprobs.call_args.args[0]
                        async_input = client.compute_logprobs_async.call_args.args[0]
                        self.assertEqual(sync_input, async_input)
                        self.assertEqual(len(sync_input), len(prepared) + len(completion))
                        for actual, original in zip(sync_input.chunks, prepared.model_input.chunks):
                            self.assertIs(actual, original)
                        self.assertEqual(sync_input.chunks[-1].tokens, completion)
                        self.assertEqual(prepared.model_input.chunks, sync_input.chunks[:-1])
                        self.assertEqual(values, [None] * len(prepared) + expected)
                        factory.assert_not_called()

    async def test_raw_factory_and_async_sync_fallback_remain_supported(self):
        client = SimpleNamespace(compute_logprobs=Mock(return_value=[None, -9.0, -0.5]))
        for score in (
            score_completion(client, [10, 11], [12], model_input_factory=tuple),
            await score_completion_async(client, [10, 11], [12], model_input_factory=tuple),
        ):
            self.assertEqual(score, [-0.5])
        self.assertEqual(client.compute_logprobs.call_count, 2)
        client.compute_logprobs.assert_called_with((10, 11, 12))

    async def test_invalid_local_inputs_fail_before_the_remote_request(self):
        for prompt, completion in (
            ([], [12]), (PreparedInput(ModelInput(chunks=[])), [12]),
            ([True], [12]), (prompts()[2], []), (prompts()[2], [True]),
            (prompts()[2], [-1]), (prompts()[2], "12"),
        ):
            with self.subTest(prompt=type(prompt), completion=completion):
                client = SimpleNamespace(compute_logprobs=Mock(), compute_logprobs_async=AsyncMock())
                with self.assertRaises((TypeError, ValueError)):
                    score_completion(client, prompt, completion)
                with self.assertRaises((TypeError, ValueError)):
                    await score_completion_async(client, prompt, completion)
                client.compute_logprobs.assert_not_called()
                client.compute_logprobs_async.assert_not_awaited()

    async def test_bad_remote_outputs_fail_identically_in_both_paths(self):
        prompt = prompts()[2]
        for scores in (
            [None] * len(prompt) + [None],
            [None] * len(prompt) + [float("nan")],
            [None, -0.5],
        ):
            with self.subTest(scores=scores):
                client = SimpleNamespace(
                    compute_logprobs=Mock(return_value=scores),
                    compute_logprobs_async=AsyncMock(return_value=scores),
                )
                with self.assertRaises(ValueError) as sync_error:
                    score_completion(client, prompt, [12])
                with self.assertRaises(ValueError) as async_error:
                    await score_completion_async(client, prompt, [12])
                self.assertEqual(str(sync_error.exception), str(async_error.exception))

    async def test_async_scoring_still_resolves_nested_futures(self):
        prompt = prompts()[2]

        async def compute_logprobs_async(model_input):
            future = asyncio.get_running_loop().create_future()
            future.set_result([None] * len(prompt) + [-0.5])
            return future

        client = SimpleNamespace(compute_logprobs_async=compute_logprobs_async)
        self.assertEqual(await score_completion_async(client, prompt, [12]), [-0.5])

    async def test_ppo_reference_reuses_strict_completion_selection(self):
        class Trajectory:
            prompt_tokens = [10, 11]
            completion_tokens = [12]
            reference_logprobs = None

            def __post_init__(self):
                pass

        client = SimpleNamespace(compute_logprobs_async=AsyncMock(return_value=[None, None, -0.5]))
        trajectory = Trajectory()
        await score_reference(client, [trajectory])
        self.assertEqual(trajectory.reference_logprobs, [-0.5])
        for invalid in (None, float("nan")):
            client.compute_logprobs_async.return_value = [None, None, invalid]
            trajectory = Trajectory()
            with self.assertRaisesRegex(ValueError, "Reference completion"):
                await score_reference(client, [trajectory])
            self.assertIsNone(trajectory.reference_logprobs)


if __name__ == "__main__":
    unittest.main()
