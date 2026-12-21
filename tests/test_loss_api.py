"""PyTRIO loss contracts stay aligned across algorithm-facing adapters."""

from __future__ import annotations

import asyncio
import itertools
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from pytrio.types import EncodedTextChunk, ImageChunk, ModelInput

from triotune.api.loss_api import (
    BuiltinPyTrioObjective,
    LossInputCISPO,
    LossInputCrossEntropy,
    LossInputDRO,
    LossInputImportanceSampling,
    LossInputPPO,
    LossInputPolicy,
    LossSpec,
    PolicyLossInput,
    SupervisedLossInput,
)
from triotune.dataset import PreparedInput


_SUPERVISED_INPUTS = (SupervisedLossInput, LossInputCrossEntropy)
_POLICY_INPUTS = (
    PolicyLossInput, LossInputPolicy, LossInputImportanceSampling,
    LossInputPPO, LossInputCISPO, LossInputDRO,
)
_ALL_INPUTS = _SUPERVISED_INPUTS + _POLICY_INPUTS


def _policy_fields(input_type, length=2):
    if issubclass(input_type, PolicyLossInput):
        return {"logprobs": [-0.5] * length, "advantages": [1.0] * length}
    return {}


class ModelInputKeywordTests(unittest.TestCase):
    def test_new_keyword_and_existing_aliases_produce_identical_text_datums(self):
        for input_type in _ALL_INPUTS:
            for name in ("multi_model_imputs", "model_tokens", "input_ids"):
                with self.subTest(input_type=input_type, name=name):
                    value = input_type(
                        **{name: [10, 11]}, target_ids=[11, 12],
                        **_policy_fields(input_type),
                    )
                    positional = input_type(
                        [10, 11], [11, 12], **_policy_fields(input_type)
                    )
                    self.assertEqual(value.loss_fn_inputs, positional.loss_fn_inputs)
                    self.assertEqual(value.input_ids, [10, 11])
                    datum = value.to_datum()
                    self.assertEqual(datum.model_input.to_ints(), [10, 11])
                    spec = LossSpec("ppo" if value.family == "policy" else "cross_entropy")
                    spec.validate_loss_inputs(value)
                    spec.validate_datum(datum)

    def test_input_spellings_are_mutually_exclusive_even_for_equal_values(self):
        names = ("multi_model_imputs", "model_tokens", "input_ids")
        for input_type in _ALL_INPUTS:
            for count in (2, 3):
                for supplied in itertools.combinations(names, count):
                    with self.subTest(input_type=input_type, supplied=supplied):
                        with self.assertRaisesRegex(TypeError, "pass either|pass only one"):
                            input_type(
                                **{name: [10, 11] for name in supplied},
                                target_tokens=[11, 12], **_policy_fields(input_type),
                            )

    def test_none_still_means_omitted_and_missing_inputs_fail(self):
        for input_type in _ALL_INPUTS:
            for selected in ("multi_model_imputs", "model_tokens", "input_ids"):
                with self.subTest(input_type=input_type, selected=selected):
                    inputs = dict.fromkeys(("multi_model_imputs", "model_tokens", "input_ids"))
                    inputs[selected] = [10, 11]
                    value = input_type(
                        **inputs, target_tokens=[11, 12], **_policy_fields(input_type)
                    )
                    self.assertEqual(value.model_tokens, [10, 11])
            with self.subTest(input_type=input_type):
                with self.assertRaisesRegex(TypeError, "are required"):
                    input_type(target_tokens=[11, 12], **_policy_fields(input_type))
                with self.assertRaisesRegex(TypeError, "are required"):
                    input_type(multi_model_imputs=[10, 11], **_policy_fields(input_type))

    def test_other_alias_conflicts_still_fail_with_new_keyword(self):
        for input_type in _ALL_INPUTS:
            with self.subTest(input_type=input_type):
                with self.assertRaisesRegex(TypeError, "target_tokens or target_ids"):
                    input_type(
                        multi_model_imputs=[10, 11], target_tokens=[11, 12], target_ids=[11, 12],
                        **_policy_fields(input_type),
                    )
        for input_type in _POLICY_INPUTS:
            with self.subTest(input_type=input_type):
                value = input_type(
                    multi_model_imputs=[10, 11], target_ids=[11, 12],
                    behavior_logprobs=[-0.5, -0.5], advantages=[1.0, 1.0],
                )
                self.assertEqual(value.logprobs, [-0.5, -0.5])
                with self.assertRaisesRegex(TypeError, "logprobs or behavior_logprobs"):
                    input_type(
                        multi_model_imputs=[10, 11], target_tokens=[11, 12],
                        behavior_logprobs=[-0.5, -0.5], **_policy_fields(input_type),
                    )

    def test_prepared_and_sdk_image_inputs_preserve_chunks_and_expanded_length(self):
        model_input = ModelInput(chunks=[
            EncodedTextChunk(tokens=[10]),
            ImageChunk(data=b"image", format="png", expected_tokens=3),
            EncodedTextChunk(tokens=[11]),
        ])
        prepared = PreparedInput(model_input)
        targets = [-100, -100, -100, 11, 12]
        for input_type in _ALL_INPUTS:
            policy_fields = _policy_fields(input_type, 5)
            if policy_fields:
                policy_fields["advantages"] = [0.0, 0.0, 0.0, 1.0, 1.0]
            for source in (prepared, model_input):
                with self.subTest(input_type=input_type, prepared=source is prepared):
                    factory = Mock(side_effect=AssertionError("Must preserve chunks"))
                    with (
                        patch.object(ModelInput, "from_ints", side_effect=AssertionError),
                        patch.object(ModelInput, "to_ints", side_effect=AssertionError),
                    ):
                        value = input_type(
                            multi_model_imputs=source, target_tokens=targets,
                            **policy_fields,
                        )
                        datum = value.to_datum(model_input_factory=factory)
                        spec = LossSpec("ppo" if value.family == "policy" else "cross_entropy")
                        spec.validate_loss_inputs(value)
                        spec.validate_datum(datum)
                    factory.assert_not_called()
                    self.assertIs(datum.model_input, model_input)
                    self.assertEqual(datum.loss_fn_inputs["target_tokens"].data, targets)
                    with self.assertRaisesRegex(ValueError, "equal lengths"):
                        input_type(
                            multi_model_imputs=source, target_tokens=[11, 12],
                            **policy_fields,
                        )
                    bad_fields = ("weights",) if value.family == "supervised" else ("logprobs", "advantages")
                    for name in bad_fields:
                        fields = {**policy_fields, name: [1.0, 1.0]}
                        with self.assertRaisesRegex(ValueError, "align with model_tokens"):
                            input_type(multi_model_imputs=source, target_tokens=targets, **fields)

    def test_new_keyword_retains_token_validation(self):
        for input_type in _ALL_INPUTS:
            for tokens, error in (([], ValueError), ([True, 11], TypeError), ([-1, 11], ValueError)):
                with self.subTest(input_type=input_type, tokens=tokens):
                    with self.assertRaises(error):
                        input_type(
                            multi_model_imputs=tokens, target_tokens=[11, 12],
                            **_policy_fields(input_type),
                        )


class ExpandedTargetValidationTests(unittest.TestCase):
    def setUp(self):
        self.model_input = ModelInput(chunks=[
            EncodedTextChunk(tokens=[10]),
            ImageChunk(data=b"image", format="png", expected_tokens=3),
            EncodedTextChunk(tokens=[11]),
        ])
        self.targets = [-100, -100, -100, 11, 12]

    def test_every_loss_rejects_unmasked_image_targets(self):
        for input_type in _ALL_INPUTS:
            for index in range(3):
                targets = self.targets.copy()
                targets[index] = 42
                with self.subTest(input_type=input_type, index=index):
                    with self.assertRaisesRegex(ValueError, "Image next-token targets"):
                        input_type(
                            self.model_input, targets, **_policy_fields(input_type, 5)
                        )

    def test_ignored_weights_and_advantages_must_be_zero(self):
        for input_type in _ALL_INPUTS:
            fields = (
                {"logprobs": [0.0] * 5, "advantages": [0.0, 1.0, 0.0, 1.0, 1.0]}
                if issubclass(input_type, PolicyLossInput)
                else {"weights": [0.0, 1.0, 0.0, 1.0, 1.0]}
            )
            with self.subTest(input_type=input_type):
                with self.assertRaisesRegex(ValueError, "zero at ignored target"):
                    input_type(self.model_input, self.targets, **fields)

    def test_raw_datums_cannot_bypass_image_or_auxiliary_validation(self):
        for loss in ("cross_entropy", "custom_ce", "importance_sampling", "ppo", "cispo", "dro"):
            spec = LossSpec(loss)
            fields = {"target_tokens": self.targets.copy()}
            if spec.is_policy:
                fields.update(logprobs=[0.0] * 5, advantages=[0.0] * 5)
            else:
                fields["weights"] = [0.0, 0.0, 0.0, 1.0, 1.0]
            datum = SimpleNamespace(model_input=self.model_input, loss_fn_inputs=fields)
            spec.validate_datum(datum)
            for name in fields:
                bad_fields = {**fields, name: fields[name][:-1]}
                with self.subTest(loss=loss, short=name):
                    with self.assertRaisesRegex(ValueError, "length"):
                        spec.validate_datum(SimpleNamespace(
                            model_input=self.model_input, loss_fn_inputs=bad_fields
                        ))
            fields["target_tokens"][0] = 42
            with self.assertRaisesRegex(ValueError, "Image next-token targets"):
                spec.validate_datum(datum)
            fields["target_tokens"][0] = -100
            fields["advantages" if spec.is_policy else "weights"][0] = 1.0
            with self.assertRaisesRegex(ValueError, "zero at ignored target"):
                spec.validate_datum(datum)

    def test_mapping_fields_must_have_equal_lengths_without_a_model_input(self):
        for loss, fields in (
            ("cross_entropy", {"target_tokens": [11, 12], "weights": [1.0]}),
            ("ppo", {"target_tokens": [11, 12], "logprobs": [-0.5], "advantages": [1.0, 1.0]}),
        ):
            with self.subTest(loss=loss):
                with self.assertRaisesRegex(ValueError, "length"):
                    LossSpec(loss).validate_loss_inputs(fields)

    def test_no_effective_targets_remain_valid_with_neutral_fields(self):
        for input_type in _ALL_INPUTS:
            fields = (
                {"logprobs": [0.0] * 5, "advantages": [0.0] * 5}
                if issubclass(input_type, PolicyLossInput) else {"weights": [0.0] * 5}
            )
            with self.subTest(input_type=input_type):
                value = input_type(self.model_input, [-100] * 5, **fields)
                spec = LossSpec("ppo" if value.family == "policy" else "cross_entropy")
                spec.validate_loss_inputs(value)
                spec.validate_datum(value.to_datum())

    def test_chunk_sizes_define_length_without_flattening_or_sdk_len(self):
        source = SimpleNamespace(chunks=self.model_input.chunks)
        self.assertEqual(PreparedInput(source).length, 5)
        with patch.object(ModelInput, "to_ints", side_effect=AssertionError):
            value = SupervisedLossInput(source, self.targets)
            LossSpec("cross_entropy").validate_loss_inputs(value)
            LossSpec("cross_entropy").validate_datum(SimpleNamespace(
                model_input=source, loss_fn_inputs=value.loss_fn_inputs
            ))


class _Future:
    def __init__(self, value: object) -> None:
        self.value = value

    def result(self) -> object:
        return self.value

    def __await__(self):
        async def resolve():
            await asyncio.sleep(0)
            return self.value

        return resolve().__await__()


class _Client:
    def __init__(self) -> None:
        self.calls: list[tuple[list[object], dict[str, object]]] = []

    def forward_backward(self, datums, **kwargs):
        self.calls.append((list(datums), dict(kwargs)))
        return _Future(SimpleNamespace(metrics={"loss_mean": 0.25}))

    async def forward_backward_async(self, datums, **kwargs):
        self.calls.append((list(datums), dict(kwargs)))
        return _Future(SimpleNamespace(metrics={"loss_mean": 0.25}))


class LossContractTests(unittest.IsolatedAsyncioTestCase):
    def test_supervised_and_policy_inputs_enforce_distinct_fields(self) -> None:
        supervised = SupervisedLossInput(
            model_tokens=[10, 11],
            target_tokens=[11, -100],
            weights=[1.0, 0.0],
        )
        policy = PolicyLossInput(
            model_tokens=[10, 11],
            target_tokens=[-100, 12],
            behavior_logprobs=[0.0, -0.5],
            advantages=[0.0, 1.0],
        )

        LossSpec("cross_entropy").validate_loss_inputs(supervised)
        LossSpec("ppo").validate_loss_inputs(policy)
        with self.assertRaisesRegex(TypeError, "requires policy inputs"):
            LossSpec("ppo").validate_loss_inputs(supervised)
        with self.assertRaisesRegex(TypeError, "requires supervised inputs"):
            LossSpec("cross_entropy").validate_loss_inputs(policy)

    def test_loss_options_are_validated_per_objective(self) -> None:
        self.assertEqual(
            LossSpec("ppo").effective_config,
            {"clip_low_threshold": 0.8, "clip_high_threshold": 1.2},
        )
        self.assertEqual(LossSpec("dro").effective_config, {"beta": 0.05})
        with self.assertRaisesRegex(ValueError, "does not support"):
            LossSpec("importance_sampling", {"beta": 0.1})
        with self.assertRaisesRegex(ValueError, "0 <= low <= high"):
            LossSpec("cispo", {"clip_low_threshold": 2.0, "clip_high_threshold": 1.0})

    async def test_builtin_objective_uses_one_sync_and_async_call_shape(self) -> None:
        datum = PolicyLossInput(
            model_tokens=[10, 11],
            target_tokens=[-100, 12],
            behavior_logprobs=[0.0, -0.5],
            advantages=[0.0, 1.0],
        ).to_datum()
        client = _Client()
        objective = BuiltinPyTrioObjective(
            LossSpec(
                "cispo",
                {"clip_low_threshold": 0.0, "clip_high_threshold": 4.0},
            )
        )

        sync_result = objective.forward_backward(client, [datum])
        async_result = await objective.forward_backward_async(client, [datum])

        self.assertEqual(sync_result.metrics["loss_mean"], 0.25)
        self.assertEqual(async_result.metrics["loss_mean"], 0.25)
        expected = {
            "loss_fn": "cispo",
            "loss_fn_config": {
                "clip_low_threshold": 0.0,
                "clip_high_threshold": 4.0,
            },
            "auto_shift": False,
        }
        self.assertEqual(client.calls[0][1], expected)
        self.assertEqual(client.calls[1][1], expected)


if __name__ == "__main__":
    unittest.main()
