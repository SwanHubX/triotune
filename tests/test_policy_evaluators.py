"""Validate built-in text evaluators and the custom evaluator boundary."""

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from triotune.utils.cli.evaluators import (
    ExactMatchEvaluator,
    GSM8KEvaluator,
    build_evaluator,
    extract_gsm8k_answer,
)
from triotune.utils.cli.policy_runtime import TextGeneration


class EvaluatorTests(unittest.IsolatedAsyncioTestCase):
    def row(self, *, reference="42", original=None):
        return SimpleNamespace(
            id="sample-1",
            location="dataset [test] row 0",
            row={"reference": reference, "response": reference},
            original={"answer": reference} if original is None else original,
        )

    async def test_exact_match_scores_each_generation_and_aggregates(self):
        item = self.row()
        evaluator = ExactMatchEvaluator([item])
        scores = await evaluator.score(
            item,
            [TextGeneration(" 42 ", [4], "stop"), TextGeneration("41", [5], "stop")],
        )
        self.assertEqual([score["exact_match"] for score in scores], [True, False])
        self.assertEqual(evaluator.metrics()["accuracy"], 0.5)
        self.assertEqual(evaluator.metrics()["generations"], 2)

    async def test_gsm8k_answer_extraction_and_parse_failures(self):
        self.assertEqual(extract_gsm8k_answer("work\n#### 1,234"), "1234")
        self.assertEqual(extract_gsm8k_answer(r"answer \boxed{2.50}"), "2.5")
        self.assertEqual(extract_gsm8k_answer("answer 10"), "10")
        item = self.row(reference="#### 42")
        evaluator = GSM8KEvaluator([item], reference_key="response")
        scores = await evaluator.score(
            item,
            [TextGeneration("#### 42", [4], "stop"), TextGeneration("no answer", [5], "stop")],
        )
        self.assertEqual([score["exact_match"] for score in scores], [True, False])
        self.assertEqual(evaluator.metrics()["parse_failures"], 1)

    def test_required_reference_is_checked_before_runtime(self):
        item = self.row(reference=None, original={})
        with self.assertRaisesRegex(ValueError, "reference"):
            ExactMatchEvaluator([item])

    def test_custom_factory_requires_the_supported_contract(self):
        class Invalid:
            def __init__(self, rows):
                self.rows = rows

        with patch(
            "triotune.utils.cli.evaluators.import_module",
            return_value=SimpleNamespace(evaluator=Invalid),
        ):
            with self.assertRaisesRegex(TypeError, "score"):
                build_evaluator("example:evaluator", [self.row()])
