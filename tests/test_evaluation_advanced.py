"""Regression coverage for the extended benchmark protocols."""

import hashlib
import io
import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from triotune.utils.cli import eval_assets
from triotune.utils.cli.code_evaluator import CodeEvaluator
from triotune.utils.cli.eval_benchmarks import TEXT_BENCHMARKS
from triotune.utils.cli.eval_config import resolve_evaluation
from triotune.utils.cli.evaluators import build_evaluator
from triotune.utils.cli.policy_data import PolicyRow, load_policy_rows


def item(name, data, subset="default"):
    row = TEXT_BENCHMARKS[name].adapt_row(data | {"_eval_subset": subset}, name)
    return PolicyRow(name, row, data, name, row["prompt"])


def generations(*texts):
    return [SimpleNamespace(text=text) for text in texts]


class AdvancedScorers(unittest.TestCase):
    def optional_evaluator(self, name, row):
        try:
            return build_evaluator(name, [row])
        except RuntimeError as error:
            self.skipTest(str(error))

    def test_suite_resolves_all_candidate_benchmarks(self):
        plan = resolve_evaluation({"model": {"base_model": "fake"}, "benchmark": list(TEXT_BENCHMARKS)})
        self.assertEqual(len(plan), 31)
        self.assertEqual(next(i for i in plan if i.name == "tabmwp").config.dataset.hub, "local")
        self.assertEqual(len(next(i for i in plan if i.name == "bbh").subsets), 27)

    def test_asdiv_order_and_text(self):
        for expected, answer in (("1/2 (litres), 3 (cups)", "0.50; 3"), ("Yes", "YES.")):
            row = item("asdiv", {"body": "A story", "question": "Q?", "answer": expected, "solution_type": "test"})
            scores = build_evaluator("numeric_list", [row]).score(row, generations(answer, "3; 0.5"))
            self.assertEqual([s["exact_match"] for s in scores], [True, False])

    def test_gsm8k_indic_uses_answer_when_original_is_blank(self):
        row = item("gsm8k_indic", {"question": "Question", "original_answer": " ",
                                  "answer": "Explanation\n#### 18"}, "bn")
        score = build_evaluator("numeric", [row]).score(row, generations("18"))[0]
        self.assertTrue(score["exact_match"])

    def test_race_assigns_distinct_question_ids_to_shared_article(self):
        plan, = resolve_evaluation({"model": {"base_model": "fake"}, "benchmark": "race"})
        source = {"example_id": "high19432.txt", "article": "An article",
                  "options": ["One", "Two", "Three", "Four"]}
        with patch("triotune.dataset.sources._load_hugging_face", return_value=[
            source | {"question": "First question?", "answer": "C"},
            source | {"question": "Second question?", "answer": "D"},
        ]):
            rows, _ = load_policy_rows(plan.config, registry=plan.registry,
                                       adapt_row=TEXT_BENCHMARKS["race"].adapt_row, scoped_ids=True)
        self.assertEqual([row.id for row in rows], ["ehovy/race:high:test:0", "ehovy/race:high:test:1"])
        self.assertEqual([row.row["reference"] for row in rows], ["C", "D"])

    def test_bbh_scores_option_boolean_and_short_answer_protocols(self):
        for subset, target, answer, wrong in (
            ("date_understanding", "(C)", "Final answer: C", "Final answer: (B)"),
            ("navigate", "Yes", "YES.", "Unknown"),
            ("word_sorting", "blue green red", "blue green red", "blue red green"),
        ):
            with self.subTest(subset=subset):
                row = item("bbh", {"input": "Question", "target": target}, subset)
                evaluator = build_evaluator("bbh", [row])
                scores = evaluator.score(row, generations(answer, wrong))
                self.assertEqual([s["exact_match"] for s in scores], [True, False])
                self.assertEqual(evaluator.metrics()["subjects"][subset]["accuracy"], 0.5)

    def test_tabmwp_repairs_invalid_cache_offline(self):
        raw = json.dumps({"9": {"question": "How many?", "table": "a | 2", "choices": None,
                                "answer": "2", "split": "test"}}).encode()
        with tempfile.TemporaryDirectory() as root, patch.dict(
            eval_assets.TABMWP_ASSET, sha256=hashlib.sha256(raw).hexdigest(), rows=1,
        ), patch.dict(os.environ, HF_HUB_OFFLINE="0", HF_DATASETS_OFFLINE="0"), patch.object(
            eval_assets, "urlopen", return_value=io.BytesIO(raw),
        ) as download:
            path = eval_assets.prepare_tabmwp(root)
            self.assertEqual(json.loads(path.read_text())["test"][0]["id"], "9")
            path.write_text("{}")
            with patch.dict(os.environ, {"HF_HUB_OFFLINE": "1"}):
                self.assertEqual(eval_assets.prepare_tabmwp(root), path)
                row = item("tabmwp", json.loads(path.read_text())["test"][0])
                score = build_evaluator("table_answer", [row]).score(row, generations("2.0"))[0]
                self.assertTrue(score["exact_match"])
            download.assert_called_once()

    def test_math_equivalence(self):
        row = item("competition_math", {"problem": "Half?", "solution": r"Answer: \boxed{\frac{1}{2}}"})
        evaluator = self.optional_evaluator("math_equivalence", row)
        scores = evaluator.score(row, generations(r"\boxed{0.5}", r"\boxed{2}", ""))
        self.assertEqual([s["exact_match"] for s in scores], [True, False, False])
        self.assertEqual(evaluator.metrics()["parse_failures"], 1)

    def test_drop_scores_alternatives_and_multiple_spans(self):
        row = item("drop", {"question": "Who?", "passage": "A game",
                            "answer": {"spans": ["John Smith", "Mary Fox"]},
                            "validated_answers": [{"spans": ["John", "Mary"]}]})
        evaluator = self.optional_evaluator("drop", row)
        scores = evaluator.score(row, generations("Mary; John", "John Smith; Someone"))
        self.assertEqual([s["exact_match"] for s in scores], [True, False])
        self.assertGreater(scores[1]["f1"], 0)

    def test_ifeval_reports_prompt_and_instruction_denominators(self):
        row = item("ifeval", {"key": 1, "prompt": "Include red and blue",
                              "instruction_id_list": ["keywords:existence", "keywords:forbidden_words"],
                              "kwargs": [{"keywords": ["red", "blue"]}, {"forbidden_words": ["green"]}]})
        evaluator = self.optional_evaluator("ifeval", row)
        evaluator.score(row, generations("red blue", "red"))
        self.assertEqual(evaluator.metrics()["prompt_level_strict_acc"], 0.5)
        self.assertEqual(evaluator.metrics()["inst_level_strict_acc"], 0.75)


class CodeScoring(unittest.IsolatedAsyncioTestCase):
    async def test_humaneval_pass_at_k_and_resource_limit(self):
        row = item("humaneval", {"task_id": "task1", "entry_point": "answer",
                                "prompt": "def answer():\n", "test": "def check(f):\n    assert f() == 2\n"})
        evaluator = CodeEvaluator([row])
        try:
            await evaluator.preflight()
        except RuntimeError as error:
            self.skipTest(str(error))
        scores = await evaluator.score(row, generations("    return 2", "def answer(): return 3", "    while True: pass"))
        self.assertEqual([s["passed"] for s in scores], [True, False, False])
        self.assertIn(scores[2]["execution_status"], ("timeout", "resource_limit"))
        self.assertAlmostEqual(evaluator.metrics()["pass@1"], 1 / 3)
