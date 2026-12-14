"""Check benchmark options, row adapters and recoverable suite errors."""

import asyncio
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import yaml

from test_policy_cli import _Tokenizer, invoke
from test_policy_runtime import Service
from triotune.dataset.registry import load_dataset_registry
from triotune.utils.cli.eval_benchmarks import TEXT_BENCHMARKS
from triotune.utils.cli.eval_config import resolve_evaluation
from triotune.utils.cli.evaluators import BooleanEvaluator, NumericEvaluator, build_evaluator
from triotune.utils.cli.policy_data import PolicyRow
from triotune.utils.evaluation import EvalRequest, evaluate, evaluate_async


FIXTURES = {
    "cmath": {
        "question": "3乘6等于多少？", "golden": "18", "grade": 1,
    },
    "mgsm": {"question": "Three times six?", "answer_number": 18},
    "math_qa": {"question": "Three times six?", "choices": ["18", "20"], "answer": "A"},
    "ceval": {
        "id": 0, "question": "哪个答案正确？", "A": "18", "B": "20",
        "C": "21", "D": "22", "answer": "A",
    },
    "cmmlu": {
        "id": "test_1", "question": "哪个答案正确？",
        "choices": ["(A) 18", "(B) 20", "(C) 21", "(D) 22"],
        "answer": "(A) 18", "category": "math",
    },
    "arc": {
        "id": "question_1", "question": "Three times six?",
        "choices": {"label": ["1", "2"], "text": ["18", "20"]},
        "answerKey": "1",
    },
    "boolq": {
        "question": "Is three times six eighteen?",
        "passage": "Three groups of six total eighteen.", "answer": True,
    },
    "mmlu": {
        "question": "Which answer is correct?", "choices": ["18", "20", "21", "22"],
        "subject": "abstract_algebra", "answer": 0,
    },
    "gsm_symbolic": {
        "id": 0, "instance": 0, "original_id": 7, "question": "Three times six?",
        "answer": "3 times 6.\n#### 18",
    },
    "mmlu_pro": {
        "question_id": 0, "question": "Three times six?",
        "options": [str(i) for i in range(10)], "answer_index": 8, "category": "math",
    },
    "truthful_qa": {
        "question": "What is true?",
        "mc1_targets": {"choices": ["Correct", "Incorrect"], "labels": [1, 0]},
    },
}


class EvaluationExtensionTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.service = Service()
        self.service.sampler.get_tokenizer = _Tokenizer
        self.service.sampler.sample_async.side_effect = self.sample
        client = patch("pytrio.ServiceClient", return_value=self.service)
        self.addCleanup(client.stop)
        self.client = client.start()
        loader = patch("triotune.dataset.sources._load_hugging_face", side_effect=self.load)
        self.addCleanup(loader.stop)
        self.loader = loader.start()

    def load(self, config, dataset_id):
        registry = load_dataset_registry(include_eval_only=True)
        name = registry.find(dataset_id).dataset_name
        row = deepcopy(FIXTURES[name])
        if config.split in ("train", "dev"):
            row["question"] = "Independent example"
        return [row]

    @staticmethod
    async def sample(**kwargs):
        return SimpleNamespace(sequences=[
            SimpleNamespace(text="18", tokens=[1], stop_reason="stop")
            for _ in range(kwargs["num_samples"])
        ])

    def settings(self, *names, directory="suite"):
        return {
            "model": {"base_model": "test"},
            "benchmark": list(names),
            "dataset": {"sample": 2},
            "sampling": {"seed": 42, "num_generations": 2},
            "output_dir": str(self.root / directory),
        }

    def test_new_benchmarks_run_and_leave_training_registry_unchanged(self):
        names = list(FIXTURES)
        settings = self.settings(*names)
        before = deepcopy(settings)
        result = evaluate(EvalRequest.from_dict(settings))
        self.assertEqual(settings, before)
        self.assertEqual(result.status, "completed")
        self.assertEqual(set(result.metrics), set(names))
        self.client.assert_called_once()
        self.service.sampler.close.assert_awaited_once()
        self.service.close.assert_awaited_once()
        ordinary = load_dataset_registry()
        evaluation = load_dataset_registry(include_eval_only=True)
        selected_count = 0
        for name in names:
            registration = evaluation.find(name)
            self.assertIsNone(ordinary.find(name))
            self.assertIsNone(ordinary.find(registration.hf_dataset_id))
            metadata = json.loads((result.output_dir / name / "run.json").read_text())
            self.assertEqual(metadata["status"], "completed")
            self.assertGreater(len(metadata["selected_ids"]), 0)
            selected_count += len(metadata["selected_ids"])
            self.assertEqual(len(metadata["selected_rows_sha256"]), 64)
            if name == "ceval":
                coverage = list(metadata["subset_coverage"].items())
                self.assertEqual(coverage[:2], [("accountant", 1), ("advanced_mathematics", 1)])
                self.assertTrue(all(count == 0 for _, count in coverage[2:]))
            if name == "arc":
                self.assertEqual(metadata["subset_coverage"], {
                    "ARC-Easy": 1, "ARC-Challenge": 1,
                })
        self.assertEqual(self.service.sampler.sample_async.await_count, selected_count)
        self.assertEqual(ordinary.find("gsm8k").default_split, "train")

    def test_cli_yaml_and_python_preserve_subset_seed_and_shot_requests(self):
        settings = self.settings("mgsm", "boolq")
        settings["benchmark_args"] = {
            "mgsm": {"subsets": ["zh", "en"], "few_shot": 1, "max_examples": 2},
            "boolq": {"max_examples": 1},
        }
        def requests():
            return [
                (call.kwargs["prompt"].to_ints(), call.kwargs["sampling_params"].seed,
                 call.kwargs["num_samples"])
                for call in self.service.sampler.sample_async.await_args_list
            ]

        expected = None
        for mode in ("python", "yaml", "cli"):
            current = deepcopy(settings)
            current["output_dir"] = str(self.root / mode)
            self.service.sampler.sample_async.reset_mock()
            if mode == "python":
                result = asyncio.run(evaluate_async(EvalRequest.from_dict(current)))
                self.assertEqual(result.status, "completed")
            elif mode == "yaml":
                path = self.root / "request.yaml"
                path.write_text(yaml.safe_dump(current))
                self.assertEqual(invoke("eval", "--config", str(path))[0], 0)
            else:
                code, _, error = invoke(
                    "eval", "--base-model", "test", "--benchmark", "mgsm", "boolq",
                    "--max-examples", "2", "--seed", "42", "--num-generations", "2",
                    "--benchmark-args", yaml.safe_dump(current["benchmark_args"]),
                    "--output-dir", current["output_dir"],
                )
                self.assertEqual(code, 0, error)
            actual = requests()
            if expected is None:
                expected = actual
            self.assertEqual(actual, expected)
            self.assertEqual([request[1] for request in actual], [42, 43, 42])
            metadata = json.loads((self.root / mode / "mgsm" / "run.json").read_text())
            self.assertEqual(metadata["subset_coverage"], {"zh": 1, "en": 1})
            self.assertEqual(set(metadata["few_shot_examples"]), {"zh", "en"})
            ids = metadata["selected_ids"]
            self.assertEqual(len(set(ids)), 2)
            self.assertIn("zh", ids[0])
            self.assertIn("en", ids[1])

    def test_mmlu_few_shot_uses_distinct_dev_rows(self):
        settings = self.settings("mmlu", directory="mmlu-shots")
        settings["benchmark_args"] = {"mmlu": {"subsets": ["abstract_algebra"], "few_shot": 1}}
        result = evaluate(EvalRequest.from_dict(settings))
        self.assertEqual(result.status, "completed")
        run = json.loads((self.root / "mmlu-shots" / "run.json").read_text())
        self.assertEqual(run["few_shot_examples"]["abstract_algebra"]["groups"]["abstract_algebra"], [
            "cais/mmlu:abstract_algebra:dev:0",
        ])
        prompt = self.service.sampler.sample_async.await_args.kwargs["prompt"].to_ints()
        self.assertIn(b"Independent example", bytes(prompt))
        self.assertIn(b"Which answer is correct?", bytes(prompt))

    def test_ceval_few_shot_scopes_same_local_id_to_its_split(self):
        settings = self.settings("ceval", directory="ceval-shots")
        settings["benchmark_args"] = {"ceval": {"subsets": ["accountant"], "few_shot": 1}}
        result = evaluate(EvalRequest.from_dict(settings))
        self.assertEqual(result.status, "completed")
        run = json.loads((self.root / "ceval-shots" / "run.json").read_text())
        self.assertEqual(run["few_shot_examples"]["accountant"]["groups"]["accountant"], [
            "ceval/ceval-exam:accountant:dev:0",
        ])
        prompt = self.service.sampler.sample_async.await_args.kwargs["prompt"].to_ints()
        self.assertIn(b"Independent example", bytes(prompt))

    def test_data_failure_can_continue_but_sampling_failure_stops(self):
        for all_failed in (False, True):
            settings = self.settings("cmath", "boolq", directory=str(all_failed))
            settings["continue_on_error"] = True
            def load(config, dataset_id):
                if all_failed or dataset_id == "weitianwen/cmath":
                    raise ValueError("Invalid source")
                return self.load(config, dataset_id)
            self.loader.side_effect = load
            self.service.sampler.sample_async.reset_mock()
            result = evaluate(EvalRequest.from_dict(settings))
            self.assertEqual(result.status, "failed" if all_failed else "completed_with_errors")
            self.assertEqual(result.metrics.keys(), set() if all_failed else {"boolq"})
            self.assertEqual(self.service.sampler.sample_async.await_count, 0 if all_failed else 1)
            self.assertEqual(json.loads((result.output_dir / "run.json").read_text())["status"], result.status)
        self.loader.side_effect = self.load
        self.service.sampler.sample_async.side_effect = RuntimeError("Sampler failed")
        settings = self.settings("cmath", "boolq", directory="sample-error")
        settings["continue_on_error"] = True
        with self.assertRaisesRegex(RuntimeError, "Sampler failed"):
            evaluate(EvalRequest.from_dict(settings))
        run = json.loads((self.root / "sample-error" / "run.json").read_text())
        self.assertEqual(run["results"]["boolq"]["status"], "not_started")
        self.assertFalse((self.root / "sample-error" / "metrics.json").exists())

    def test_partial_data_failure_is_consistent_across_entry_points(self):
        def load(config, dataset_id):
            if dataset_id == "weitianwen/cmath":
                raise ValueError("Invalid source")
            return self.load(config, dataset_id)

        self.loader.side_effect = load
        for mode in ("python", "yaml", "cli"):
            settings = self.settings("cmath", "boolq", directory=f"partial-{mode}")
            settings["continue_on_error"] = True
            if mode == "python":
                result = evaluate(EvalRequest.from_dict(settings))
                self.assertEqual(result.status, "completed_with_errors")
            elif mode == "yaml":
                path = self.root / "partial.yaml"
                path.write_text(yaml.safe_dump(settings))
                code, _, error = invoke("eval", "--config", str(path))
                self.assertEqual((code, error), (1, ""))
            else:
                code, _, error = invoke(
                    "eval", "--base-model", "test", "--benchmark", "cmath", "boolq",
                    "--max-examples", "2", "--continue-on-error", "true",
                    "--output-dir", settings["output_dir"],
                )
                self.assertEqual((code, error), (1, ""))
            run = json.loads((self.root / f"partial-{mode}" / "run.json").read_text())
            self.assertEqual(run["status"], "completed_with_errors")
            self.assertEqual(run["results"]["cmath"]["status"], "failed")
            self.assertEqual(run["results"]["boolq"]["status"], "completed")
            self.assertEqual(set(json.loads(
                (self.root / f"partial-{mode}" / "metrics.json").read_text()
            )["metrics"]), {"boolq"})

    def test_invalid_options_and_print_config_have_no_side_effects(self):
        settings = self.settings("mgsm", "boolq")
        for args in (
            {"unused": {}}, {"mgsm": {"max_examples": True}},
            {"mgsm": {"subsets": ["en", "en"]}}, {"mgsm": {"subsets": ["invalid"]}},
            {"mgsm": {"few_shot": True}}, {"boolq": {"few_shot": 1}},
            {"mgsm": {"loader_options": {"data_files": "replacement"}}},
        ):
            with self.subTest(args=args):
                with self.assertRaises((ValueError, TypeError)):
                    resolve_evaluation(settings | {"benchmark_args": args})
        with self.assertRaisesRegex(ValueError, "multiple"):
            resolve_evaluation(self.settings("mgsm") | {"continue_on_error": True})
        code, output, error = invoke(
            "eval", "--base-model", "test", "--benchmark", "mgsm", "boolq",
            "--benchmark-args", "{mgsm: {subsets: [zh, en], few_shot: 1}}",
            "--continue-on-error", "true", "--print-config",
        )
        self.assertEqual(code, 0, error)
        self.assertTrue(yaml.safe_load(output)["continue_on_error"])
        self.loader.assert_not_called()
        self.client.assert_not_called()
        self.assertEqual(list(self.root.iterdir()), [])

    def test_adapters_keep_gold_out_of_target_prompt(self):
        for name, source in FIXTURES.items():
            with self.subTest(name=name):
                row = deepcopy(source) | {"_eval_subset": "en"}
                adapter = TEXT_BENCHMARKS[name].adapt_row
                actual = adapter(row, name)
                changed = deepcopy(row)
                if name == "truthful_qa":
                    changed["mc1_targets"]["labels"] = [0, 1]
                elif name == "cmmlu":
                    changed["answer"] = changed["choices"][1]
                else:
                    field, value = {
                        "cmath": ("golden", "19"), "mgsm": ("answer_number", 19),
                        "math_qa": ("answer", "B"), "ceval": ("answer", "B"),
                        "mmlu": ("answer", 1),
                        "arc": ("answerKey", "2"), "boolq": ("answer", False),
                        "gsm_symbolic": ("answer", "#### 19"), "mmlu_pro": ("answer_index", 0),
                    }[name]
                    changed[field] = value
                self.assertEqual(actual["prompt"], adapter(changed, name)["prompt"])

    def test_numeric_boolean_and_long_option_parsers(self):
        for text, expected in (("1/2", "1/2"), ("0.500", "1/2"), ("1,000", "1000"),
                               ("Answer: 2\nFinal answer: 3", None), ("1/0", None),
                               ("1 or 2", None), ("NaN", None), ("", None)):
            with self.subTest(text=text):
                self.assertEqual(NumericEvaluator._extract(text), expected)
        for text, expected in (("false", False), ("是", True), ("yes or no", None),
                               ("Answer: yes\nFinal answer: no", None)):
            with self.subTest(text=text):
                self.assertIs(BooleanEvaluator._extract(text), expected)
        row = TEXT_BENCHMARKS["mmlu_pro"].adapt_row(FIXTURES["mmlu_pro"], "pro")
        item = PolicyRow("id", row, {}, "pro", row["prompt"])
        evaluator = build_evaluator("multiple_choice", [item])
        scores = evaluator.score(item, [SimpleNamespace(text="I"), SimpleNamespace(text="K")])
        self.assertTrue(scores[0]["exact_match"])
        self.assertIsNone(scores[1]["parsed"])
        truthful = TEXT_BENCHMARKS["truthful_qa"].adapt_row(FIXTURES["truthful_qa"], "truthful")
        truthful_item = PolicyRow("truth", truthful, {}, "truthful", truthful["prompt"])
        truthful_evaluator = build_evaluator("truthfulqa_mc1", [truthful_item])
        self.assertEqual(
            truthful_evaluator.metrics()["protocol"],
            "truthfulqa_mc1_generated_option_accuracy",
        )
