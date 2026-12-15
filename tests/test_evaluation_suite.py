"""Exercise the same evaluation plan through CLI and Python."""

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
from triotune.utils.evaluation import EvalRequest, evaluate, evaluate_async


class EvaluationSuiteTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.data = {
            "openai/gsm8k": [
                {"question": f"Math {i}?", "answer": "#### 42"} for i in range(3)
            ],
            "cais/mmlu": [
                {"question": f"Choice {i}?", "choices": ["One", "Two", "Three", "Four"],
                 "subject": f"subject_{i}", "answer": 0}
                for i in range(3)
            ],
        }
        loader = patch(
            "triotune.dataset.sources._load_hugging_face", side_effect=self.load_dataset,
        )
        self.addCleanup(loader.stop)
        self.loader = loader.start()
        self.service = Service()
        self.service.sampler.get_tokenizer = _Tokenizer
        self.service.sampler.sample_async.side_effect = self.sample
        client = patch("pytrio.ServiceClient", return_value=self.service)
        self.addCleanup(client.stop)
        self.client = client.start()

    def load_dataset(self, config, name):
        self.assertEqual((config.subset, config.split), (
            "main" if name == "openai/gsm8k" else "all", "test",
        ))
        return self.data[name]

    @staticmethod
    async def sample(prompt, num_samples, sampling_params):
        text = bytes(prompt.to_ints()).decode()
        answers = (
            ["Final answer: (a).", "B", "Answer: A\nFinal answer: D"]
            if "Choice" in text else ["42", "41", "No answer"]
        )
        return SimpleNamespace(sequences=[
            SimpleNamespace(text=answer, tokens=[1], stop_reason="stop")
            for answer in answers[:num_samples]
        ])

    def settings(self, name, *benchmarks):
        return {
            "model": {"name": "test", "checkpoint": "trio://sampler/test"},
            "benchmark": list(benchmarks),
            "dataset": {"sample": 2},
            "sampling": {"seed": 42, "num_generations": 3, "temperature": 0.5,
                         "top_p": 0.8, "max_tokens": 40},
            "output_dir": str(self.root / name),
        }

    def cli(self, name, *options):
        return invoke(
            "eval", "--base-model", "test", "--checkpoint", "trio://sampler/test",
            "--output-dir", str(self.root / name), *options,
        )

    @staticmethod
    def read(path):
        return json.loads(path.read_text())

    def test_python_and_yaml_cli_preserve_single_benchmark_requests(self):
        def requests():
            calls = self.service.sampler.sample_async.await_args_list
            return [
                (
                    call.kwargs["prompt"].to_ints(), call.kwargs["num_samples"],
                    *(
                        getattr(call.kwargs["sampling_params"], key)
                        for key in ("seed", "max_tokens", "temperature", "top_p")
                    ),
                )
                for call in calls
            ]

        expected = {}
        for name in ("gsm8k", "mmlu"):
            result = evaluate(EvalRequest.from_dict(self.settings(name, name)))
            expected[name] = requests()
            self.service.sampler.sample_async.reset_mock()
            self.assertEqual(result.metrics[name], self.read(self.root / name / "metrics.json"))
            self.assertEqual(result.metrics[name]["accuracy"], 1 / 3)

        settings = self.settings("python", "mmlu", "gsm8k")
        previous = deepcopy(settings)
        request = EvalRequest.from_dict(settings)
        self.service.create_sampling_client_async.reset_mock()
        self.service.close.reset_mock()
        self.service.sampler.close.reset_mock()
        result = asyncio.run(evaluate_async(request))
        self.assertEqual(settings, previous)
        self.assertEqual(list(result.metrics), ["mmlu", "gsm8k"])
        self.assertEqual(result.output_dir, self.root / "python")
        self.assertEqual(requests(), expected["mmlu"] + expected["gsm8k"])
        self.service.create_sampling_client_async.assert_awaited_once_with(
            base_model="test", model_path="trio://sampler/test",
        )
        self.service.close.assert_awaited_once()
        self.service.sampler.close.assert_awaited_once()
        self.service.sampler.sample_async.reset_mock()

        config = self.root / "eval.yaml"
        config.write_text(yaml.safe_dump(self.settings("cli", "gsm8k", "mmlu")))
        status, _, error = invoke("eval", "--config", str(config))
        self.assertEqual(status, 0, error)
        self.assertEqual(requests(), expected["gsm8k"] + expected["mmlu"])
        for name in expected:
            single = self.root / name
            combined = self.root / "cli" / name
            self.assertEqual((single / "predictions.jsonl").read_text(),
                             (combined / "predictions.jsonl").read_text())
            self.assertEqual(self.read(single / "metrics.json"), result.metrics[name])
        self.assertEqual(self.read(self.root / "cli" / "metrics.json")["metrics"], result.metrics)
        self.assertEqual(result.metrics["mmlu"]["parse_failures"], 2)
        self.assertEqual(result.metrics["mmlu"]["subject_macro_accuracy"], 1 / 3)

    def test_print_config_and_invalid_requests_do_not_load_or_create_outputs(self):
        status, output, error = self.cli(
            "printed", "--benchmark", "gsm8k", "mmlu", "--benchmark", "gsm8k",
            "--max-examples", "2", "--print-config",
        )
        self.assertEqual(status, 0, error)
        config = yaml.safe_load(output)
        self.assertEqual(config["benchmark"], ["gsm8k", "mmlu"])
        self.assertEqual(config["evaluations"]["mmlu"]["dataset"]["sample"], 2)
        self.assertEqual(config["evaluations"]["mmlu"]["dataset"]["source"], "cais/mmlu")
        for flags, expected in (
            (("--benchmark", "unknown"), 2),
            (("--benchmark", "gsm8k", "webshop"), 1),
            (("--benchmark", "gsm8k", "mmlu", "--dataset-split", "test"), 1),
            (("--benchmark", "mmlu", "--reference-key", "answer"), 1),
            (("--benchmark", "gsm8k", "mmlu", "--dataset-provider", "modelscope"), 1),
        ):
            with self.subTest(flags=flags):
                self.assertEqual(self.cli("invalid", *flags)[0], expected)
        self.loader.assert_not_called()
        self.client.assert_not_called()
        self.assertEqual(list(self.root.iterdir()), [])

    def test_invalid_gold_and_label_isolation(self):
        self.data["cais/mmlu"][0]["answer"] = True
        self.assertEqual(self.cli("bad", "--benchmark", "mmlu", "gsm8k")[0], 1)
        self.client.assert_not_called()
        run = self.read(self.root / "bad" / "run.json")
        self.assertEqual(run["results"]["gsm8k"]["status"], "not_started")
        self.assertEqual(run["results"]["mmlu"]["status"], "failed")
        previous_tokens = None
        for label in (0, 1):
            self.data["cais/mmlu"][0]["answer"] = label
            result = evaluate(EvalRequest.from_dict(self.settings(f"label{label}", "mmlu")))
            tokens = self.service.sampler.sample_async.await_args_list[-2].kwargs["prompt"].to_ints()
            if previous_tokens is not None:
                self.assertEqual(tokens, previous_tokens)
            previous_tokens = tokens
            self.assertEqual(result.metrics["mmlu"]["subjects"]["subject_0"]["accuracy"], 1 / 3)
            path = result.output_dir / "predictions.jsonl"
            self.assertEqual(json.loads(path.read_text().splitlines()[0])["reference"], "AB"[label])

    def test_partial_results_and_cleanup_on_failure_and_cancellation(self):
        for failure, exit_code, state in (
            (RuntimeError("sampling failed"), 1, "failed"),
            (asyncio.CancelledError(), 130, "interrupted"),
        ):
            with self.subTest(state=state):
                self.service.sampler.sample_async.reset_mock()
                self.service.sampler.close.reset_mock()
                self.service.close.reset_mock()

                async def fail_on_fourth(**kwargs):
                    if self.service.sampler.sample_async.await_count == 4:
                        raise failure
                    return await self.sample(**kwargs)

                self.service.sampler.sample_async.side_effect = fail_on_fourth
                self.assertEqual(self.cli(
                    state, "--benchmark", "gsm8k", "mmlu", "--max-examples", "2",
                )[0], exit_code)
                root = self.root / state
                run = self.read(root / "run.json")
                self.assertEqual(run["status"], state)
                for artifact in root.rglob("run.json"):
                    self.assertNotIn("sampling failed", artifact.read_text())
                self.assertEqual(run["results"]["gsm8k"]["status"], "completed")
                self.assertEqual(run["results"]["mmlu"]["status"], state)
                self.assertEqual(
                    run["results"]["mmlu"]["error"],
                    "RuntimeError" if state == "failed" else "CancelledError",
                )
                self.assertEqual(run["results"]["mmlu"]["completed"], 1)
                self.assertTrue((root / "gsm8k" / "metrics.json").is_file())
                self.assertFalse((root / "mmlu" / "metrics.json").exists())
                self.assertFalse((root / "metrics.json").exists())
                self.service.sampler.close.assert_awaited_once()
                self.service.close.assert_awaited_once()

    def test_existing_directory_and_sync_api_inside_event_loop(self):
        (self.root / "occupied").mkdir()
        self.assertEqual(self.cli("occupied", "--benchmark", "gsm8k", "mmlu")[0], 1)
        self.loader.assert_not_called()
        self.client.assert_not_called()

        async def call():
            with self.assertRaisesRegex(RuntimeError, "evaluate_async"):
                evaluate(EvalRequest.from_dict(self.settings("nested", "mmlu")))

        asyncio.run(call())

    def test_suite_progress_metrics_and_omit_fields_match_disk(self):
        settings = self.settings("progress", "gsm8k", "mmlu")
        settings["omit_fields"] = [
            "accuracy", "input.answer", "scores.reference", "reference",
        ]
        progress_during_sampling = []

        async def inspect_progress(**kwargs):
            prompt = bytes(kwargs["prompt"].to_ints()).decode()
            run = self.read(self.root / "progress" / "run.json")
            progress_during_sampling.append((prompt, run["progress"].copy()))
            return await self.sample(**kwargs)

        self.service.sampler.sample_async.side_effect = inspect_progress
        result = evaluate(EvalRequest.from_dict(settings))
        root = self.read(self.root / "progress" / "run.json")
        self.assertEqual(root["progress"], {
            "completed_benchmarks": 2,
            "total_benchmarks": 2,
            "current_benchmark": None,
        })
        self.assertEqual(progress_during_sampling[0][1]["current_benchmark"], "gsm8k")
        self.assertEqual(progress_during_sampling[0][1]["completed_benchmarks"], 0)
        mmlu_progress = next(
            progress for prompt, progress in progress_during_sampling if "Choice" in prompt
        )
        self.assertEqual(mmlu_progress["current_benchmark"], "mmlu")
        self.assertEqual(mmlu_progress["completed_benchmarks"], 1)

        for name in ("gsm8k", "mmlu"):
            metrics = result.metrics[name]
            persisted = self.read(self.root / "progress" / name / "metrics.json")
            self.assertEqual(metrics, persisted)
            self.assertNotIn("accuracy", metrics)
        self.assertEqual(
            self.read(self.root / "progress" / "metrics.json")["metrics"],
            result.metrics,
        )
        for name in ("gsm8k", "mmlu"):
            records = [json.loads(line) for line in (
                self.root / "progress" / name / "predictions.jsonl"
            ).read_text().splitlines()]
            self.assertNotIn("answer", records[0]["input"])
            self.assertNotIn("reference", records[0])
            self.assertNotIn("reference", records[0]["scores"][0])
