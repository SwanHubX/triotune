"""Exercise standalone policy CLI configuration and runtime contracts."""

import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import yaml

from triotune.cli.main import main


def agent_workflow_factory(*, config, tokenizer):
    """Return a minimal workflow through the public CLI factory contract."""
    from triotune.agentrl import EpisodeScore, FunctionToolExecutor

    class Scorer:
        async def score(self, row, episode):
            return EpisodeScore(
                1.0,
                episode.status == "completed",
                components={"task_score": 1.0},
            )

    return config.build_workflow(
        tokenizer=tokenizer,
        tools=FunctionToolExecutor([]),
        scorer=Scorer(),
    )


def webshop_workflow_factory(*, config, tokenizer):
    """Attach a fixed environment identifier to the fake WebShop verifier."""
    workflow = agent_workflow_factory(config=config, tokenizer=tokenizer)
    workflow.runner.environment_version = "webshop-pinned-test"
    return workflow


def invoke(*args):
    stdout = io.StringIO()
    stderr = io.StringIO()
    with redirect_stdout(stdout), redirect_stderr(stderr):
        status = main(args)
    return status, stdout.getvalue(), stderr.getvalue()


class PolicyConfigTests(unittest.TestCase):
    def test_output_paths_in_print_config_are_absolute(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cases = (
                (("infer", "--prompt", "hi", "--output-dir", "relative-out"), "output_dir", str(Path.cwd() / "relative-out")),
                (("infer", "--prompt", "hi", "--output", "~/relative.jsonl"), "output", str(root / "relative.jsonl")),
                (("infer", "--prompt", "hi", "--output", "-"), "output", "-"),
                (("eval", "--benchmark", "gsm8k", "--output-dir", "relative-out"), "output_dir", str(Path.cwd() / "relative-out")),
                (("eval", "--benchmark", "gsm8k"), "output_dir", str(Path.cwd() / "output/eval")),
            )
            with patch.dict("os.environ", {"HOME": directory}), patch("pytrio.ServiceClient") as client:
                for args, key, expected in cases:
                    with self.subTest(args=args):
                        status, output, error = invoke(*args, "--base-model", "test", "--print-config")
                        self.assertEqual(status, 0, error)
                        self.assertEqual(yaml.safe_load(output)[key], expected)
                client.assert_not_called()
            self.assertFalse((root / "relative.jsonl").exists())

    def test_eval_suite_prints_absolute_output_paths(self):
        with patch("pytrio.ServiceClient") as client:
            status, output, error = invoke(
                "eval", "--base-model", "test", "--benchmark", "gsm8k", "mmlu",
                "--output-dir", "suite-output", "--print-config",
            )
        self.assertEqual(status, 0, error)
        config = yaml.safe_load(output)
        root = Path.cwd() / "suite-output"
        self.assertEqual(config["output_dir"], str(root))
        for name in ("gsm8k", "mmlu"):
            self.assertEqual(config["evaluations"][name]["output_dir"], str(root / name))
        self.assertFalse(root.exists())
        client.assert_not_called()

    def test_misspelled_resource_or_field_fails_before_service_creation(self):
        for args in (["infer", "--prompt", "hi"], ["eval", "--benchmark", "gsm8k"],
                     ["agent", "probe"]):
            for key in ("service_sesion.display_name", "service_session.dispay_name",
                        "training_run.descripton"):
                with self.subTest(args=args, key=key), patch("pytrio.ServiceClient") as service:
                    code, _, error = invoke(
                        *args, "--base-model", "model", "--print-config", "--set", f"pytrio.{key}=demo"
                    )
                    self.assertNotEqual(code, 0)
                    self.assertIn("pytrio." + key.split(".")[0], error)
                    service.assert_not_called()

    def test_help_separates_infer_and_eval(self):
        status, output, _ = invoke("--help")
        self.assertEqual(status, 0)
        for command in ("sft", "rl", "agent", "eval", "infer"):
            self.assertIn(command, output)
        self.assertNotIn("--evaluator", invoke("infer", "--help")[1])
        self.assertNotIn("--prompt", invoke("eval", "--help")[1])

    def test_debug_flag_preserves_root_and_sft_traceback_behavior(self):
        with patch("triotune.cli.main.build_parser", side_effect=RuntimeError("failure")):
            with self.assertRaisesRegex(RuntimeError, "failure"):
                main(("--debug", "sft"))

    def test_config_precedence_and_no_clients(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "run.yaml")
            path.write_text("model: {base_model: test}\nprompt: hi\nsampling: {seed: 3, top_p: 0.8}\n")
            with patch("pytrio.ServiceClient") as client:
                status, output, error = invoke(
                    "infer", "--config", str(path), "--set", "sampling.seed=4",
                    "--set", "sampling.seed=5", "--top-p", "0.7", "--print-config",
                )
            self.assertEqual(status, 0, error)
            client.assert_not_called()
            self.assertEqual(yaml.safe_load(output)["sampling"]["seed"], 5)
            self.assertEqual(yaml.safe_load(output)["sampling"]["top_p"], 0.7)

    def test_model_name_and_agent_evaluation_values_map_to_sampling(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory, "tasks.jsonl")
            source.write_text('{"task_id":"one","messages":[{"role":"user","content":"hi"}]}\n')
            path = Path(directory, "run.yaml")
            path.write_text(
                "model: {name: base}\n"
                "task_type: agent\n"
                "workflow: {factory: test_policy_cli:agent_workflow_factory}\n"
                f"dataset: {{source: {source}, split: test}}\n"
                "agent:\n"
                "  evaluation: {temperature: 0.4, top_p: 0.7, seed: 12, num_generations: 2}\n"
            )
            with patch("pytrio.ServiceClient") as client:
                status, output, error = invoke(
                    "infer",
                    "--config",
                    str(path),
                    "--episodes-per-task",
                    "3",
                    "--temperature",
                    "0.2",
                    "--set",
                    "model.name=override",
                    "--base-model",
                    "cli-model",
                    "--print-config",
                )
            self.assertEqual(status, 0, error)
            config = yaml.safe_load(output)
            self.assertEqual(config["model"]["base_model"], "cli-model")
            self.assertEqual(config["sampling"]["temperature"], 0.2)
            self.assertEqual(config["sampling"]["top_p"], 0.7)
            self.assertEqual(config["sampling"]["seed"], 12)
            self.assertEqual(config["episodes_per_task"], 3)
            self.assertEqual(config["agent"]["evaluation"]["num_generations"], 3)
            client.assert_not_called()

    def test_yaml_single_dataset_info_path_is_normalized(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "run.yaml")
            registry = Path(directory, "registry.json")
            registry.write_text("[]", encoding="utf-8")
            path.write_text(
                "model: {base_model: base}\n"
                "prompt: hello\n"
                "dataset_info: registry.json\n",
                encoding="utf-8",
            )
            with patch("pytrio.ServiceClient") as client:
                status, output, error = invoke(
                    "infer", "--config", str(path), "--print-config"
                )
            self.assertEqual(status, 0, error)
            self.assertEqual(
                yaml.safe_load(output)["dataset_info"], [str(registry)]
            )
            client.assert_not_called()

    def test_gsm8k_test_split_and_resume_rejection(self):
        status, output, error = invoke(
            "eval", "--base-model", "test", "--benchmark", "gsm8k", "--print-config"
        )
        self.assertEqual(status, 0, error)
        self.assertEqual(yaml.safe_load(output)["dataset"]["split"], "test")
        for args in (
            ("--checkpoint", "state.json"),
            ("--set", "resume_from=state.json"),
            ("--set", "checkpoint.resume_from=state.json"),
        ):
            status, _, error = invoke("infer", "--base-model", "test", "--prompt", "hi", *args)
            self.assertEqual(status, 1)
            self.assertIn("training", error.lower())

    def test_gsm8k_print_config_preserves_source_and_sample_precedence(self):
        with patch("pytrio.ServiceClient") as client:
            status, output, error = invoke(
                "eval", "--base-model", "test", "--benchmark", "gsm8k",
                "--benchmark", "gsm8k", "--set", "dataset.sample=3",
                "--max-examples", "4", "--print-config",
            )
        self.assertEqual(status, 0, error)
        config = yaml.safe_load(output)
        self.assertEqual(config["benchmark"], "gsm8k")
        self.assertEqual(config["dataset"]["source"], "openai/gsm8k")
        self.assertEqual(config["dataset"]["subset"], "main")
        self.assertEqual(config["dataset"]["format"], "response")
        self.assertEqual(config["dataset"]["sample"], 4)
        self.assertEqual(config["evaluation"]["reference_key"], "response")
        client.assert_not_called()

        for flag, value in (("--temperature", "0"), ("--dataset-split", "train")):
            with self.subTest(flag=flag):
                status, _, _ = invoke(
                    "eval", "--base-model", "test", "--benchmark", "gsm8k",
                    flag, value, "--print-config",
                )
                self.assertEqual(status, 1)


class ProbeConfigTests(unittest.TestCase):
    def test_probe_config_and_tokenizer_only(self):
        with (
            patch("triotune.cli.probe._tokenizer_check", return_value={"ok": True}) as tokenizer,
            patch("triotune.cli.probe.build_workflow") as workflow,
            patch("pytrio.ServiceClient") as client,
        ):
            args = ("agent", "probe", "--base-model", "test")
            code, output, error = invoke(*args, "--print-config")
            self.assertEqual(code, 0, error)
            self.assertFalse(yaml.safe_load(output)["live"])
            tokenizer.assert_not_called()
            code, output, error = invoke(*args)
            self.assertEqual(code, 0, error)
            self.assertIn('"ok": true', output)
            tokenizer.assert_called_once()
            workflow.assert_not_called()
            client.assert_not_called()

    def test_probe_renderer_overrides_settings_offline_and_live(self):
        args = ("agent", "probe", "--base-model", "test", "--print-config")
        for extra in ((), ("--live", "true", "--dataset", "demo/tasks", "--workflow", "demo:workflow")):
            status, output, error = invoke(
                *args, *extra, "--set", "agent.renderer=token_append", "--renderer", "chat_template",
            )
            self.assertEqual(status, 0, error)
            self.assertEqual(yaml.safe_load(output)["agent"]["renderer"], "chat_template")
        self.assertEqual(invoke(*args, "--renderer", "invalid")[0], 2)

    def test_live_probe_requires_tasks_and_caps_limit(self):
        for args in (("--live", "true"), ("--live", "true", "--limit", "11")):
            code, _, error = invoke("agent", "probe", "--base-model", "test", *args)
            self.assertEqual(code, 1)
            self.assertTrue("requires --dataset" in error or "at most" in error)

    def test_live_probe_collects_dataset_tasks_with_each_renderer(self):
        import json
        from agent_test_support import AgentTokenizer
        from test_policy_runtime import Service

        tokenizer = AgentTokenizer()
        tokenizer.eos_token_id = 1
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory, "tasks.jsonl")
            source.write_text('{"task_id":"task-1","messages":[{"role":"user","content":"do work"}]}\n')
            for renderer in ("token_append", "chat_template"):
                service = Service()
                service.sampler.get_tokenizer = lambda: tokenizer
                sequence = service.sampler.sample_async.return_value.sequences[0]
                sequence.tokens = tokenizer.encode('{"final":"42"}')
                sequence.logprobs = [-0.1] * len(sequence.tokens)
                with self.subTest(renderer=renderer), patch("pytrio.ServiceClient", return_value=service):
                    status, output, error = invoke(
                        "agent", "probe", "--base-model", "base", "--live", "true",
                        "--workflow", "test_policy_cli:agent_workflow_factory",
                        "--dataset", str(source), "--renderer", renderer,
                    )
                    self.assertEqual(status, 0, error)
                    report = json.loads(output)
                    self.assertEqual(report["failures"], 0)
                    self.assertEqual(report["episodes"][0]["task_id"], "task-1")
                    self.assertEqual(report["episodes"][0]["status"], "completed")


class _Tokenizer:
    name_or_path = "fake"

    def encode(self, text, **kwargs):
        return list(text.encode("utf-8"))

    def decode(self, tokens, **kwargs):
        return "".join(chr(token) for token in tokens)

    def apply_chat_template(self, messages, *, tokenize, **kwargs):
        text = " ".join(message["content"] for message in messages)
        return self.encode(text) if tokenize else text


class TextInferTests(unittest.TestCase):
    def test_single_prompt_and_batch_stable_order(self):
        import json
        from test_policy_runtime import Service

        service = Service()
        service.sampler.get_tokenizer = _Tokenizer
        with patch("pytrio.ServiceClient", return_value=service) as factory:
            code, output, error = invoke(
                "infer", "--base-model", "base", "--prompt", "hello",
                "--set", "pytrio.service_session.display_name=overridden",
                "--service-session-display-name", "Test inference",
                "--set", "pytrio.training_run.description=ignored",
            )
        factory.assert_called_once_with(display_name="Test inference")
        self.assertEqual(code, 0, error)
        self.assertEqual(json.loads(output)["generations"][0]["text"], "answer")
        self.assertEqual(json.loads(error)["status"], "completed")
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory, "input.jsonl")
            original = (
                '{"id":"first","query":"one","metadata":{"api_key":"private"}}\n'
                '{"messages":[{"role":"user","content":"two"}]}\n'
            )
            source.write_text(original)
            output_dir = Path(directory, "run")
            with patch("pytrio.ServiceClient", return_value=service):
                code, _, error = invoke(
                    "infer", "--base-model", "base", "--dataset", str(source),
                    "--seed", "5", "--output-dir", str(output_dir),
                )
            self.assertEqual(code, 0, error)
            records = [json.loads(line) for line in (output_dir / "predictions.jsonl").read_text().splitlines()]
            self.assertEqual([r["id"] for r in records], ["first", f"{source}:train:1"])
            self.assertEqual([r["sampling"]["seed"] for r in records], [5, 6])
            self.assertNotIn("private", (output_dir / "predictions.jsonl").read_text())
            self.assertEqual(source.read_text(), original)
            self.assertFalse((output_dir / "metrics.json").exists())

    def test_validation_and_destination_conflict_precede_sampler(self):
        with tempfile.TemporaryDirectory() as directory, patch("pytrio.ServiceClient") as service:
            source = Path(directory, "input.jsonl")
            for content, expected in (
                ('{"label":"x"}\n', "prompt"),
                ('{"messages":[{"role":"user","content":7}]}\n', "messages"),
                ('{"id":"a","prompt":"x"}\n{"id":"a","prompt":"y"}\n', "duplicate"),
                ("", "at least one"),
            ):
                with self.subTest(expected=expected):
                    source.write_text(content)
                    status, _, error = invoke("infer", "--base-model", "base", "--dataset", str(source))
                    self.assertEqual(status, 1, error)
                    self.assertIn(expected, error)
            source.write_text('{"prompt":"hi"}\n')
            status, _, error = invoke(
                "infer", "--base-model", "base", "--dataset", str(source), "--output", str(source),
            )
            self.assertEqual(status, 1)
            self.assertIn("exist", error)
            self.assertEqual(source.read_text(), '{"prompt":"hi"}\n')
            service.assert_not_called()

    def test_sampling_failure_and_interruption_keep_partial_records(self):
        import json
        from test_policy_runtime import Service

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory, "input.jsonl")
            source.write_text('{"prompt":"one"}\n{"prompt":"two"}\n')
            service = Service()
            service.sampler.get_tokenizer = _Tokenizer
            sample = service.sampler.sample_async.return_value
            service.sampler.sample_async.side_effect = [sample, RuntimeError("sample failed")]
            output_dir = Path(directory, "run")
            with patch("pytrio.ServiceClient", return_value=service):
                code, _, error = invoke(
                    "infer", "--base-model", "base", "--dataset", str(source),
                    "--output-dir", str(output_dir),
                )
            self.assertEqual(code, 1, error)
            self.assertEqual(len((output_dir / "predictions.jsonl").read_text().splitlines()), 1)
            summary = json.loads((output_dir / "run.json").read_text())
            self.assertEqual(summary["status"], "failed")
            self.assertEqual(summary["completed"], 1)
            self.assertIn("row 1", summary["failed_at"])
            service.close.assert_awaited_once()
            service.sampler.close.assert_awaited_once()

    def test_interruption_preserves_partial_output_and_terminal_state(self):
        import asyncio
        import json
        from triotune.utils.cli import policy_run

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory, "input.jsonl")
            source.write_text('{"prompt":"one"}\n')
            output_dir = Path(directory, "run")
            with patch.object(
                policy_run,
                "_execute",
                side_effect=asyncio.CancelledError(),
            ):
                status, _, error = invoke(
                    "infer", "--base-model", "base", "--dataset", str(source),
                    "--output-dir", str(output_dir),
                )
            self.assertEqual(status, 130, error)
            summary = json.loads((output_dir / "run.json").read_text())
            self.assertEqual(summary["status"], "interrupted")
            self.assertEqual(summary["completed"], 0)


class TextEvalTests(unittest.TestCase):
    def test_exact_match_eval_writes_predictions_and_metrics(self):
        import json
        from types import SimpleNamespace
        from test_policy_cli import _Tokenizer
        from test_policy_runtime import Service

        service = Service()
        service.sampler.get_tokenizer = _Tokenizer
        service.sampler.sample_async.return_value = SimpleNamespace(
            sequences=[
                SimpleNamespace(text="42", tokens=[52, 50], stop_reason="stop")
            ],
            input_tokens=2,
            output_tokens=2,
        )
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory, "eval.jsonl")
            source.write_text(
                '{"id":"one","prompt":"answer","reference":"42"}\n'
                '{"id":"two","messages":[{"role":"user","content":"answer"}],"reference":"0"}\n'
            )
            output_dir = Path(directory, "run")
            with (
                patch("pytrio.ServiceClient", return_value=service) as factory,
                patch("triotune.cli.agent.PPOTrainer") as ppo_trainer,
                patch("triotune.cli.agent.OPDTrainer") as opd_trainer,
            ):
                status, _, error = invoke(
                    "eval", "--service-session-description", "Test evaluation",
                    "--base-model",
                    "base",
                    "--dataset",
                    str(source),
                    "--dataset-split",
                    "test",
                    "--reference-key",
                    "reference",
                    "--output-dir",
                    str(output_dir),
                )
            self.assertEqual(status, 0, error)
            factory.assert_called_once_with(description="Test evaluation")
            predictions = [
                json.loads(line)
                for line in (output_dir / "predictions.jsonl").read_text().splitlines()
            ]
            self.assertEqual([item["id"] for item in predictions], ["one", "two"])
            self.assertEqual([item["scores"][0]["exact_match"] for item in predictions], [True, False])
            metrics = json.loads((output_dir / "metrics.json").read_text())
            self.assertEqual(metrics["accuracy"], 0.5)
            self.assertEqual(metrics["samples"], 2)
            run = json.loads((output_dir / "run.json").read_text())
            self.assertEqual(run["status"], "completed")
            self.assertEqual(run["completed"], 2)
            self.assertEqual(run["evaluator"]["version"], "exact_match_v1")

    def test_eval_reference_is_validated_before_client_creation(self):
        with tempfile.TemporaryDirectory() as directory, patch("pytrio.ServiceClient") as service:
            source = Path(directory, "eval.jsonl")
            source.write_text('{"prompt":"question"}\n')
            status, _, error = invoke(
                "eval",
                "--base-model",
                "base",
                "--dataset",
                str(source),
                "--dataset-split",
                "test",
                "--reference-key",
                "answer",
                "--output-dir",
                str(Path(directory, "run")),
            )
            self.assertEqual(status, 1)
            self.assertIn("answer", error)
            service.assert_not_called()


class AgentInferTests(unittest.TestCase):
    def test_agent_infer_serializes_episode_without_score_or_trajectory(self):
        import json
        from test_policy_runtime import Service

        service = Service()
        service.sampler.get_tokenizer = _Tokenizer
        response = b'{"final":"42"}'
        service.sampler.sample_async.return_value.sequences[0].tokens = list(response)
        service.sampler.sample_async.return_value.sequences[0].logprobs = [-0.1] * len(response)
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory, "tasks.jsonl")
            source.write_text(
                '{"task_id":"task-1","messages":[{"role":"user","content":"do work"}]}\n'
            )
            output_dir = Path(directory, "agent-run")
            with (
                patch("pytrio.ServiceClient", return_value=service),
                patch("triotune.cli.agent.PPOTrainer") as ppo_trainer,
                patch("triotune.cli.agent.OPDTrainer") as opd_trainer,
            ):
                status, _, error = invoke(
                    "infer",
                    "--task-type",
                    "agent",
                    "--workflow",
                    "test_policy_cli:agent_workflow_factory",
                    "--base-model",
                    "base",
                    "--dataset",
                    str(source),
                    "--output-dir",
                    str(output_dir),
                )
            self.assertEqual(status, 0, error)
            records = [
                json.loads(line)
                for line in (output_dir / "predictions.jsonl").read_text().splitlines()
            ]
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["task_id"], "task-1")
            self.assertIsNone(records[0]["episode"]["score"])
            self.assertEqual(records[0]["episode"]["status"], "completed")
            self.assertFalse((output_dir / "metrics.json").exists())
            self.assertEqual(json.loads((output_dir / "run.json").read_text())["status"], "completed")
            service.close.assert_awaited_once()
            service.sampler.close.assert_awaited_once()
            ppo_trainer.assert_not_called()
            opd_trainer.assert_not_called()

    def test_agent_eval_writes_episode_metrics_without_updates(self):
        import json
        from test_policy_runtime import Service

        service = Service()
        service.sampler.get_tokenizer = _Tokenizer
        response = b'{"final":"42"}'
        service.sampler.sample_async.return_value.sequences[0].tokens = list(response)
        service.sampler.sample_async.return_value.sequences[0].logprobs = [-0.1] * len(response)
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory, "tasks.jsonl")
            source.write_text(
                '{"task_id":"task-1","messages":[{"role":"user","content":"do work"}]}\n'
            )
            output_dir = Path(directory, "agent-eval")
            with (
                patch("pytrio.ServiceClient", return_value=service),
                patch("triotune.cli.agent.PPOTrainer") as ppo_trainer,
                patch("triotune.cli.agent.OPDTrainer") as opd_trainer,
            ):
                status, _, error = invoke(
                    "eval",
                    "--task-type",
                    "agent",
                    "--workflow",
                    "test_policy_cli:agent_workflow_factory",
                    "--base-model",
                    "base",
                    "--dataset",
                    str(source),
                    "--dataset-split",
                    "test",
                    "--output-dir",
                    str(output_dir),
                )
            self.assertEqual(status, 0, error)
            record = json.loads((output_dir / "predictions.jsonl").read_text())
            self.assertEqual(record["task_id"], "task-1")
            self.assertTrue(record["episode"]["score"]["success"])
            metrics = json.loads((output_dir / "metrics.json").read_text())
            self.assertEqual(metrics["eval/agent/pass@1"], 1.0)
            self.assertEqual(metrics["eval/agent/pass@1_tasks"], 1.0)
            self.assertEqual(json.loads((output_dir / "run.json").read_text())["status"], "completed")
            service.close.assert_awaited_once()
            service.sampler.close.assert_awaited_once()
            ppo_trainer.assert_not_called()
            opd_trainer.assert_not_called()

    def test_agent_system_failures_are_reflected_in_terminal_status(self):
        import json
        from test_policy_runtime import Service

        service = Service()
        service.sampler.get_tokenizer = _Tokenizer
        service.sampler.sample_async.side_effect = ConnectionError("sampler offline")
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory, "tasks.jsonl")
            source.write_text(
                '{"task_id":"task-1","messages":[{"role":"user","content":"do work"}]}\n'
            )
            output_dir = Path(directory, "agent-failed")
            with patch("pytrio.ServiceClient", return_value=service):
                status, _, error = invoke(
                    "eval", "--task-type", "agent",
                    "--workflow", "test_policy_cli:agent_workflow_factory",
                    "--base-model", "base", "--dataset", str(source),
                    "--dataset-split", "test", "--output-dir", str(output_dir),
                )
            self.assertEqual(status, 1, error)
            record = json.loads((output_dir / "predictions.jsonl").read_text())
            self.assertEqual(record["status"], "sampling_failure")
            run = json.loads((output_dir / "run.json").read_text())
            self.assertEqual(run["status"], "completed_with_errors")
            self.assertEqual(run["failed"], 1)
            metrics = json.loads((output_dir / "metrics.json").read_text())
            self.assertEqual(metrics["status"], "completed_with_errors")
            self.assertEqual(metrics["eval/agent/system_failure_rate"], 1.0)
            service.close.assert_awaited_once()
            service.sampler.close.assert_awaited_once()

    def test_webshop_benchmark_checks_rows_and_official_score_component(self):
        import json
        from test_policy_runtime import Service

        service = Service()
        service.sampler.get_tokenizer = _Tokenizer
        response = b'{"final":"42"}'
        service.sampler.sample_async.return_value.sequences[0].tokens = list(response)
        service.sampler.sample_async.return_value.sequences[0].logprobs = [-0.1] * len(response)
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory, "webshop.jsonl")
            source.write_text(
                '{"task_id":"webshop-eval-500","goal_index":500,'
                '"messages":[{"role":"user","content":"buy item"}]}\n'
            )
            output_dir = Path(directory, "webshop-eval")
            with patch("pytrio.ServiceClient", return_value=service):
                status, _, error = invoke(
                    "eval", "--task-type", "agent", "--benchmark", "webshop",
                    "--workflow", "test_policy_cli:webshop_workflow_factory",
                    "--base-model", "base", "--dataset", str(source),
                    "--dataset-split", "eval", "--output-dir", str(output_dir),
                )
            self.assertEqual(status, 0, error)
            prediction = json.loads((output_dir / "predictions.jsonl").read_text())
            self.assertEqual(prediction["task_id"], "webshop-eval-500")
            metrics = json.loads((output_dir / "metrics.json").read_text())
            self.assertEqual(metrics["eval/webshop/task_score_mean"], 1.0)
            self.assertEqual(metrics["eval/webshop/task_success_rate"], 1.0)
            self.assertEqual(metrics["eval/webshop/environment_version"], "webshop-pinned-test")
            self.assertEqual(metrics["eval/agent/pass@1"], 1.0)
            service.close.assert_awaited_once()
            service.sampler.close.assert_awaited_once()

    def test_webshop_requires_official_eval_split_and_task_goal(self):
        with tempfile.TemporaryDirectory() as directory, patch("pytrio.ServiceClient") as service:
            source = Path(directory, "webshop.jsonl")
            source.write_text('{"task_id":"task","messages":[{"role":"user","content":"buy"}]}\n')
            status, _, error = invoke(
                "eval", "--task-type", "agent", "--benchmark", "webshop",
                "--workflow", "test_policy_cli:webshop_workflow_factory",
                "--base-model", "base", "--dataset", str(source),
                "--dataset-split", "test", "--print-config",
            )
            self.assertEqual(status, 1)
            self.assertIn("official eval split", error)
            status, _, error = invoke(
                "eval", "--task-type", "agent", "--benchmark", "webshop",
                "--workflow", "test_policy_cli:webshop_workflow_factory",
                "--base-model", "base", "--dataset", str(source),
                "--dataset-split", "eval", "--output-dir", str(Path(directory, "run")),
            )
            self.assertEqual(status, 1)
            self.assertIn("goal_index", error)
            service.assert_not_called()

    def test_webshop_rejects_rows_outside_official_eval_goal_range(self):
        with tempfile.TemporaryDirectory() as directory, patch("pytrio.ServiceClient") as service:
            source = Path(directory, "webshop.jsonl")
            source.write_text(
                '{"task_id":"train-goal","goal_index":1500,'
                '"messages":[{"role":"user","content":"buy"}]}\n'
            )
            status, _, error = invoke(
                "eval", "--task-type", "agent", "--benchmark", "webshop",
                "--workflow", "test_policy_cli:webshop_workflow_factory",
                "--base-model", "base", "--dataset", str(source),
                "--dataset-split", "eval", "--output-dir", str(Path(directory, "run")),
            )
            self.assertEqual(status, 1)
            self.assertIn("[500, 1500)", error)
            service.assert_not_called()
