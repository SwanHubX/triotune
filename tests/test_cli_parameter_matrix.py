"""Exercise every public CLI option through its configuration boundary."""

import argparse
import contextlib
import io
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import yaml

from triotune.api import CheckpointConfig, DPOConfig, OPDConfig, OPSDConfig, PPOConfig, SFTConfig
from triotune.agentrl import AgentConfig
from triotune.cli.agent import OPTIONS as AGENT_OPTIONS
from triotune.cli.config import PYTRIO_OPTION_ROUTES, build_sft_config, render_config
from triotune.cli.eval import EvalConfig, _OPTIONS as EVAL_OPTIONS
from triotune.utils.cli.eval_config import resolve_evaluation
from triotune.cli.infer import InferConfig, _OPTIONS as INFER_OPTIONS
from triotune.cli.main import build_parser
from triotune.cli.probe import ProbeConfig, _resolve as resolve_probe_settings
from triotune.cli.rl import resolve_settings
from triotune.utils.cli.policy_config import load_policy_settings, resolve_policy_fields


SAMPLER_URI = "trio://run/sampler_weights/sft-sampler-step-00000020"
WORKFLOW = "tests.test_policy_cli:agent_workflow_factory"


def _subparser(parser, path):
    for name in path:
        subparsers = next(
            action
            for action in parser._actions
            if isinstance(action, argparse._SubParsersAction)
        )
        parser = subparsers.choices[name]
    return parser


def _sample_value(action, *, algorithm=None):
    destination = action.dest
    if isinstance(
        action,
        (
            argparse.BooleanOptionalAction,
            argparse._StoreTrueAction,
            argparse._StoreFalseAction,
        ),
    ):
        return None
    if destination == "weights_from":
        return SAMPLER_URI
    if destination == "resume_from":
        kind = "dpo" if algorithm == "dpo" else "opd" if algorithm == "opd" else "ppo"
        if algorithm is None:
            kind = "sft"
        return f"trio://run/weights/{kind}-step-00000002"
    if destination == "config":
        return "CONFIG"
    if destination == "set":
        return "training.max_steps=2"
    if destination == "report_to":
        return "none"
    if destination == "dataset_columns":
        return '{"source":"prompt"}'
    if destination == "dataset_strict" or destination.endswith("_shuffle") or destination in {
        "completion_only_loss",
        "assistant_only_loss",
        "add_eos_token",
        "eval_before_train",
        "eval_after_train",
        "record_histograms",
        "trust_remote_code",
    }:
        return "true"
    if destination == "max_length":
        return "16"
    if destination == "epochs":
        return "2"
    if destination == "num_generations":
        return "2"
    if destination == "max_tokens":
        return "4096"
    if destination == "max_examples":
        return "2"
    if destination == "checkpoint":
        return "trio://sampler/example"
    if destination == "workflow":
        return WORKFLOW
    if destination == "loss_type":
        return "importance_sampling"
    if destination == "dataset_provider":
        return "huggingface"
    if destination == "evaluator":
        return "exact_match"
    if destination == "evaluator_config":
        return "{}"
    if algorithm in PPOConfig.ALGORITHMS and destination in {"temperature", "top_p"}:
        return "1.0"
    if destination == "temperature" or destination in {
        "top_p",
        "sampling_timeout",
        "tool_timeout",
        "episode_timeout",
        "learning_rate",
        "adam_eps",
        "grad_clip_norm",
        "weight_decay",
        "eps_clip",
        "kl_coef",
    }:
        return "0.5"
    if action.choices:
        return str(next(iter(action.choices)))
    if action.type is int:
        return "2"
    if action.type is float:
        return "0.5"
    converter = getattr(action.type, "__name__", "")
    if converter == "_boolean":
        return "true"
    if converter == "_json_mapping" or converter == "safe_load":
        return "{}"
    if converter == "_report_target":
        return "none"
    if converter == "Path":
        return "/tmp/triotune-parameter-matrix"
    return "value"


def _sft_args(option, destination, value):
    legacy_dests = {
        "dataset",
        "dataset_split",
        "dataset_max_examples",
        "dataset_shuffle",
        "eval_dataset",
        "eval_dataset_split",
        "eval_max_examples",
    }
    args = ["sft", "--base-model", "model"]
    if destination in {"eval_dataset", "eval_dataset_split", "eval_max_examples"}:
        args.extend(["--dataset", "train.jsonl", "--eval-dataset", "valid.jsonl"])
    elif destination in legacy_dests:
        args.extend(["--dataset", "train.jsonl"])
    elif option == "--split-dataset-ratio":
        args.extend(["--train-dataset", "train.jsonl"])
    elif option != "--config":
        args.extend(["--train-dataset", "train.jsonl", "--valid-dataset", "valid.jsonl"])
    args.append(option)
    if value is not None:
        args.append(value)
    return args


def _trainer_args(path, algorithm, option, value):
    args = [
        *path,
        "--algorithm",
        algorithm,
        "--base-model",
        "model",
        "--train-dataset",
        "train.jsonl",
    ]
    if path[0] == "agent":
        args.extend(["--workflow", WORKFLOW])
    if algorithm == "opd":
        args.extend(["--teacher-model", "teacher"])
    if option in {"--valid-dataset-split", "--valid-shuffle"}:
        args.extend(["--valid-dataset", "valid.jsonl"])
    args.append(option)
    if value is not None:
        args.append(value)
    return args


class CLIParameterMatrixTests(unittest.TestCase):
    def test_sampler_default_is_enabled_for_every_cli_algorithm(self):
        commands = [(('sft',), None)]
        commands.extend(
            (('rl', 'train'), name)
            for name in (*PPOConfig.ALGORITHMS, 'dpo', 'opd')
        )
        commands.extend(
            (('agent', 'train'), name)
            for name in (*PPOConfig.ALGORITHMS, 'opd')
        )
        for path, algorithm in commands:
            flags = [*path, '--base-model', 'model']
            if algorithm is not None:
                flags += ['--algorithm', algorithm]
            if algorithm == 'opd':
                flags += ['--teacher-model', 'teacher']
            if path[0] == 'agent':
                flags += ['--workflow', WORKFLOW]
            parser = build_parser(algorithm or 'grpo')
            namespace = parser.parse_args(flags)
            if path == ('sft',):
                config = build_sft_config(namespace)
            else:
                config = resolve_settings(
                    namespace,
                    agent=path[0] == 'agent',
                    options=AGENT_OPTIONS if path[0] == 'agent' else None,
                )[0]
            with self.subTest(path=path, algorithm=algorithm):
                self.assertTrue(config.checkpoint.sampler.enabled)
                self.assertEqual(config.checkpoint.sampler.save_every, 0)

    def test_file_labels_are_optional_and_dedicated_flags_win_over_flat_aliases(self):
        parser = build_parser()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            for command in (["sft"], ["rl", "train"], ["agent", "train"]):
                def resolve(*flags):
                    ns = parser.parse_args([*command, "--base-model", "model", *flags])
                    if command == ["sft"]:
                        return build_sft_config(ns)
                    return resolve_settings(ns, agent=command[0] == "agent")[0]

                with self.subTest(command=command):
                    values = {"training_run_display_name": "file",
                              "pytrio": {"training_run": {"description": "kept"}}}
                    path.write_text(yaml.safe_dump({"trainer": values} if command[0] == "agent" else values))
                    args = ["--config", str(path)]
                    self.assertEqual(resolve(*args).training_run_display_name, "file")
                    if command != ["sft"]:
                        args += ["--set", "training_run_display_name=alias"]
                        self.assertEqual(resolve(*args).training_run_display_name, "alias")
                    flags = ["--training-run-display-name", "SFT demo"]
                    self.assertEqual(resolve(*flags).training_run_display_name, "SFT demo")
                    self.assertEqual(resolve(*args, *flags).pytrio.training_run.metadata_kwargs(),
                                     {"display_name": "SFT demo", "description": "kept"})
                    path.write_text("training_run_display_name: flat\npytrio: {training_run: {display_name: nested}}\n")
                    with self.assertRaisesRegex(ValueError, "training_run_display_name"):
                        resolve(*args)

    def test_every_sft_option_builds_a_typed_configuration(self):
        parser = build_parser()
        option_parser = _subparser(parser, ("sft",))
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "config.yaml"
            config_path.write_text("checkpoint: {}\n", encoding="utf-8")
            for action in option_parser._actions:
                for option in action.option_strings:
                    if option in ("-h", "--help"):
                        continue
                    with self.subTest(option=option):
                        value = _sample_value(action)
                        if action.dest == "config":
                            value = str(config_path)
                        args = _sft_args(option, action.dest, value)
                        if action.dest == "config":
                            args.extend(["--train-dataset", "train.jsonl"])
                        with contextlib.redirect_stderr(io.StringIO()):
                            namespace = parser.parse_args(args)
                        config = build_sft_config(namespace)
                        self.assertIsInstance(config, SFTConfig)
                        if action.dest in PYTRIO_OPTION_ROUTES:
                            _, resource, key = PYTRIO_OPTION_ROUTES[action.dest]
                            self.assertEqual(getattr(config.pytrio, resource).metadata_kwargs(), {key: value})
                        elif action.dest in {"display_name", "description"}:
                            self.assertEqual(config.checkpoint.metadata_kwargs(), {action.dest: value})

    def test_every_rl_and_agent_train_option_builds_typed_configs(self):
        algorithms = (*PPOConfig.ALGORITHMS, "dpo", "opd", "opsd")
        for path, selected in (
            (("rl", "train"), algorithms),
            (("agent", "train"), (*PPOConfig.ALGORITHMS, "opd")),
        ):
            for algorithm in selected:
                parser = build_parser(algorithm)
                option_parser = _subparser(parser, path)
                for action in option_parser._actions:
                    for option in action.option_strings:
                        if option in ("-h", "--help"):
                            continue
                        with self.subTest(command=path, algorithm=algorithm, option=option):
                            value = _sample_value(action, algorithm=algorithm)
                            if action.dest == "set":
                                value = "training.max_steps=2"
                            if action.dest == "config":
                                value = "tests/configs/checkpoint.yaml"
                            args = _trainer_args(path, algorithm, option, value)
                            with contextlib.redirect_stderr(io.StringIO()):
                                namespace = parser.parse_args(args)
                                config, *_ = resolve_settings(
                                    namespace,
                                    agent=path[0] == "agent",
                                    options=AGENT_OPTIONS if path[0] == "agent" else None,
                                )
                            self.assertIsInstance(
                                config,
                                DPOConfig
                                if namespace.algorithm == "dpo"
                                else OPSDConfig
                                if namespace.algorithm == "opsd"
                                else OPDConfig
                                if namespace.algorithm == "opd"
                                else PPOConfig,
                            )
                            if action.dest in PYTRIO_OPTION_ROUTES:
                                _, resource, key = PYTRIO_OPTION_ROUTES[action.dest]
                                self.assertEqual(getattr(config.pytrio, resource).metadata_kwargs(), {key: value})
                            elif action.dest in {"display_name", "description"}:
                                self.assertEqual(config.checkpoint.metadata_kwargs(), {action.dest: value})
                            elif action.dest == "sampler_enabled":
                                self.assertTrue(config.checkpoint.sampler.enabled)
                            elif action.dest == "sampler_save_steps":
                                self.assertEqual(config.checkpoint.sampler.save_every, int(value))

    def test_pytrio_options_and_precedence(self):
        parser = build_parser()
        resources = ("service_session", "training_run", "train_checkpoint", "sampler_weights")
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / "config.yaml"
            file.write_text(yaml.safe_dump({"pytrio": {
                key: {"display_name": "YAML", "description": "note"} for key in resources
            }}))
            for path in (("sft",), ("rl", "train"), ("agent", "train")):
                help_text = _subparser(parser, path).format_help()

                def resolve(*flags):
                    ns = parser.parse_args([*path, "--base-model", "model", "--print-config", *flags])
                    if path == ("sft",):
                        return build_sft_config(ns)
                    agent = path[0] == "agent"
                    return resolve_settings(ns, agent=agent, options=AGENT_OPTIONS if agent else None)[0]

                self.assertNotIn("pytrio", yaml.safe_load(render_config(resolve())))
                for resource in resources:
                    for key in ("display_name", "description"):
                        flag = "--" + f"{resource}_{key}".replace("_", "-")
                        with self.subTest(path=path, flag=flag):
                            self.assertIn(flag + " TEXT", help_text)
                            with self.assertRaisesRegex(ValueError, "non-empty"):
                                resolve(flag, "  ")
                            args = ["--config", str(file)]
                            if path != ("sft",):
                                args += ["--set", f"pytrio.{resource}.{key}=override"]
                                self.assertEqual(getattr(getattr(resolve(*args).pytrio, resource), key), "override")
                            text = "中文 名称 {step:08d}" if resource in resources[2:] else "中文 名称"
                            legacy = ["--" + key.replace("_", "-"), "legacy"]
                            explicit = [flag, "first", flag, text]
                            for options in (legacy + explicit, explicit + legacy):
                                config = resolve(*args, *options)
                                preview = yaml.safe_load(render_config(config))
                                self.assertEqual(preview["pytrio"][resource][key], text)
                                self.assertTrue(config.checkpoint.sampler.enabled)
                                if resource == "service_session":
                                    self.assertEqual(config.session_kwargs()[key], text)

    def test_training_metadata_defaults_and_overrides(self):
        parser = build_parser()
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "config.yaml"
            config_path.write_text(
                "model: {name: model}\n"
                "checkpoint: {display_name: YAML name, description: null}\n",
                encoding="utf-8",
            )
            for path in (("sft",), ("rl", "train"), ("agent", "train")):
                with self.subTest(command=path):
                    help_text = _subparser(parser, path).format_help()
                    for option in ("display-name", "description"):
                        self.assertIn(f"--{option} TEXT", help_text)
                        self.assertNotIn(f"--no-{option}", help_text)

                    def resolve(args):
                        namespace = parser.parse_args([*path, "--base-model", "model", *args])
                        if path == ("sft",):
                            return build_sft_config(namespace)
                        agent = path[0] == "agent"
                        config, *_ = resolve_settings(
                            namespace, agent=agent, options=AGENT_OPTIONS if agent else None,
                        )
                        return config

                    default = yaml.safe_load(render_config(resolve([])))["checkpoint"]
                    self.assertNotIn("display_name", default)
                    self.assertNotIn("description", default)
                    file_args = ["--config", str(config_path)]
                    config = resolve(file_args)
                    self.assertEqual(config.checkpoint.metadata_kwargs(), {"display_name": "YAML name"})
                    set_args = []
                    if path != ("sft",):
                        set_args = [
                            "--set", "checkpoint.display_name=Set name",
                            "--set", "checkpoint.description=Set description",
                        ]
                        config = resolve([*file_args, *set_args])
                        self.assertEqual(config.checkpoint.display_name, "Set name")
                    config = resolve([*file_args, *set_args, "--display-name", "CLI name"])
                    rendered = yaml.safe_load(render_config(config))["checkpoint"]
                    self.assertEqual(rendered["display_name"], "CLI name")
                    self.assertEqual(rendered.get("description"), "Set description" if set_args else None)
                    with self.assertRaisesRegex(ValueError, "checkpoint.description"):
                        resolve(["--description", " "])

    def test_checkpoint_metadata_requires_recent_pytrio_only_when_set(self):
        with patch("triotune.api.cli_args.version", return_value="0.2.11") as version:
            self.assertEqual(CheckpointConfig().metadata_kwargs(), {})
            version.assert_not_called()
            for field in ("display_name", "description"):
                with self.subTest(field=field):
                    with self.assertRaisesRegex(ValueError, r"requires PyTRIO >=0\.2\.12"):
                        CheckpointConfig(**{field: "demo"})
        for invalid in ("", " ", 42):
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(ValueError, "checkpoint.display_name"):
                    CheckpointConfig(display_name=invalid)

    def test_every_eval_and_infer_option_builds_a_typed_configuration(self):
        parser = build_parser()
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "policy.yaml"
            dataset_path = Path(directory) / "data.jsonl"
            dataset_path.touch()
            registry_path = Path(directory) / "registry.json"
            registry_path.write_text("[]", encoding="utf-8")
            for command, options, config_type in (
                ("eval", EVAL_OPTIONS, EvalConfig),
                ("infer", INFER_OPTIONS, InferConfig),
            ):
                if command == "eval":
                    config_path.write_text(
                        "model: {base_model: model}\ndataset: {source: data.jsonl, split: test}\n",
                        encoding="utf-8",
                    )
                else:
                    config_path.write_text(
                        "model: {base_model: model}\nprompt: hello\n",
                        encoding="utf-8",
                    )
                option_parser = _subparser(parser, (command,))
                for action in option_parser._actions:
                    for option in action.option_strings:
                        if option in ("-h", "--help"):
                            continue
                        with self.subTest(command=command, option=option):
                            value = _sample_value(action)
                            if action.dest == "set":
                                value = "sampling.seed=7"
                            if action.dest == "config":
                                value = str(config_path)
                            if action.dest == "dataset":
                                value = str(dataset_path)
                            if action.dest == "dataset_info":
                                value = str(registry_path)
                            agent_option = action.dest in {
                                "workflow",
                                "max_concurrency",
                                "max_turns",
                                "max_tokens_per_turn",
                                "max_generated_tokens",
                                "max_context_tokens",
                                "sampling_timeout",
                                "tool_timeout",
                                "episode_timeout",
                                "episodes_per_task",
                            }
                            args = [command, "--base-model", "model"]
                            dataset_option = action.dest in {
                                "dataset",
                                "dataset_split",
                                "dataset_subset",
                                "dataset_provider",
                                "dataset_revision",
                                "dataset_columns",
                                "max_examples",
                            }
                            if command == "infer":
                                if dataset_option:
                                    args.extend(
                                        ["--dataset", "data.jsonl", "--dataset-split", "test"]
                                    )
                                elif agent_option:
                                    args.extend([
                                        "--task-type", "agent", "--dataset", "data.jsonl",
                                        "--dataset-split", "test", "--workflow", WORKFLOW,
                                    ])
                                else:
                                    args.extend(["--prompt", "hello"])
                            else:
                                if action.dest == "continue_on_error":
                                    args.extend(["--benchmark", "gsm8k", "mmlu"])
                                elif action.dest != "benchmark":
                                    args.extend(["--dataset", str(dataset_path), "--dataset-split", "test"])
                                if agent_option:
                                    args.extend(["--task-type", "agent", "--workflow", WORKFLOW])
                                    args[args.index("test")] = "eval"
                                if action.dest == "benchmark" and value == "webshop":
                                    args.extend(
                                        [
                                            "--task-type",
                                            "agent",
                                            "--dataset",
                                            str(dataset_path),
                                            "--dataset-split",
                                            "eval",
                                            "--workflow",
                                            WORKFLOW,
                                        ]
                                    )
                            if action.dest == "checkpoint":
                                args.extend(["--model-source", "checkpoint"])
                            if action.dest == "model_source" and value == "checkpoint":
                                args.extend(["--checkpoint", "trio://sampler/example"])
                            args.append(option)
                            if value is not None:
                                args.append(value)
                            with contextlib.redirect_stderr(io.StringIO()):
                                namespace = parser.parse_args(args)
                                settings = load_policy_settings(namespace, options=options)
                                if command == "eval":
                                    config = resolve_evaluation(settings)[0].config
                                else:
                                    config = config_type(**resolve_policy_fields(settings))
                            self.assertIsInstance(config, config_type)

    def test_every_agent_probe_option_builds_a_typed_configuration(self):
        parser = build_parser()
        option_parser = _subparser(parser, ("agent", "probe"))
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "probe.yaml"
            config_path.write_text("model: {base_model: model}\n", encoding="utf-8")
            for action in option_parser._actions:
                for option in action.option_strings:
                    if option in ("-h", "--help"):
                        continue
                    with self.subTest(option=option):
                        value = _sample_value(action)
                        live = action.dest in {"checkpoint", "dataset", "dataset_split"} or (
                            action.dest == "live" and option == "--live"
                        )
                        args = ["agent", "probe", "--base-model", "model"]
                        if live:
                            args.extend([
                                "--live", "true", "--dataset", "tasks.jsonl",
                                "--workflow", WORKFLOW,
                            ])
                        if action.dest == "config":
                            value = str(config_path)
                        if action.dest == "set":
                            value = "agent.max_concurrency=2"
                        if action.dest == "checkpoint" and live:
                            value = "trio://sampler/example"
                        if action.dest == "live":
                            value = "true"
                        args.append(option)
                        if value is not None:
                            args.append(value)
                        with contextlib.redirect_stderr(io.StringIO()):
                            namespace = parser.parse_args(args)
                            config = resolve_probe_settings(namespace)
                        self.assertIsInstance(config, ProbeConfig)
                        self.assertEqual(config.task_type, "agent")

    def test_python_config_objects_round_trip_every_public_field(self):
        configs = (
            SFTConfig(),
            *(PPOConfig.for_algorithm(name) for name in PPOConfig.ALGORITHMS),
            DPOConfig(),
            OPDConfig(teacher={"name": "teacher"}),
        )
        for config in configs:
            with self.subTest(
                config=type(config).__name__,
                algorithm=getattr(config, "algorithm_name", None),
            ):
                serialized = asdict(config)
                self.assertEqual(type(config)(**serialized), config)
        agent = AgentConfig()
        self.assertEqual(AgentConfig.from_dict(agent.to_dict()), agent)
