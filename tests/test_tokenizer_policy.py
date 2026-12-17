"""Explicit tokenizer code policy across SDK versions and training entry points."""

import tempfile
from contextlib import contextmanager
import unittest
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytrio
from modelscope_hub.errors import CacheNotFound

from triotune.api import DPOConfig, ModelConfig, OPDConfig, PPOConfig, SFTConfig
from triotune.api.tokenizer_api import cache_tokenizer_size, load_tokenizer
from triotune.cli.config import build_sft_config
from triotune.cli.main import build_parser
from triotune.cli.rl import resolve_settings


class _Tokenizer:
    def __len__(self):
        return 3

    def get_vocab(self):
        return {"0": 0, "1": 1, "a": 2}

    def encode(self, text, **kwargs):
        return [int(text)]


class TokenizerPolicyTests(unittest.TestCase):
    @contextmanager
    def loader(self, **kwargs):
        load = Mock(**kwargs)
        backend = SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=load))
        with patch.dict("sys.modules", {"modelscope": backend}):
            yield load

    def test_unset_policy_preserves_sdk_getter(self):
        client = SimpleNamespace(get_tokenizer=Mock(return_value="tokenizer"))
        self.assertEqual(load_tokenizer(client), "tokenizer")
        client.get_tokenizer.assert_called_once_with()

    def test_keyword_capable_client_receives_explicit_policy(self):
        for allowed in (True, False):
            client = SimpleNamespace(get_tokenizer=Mock(return_value="tokenizer"))
            self.assertEqual(load_tokenizer(client, allowed), "tokenizer")
            client.get_tokenizer.assert_called_once_with(trust_remote_code=allowed)

    def legacy_client(self):
        source = SimpleNamespace(repo="Qwen/tokenizer", revision="pinned-revision")
        return SimpleNamespace(
            model_id="hidden-training-alias",
            _download_config=SimpleNamespace(sources={"modelscope": source}),
            get_tokenizer=lambda: self.fail("The unconfigured getter must not run"),
        )

    def test_legacy_sdk_preserves_control_repo_revision_and_explicit_false(self):
        for allowed in (True, False):
            with self.loader(return_value="tokenizer") as load:
                self.assertEqual(load_tokenizer(self.legacy_client(), allowed), "tokenizer")
                load.assert_called_once_with(
                    "Qwen/tokenizer",
                    revision="pinned-revision",
                    trust_remote_code=allowed,
                    local_files_only=True,
                )

    def test_legacy_cache_miss_retries_with_same_policy_and_revision(self):
        for error in (OSError("not cached"), CacheNotFound("not cached")):
            with (
                self.subTest(error=error),
                self.loader(side_effect=[error, "tokenizer"]) as load,
            ):
                self.assertEqual(load_tokenizer(self.legacy_client(), True), "tokenizer")
                self.assertEqual(
                    [call.kwargs["local_files_only"] for call in load.call_args_list], [True, False]
                )
                for call in load.call_args_list:
                    self.assertEqual(call.kwargs["revision"], "pinned-revision")
                    self.assertIs(call.kwargs["trust_remote_code"], True)

    def test_dependency_and_code_rejection_errors_do_not_retry(self):
        for error in (ImportError("missing tiktoken"), ValueError("custom code is disabled")):
            with (
                self.subTest(error=error),
                self.loader(side_effect=error) as load,
            ):
                with self.assertRaises(type(error)):
                    load_tokenizer(self.legacy_client(), False)
                load.assert_called_once()

    def test_pytrio_029_uses_canonical_model_id(self):
        client = SimpleNamespace(model_id="canonical/model", get_tokenizer=lambda: None)
        with self.loader(return_value="tokenizer") as load:
            load_tokenizer(client, True)
            load.assert_called_once_with(
                "canonical/model", local_files_only=True, trust_remote_code=True
            )

    def test_missing_control_source_does_not_use_hidden_alias(self):
        client = self.legacy_client()
        client._download_config = None
        with self.assertRaisesRegex(ValueError, "source metadata"):
            load_tokenizer(client, True)

    def test_keyword_loader_failure_is_not_masked_by_legacy_fallback(self):
        client = SimpleNamespace(get_tokenizer=Mock(side_effect=TypeError("loader failed")))
        with self.assertRaisesRegex(TypeError, "loader failed"):
            load_tokenizer(client, True)
        client.get_tokenizer.assert_called_once_with(trust_remote_code=True)

    def test_sdk_internal_vocab_validation_reuses_loaded_tokenizer(self):
        client = object.__new__(pytrio.TrainingClient)
        client.get_tokenizer = Mock(side_effect=AssertionError("must not reload"))
        cache_tokenizer_size(client, [1, 2, 3])
        self.assertEqual(client._tokenizer_vocab_size, 3)
        client.get_tokenizer.assert_not_called()
        with self.assertRaisesRegex(ValueError, "empty"):
            cache_tokenizer_size(client, [])

    def test_invalid_values_are_rejected(self):
        for value in ("true", 1, [], {}):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "trust_remote_code"):
                ModelConfig(trust_remote_code=value)
            with self.assertRaisesRegex(ValueError, "trust_remote_code"):
                load_tokenizer(None, value)

    def test_all_python_algorithm_configs_serialize_policy(self):
        configs = [SFTConfig, DPOConfig, OPDConfig]
        instances = [config(model={"trust_remote_code": True}) for config in configs]
        instances += [
            PPOConfig.for_algorithm(name, model={"trust_remote_code": True})
            for name in PPOConfig.ALGORITHMS
        ]
        for config in instances:
            self.assertIs(asdict(config)["model"]["trust_remote_code"], True)
        self.assertIsNone(ModelConfig().trust_remote_code)

    def test_cli_policy_overrides_yaml_for_all_training_algorithms(self):
        commands = [(["sft"], "grpo")]
        commands += [
            (["rl", "train", "--algorithm", name], name)
            for name in (*PPOConfig.ALGORITHMS, "dpo", "opd")
        ]
        commands += [
            (["agent", "train", "--algorithm", name], name)
            for name in (*PPOConfig.ALGORITHMS, "opd")
        ]
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml") as config_file:
            config_file.write("model: {name: model, trust_remote_code: true}\n")
            config_file.flush()
            for command, algorithm in commands:
                with self.subTest(command=command):
                    parser = build_parser(algorithm)
                    args = [*command, "--config", config_file.name]
                    if algorithm == "opd":
                        args += ["--teacher-model", "teacher"]

                    def resolve(flags):
                        ns = parser.parse_args(flags)
                        return (
                            build_sft_config(ns)
                            if command == ["sft"]
                            else resolve_settings(ns, agent=command[0] == "agent")[0]
                        )

                    self.assertIs(resolve(args).model.trust_remote_code, True)
                    self.assertIs(
                        resolve([*args, "--trust-remote-code", "false"]).model.trust_remote_code,
                        False,
                    )


class TrainerTokenizerPolicyTests(unittest.IsolatedAsyncioTestCase):
    async def test_all_training_backends_forward_policy_to_their_tokenizer(self):
        from triotune.trainer import DPOTrainer, OPDTrainer, SFTTrainer
        from triotune.trainer.rl_trainer import PPOTrainer

        tokenizer = _Tokenizer()
        cases = [(SFTConfig, SFTTrainer, 1), (DPOConfig, DPOTrainer, 2), (OPDConfig, OPDTrainer, 2)]
        for config_type, trainer_type, expected_calls in cases:
            for allowed in (True, False):
                calls = []

                def getter(*, trust_remote_code):
                    calls.append(trust_remote_code)
                    return tokenizer

                client = SimpleNamespace(get_tokenizer=getter)
                service = SimpleNamespace(
                    create_lora_training_client=lambda **kw: client,
                    create_sampling_client=lambda **kw: client,
                )
                with (
                    tempfile.TemporaryDirectory() as directory,
                    patch("pytrio.ServiceClient", return_value=service),
                ):
                    args = config_type(
                        model={"name": "student", "trust_remote_code": allowed},
                        output={"output_dir": directory},
                        reporting={"report_to": None},
                    )
                    trainer = trainer_type(
                        args=args,
                        **({"teacher_model": "teacher"} if config_type is OPDConfig else {}),
                    )
                    self.assertEqual(calls, [allowed] * expected_calls)
                    trainer._artifacts.finish(trainer.state)
        for name in PPOConfig.ALGORITHMS:
            calls = []
            client = SimpleNamespace(get_tokenizer=lambda **kw: (calls.append(kw) or tokenizer))
            with tempfile.TemporaryDirectory() as directory:
                args = PPOConfig.for_algorithm(
                    name,
                    model={"name": "model", "trust_remote_code": True},
                    output={"output_dir": directory},
                    reporting={"report_to": None},
                )
                trainer = PPOTrainer(
                    args=args,
                    training_client=client,
                    **(
                        {"critic_training_client": object.__new__(pytrio.TrainingClient)}
                        if name == "ppo"
                        else {}
                    ),
                )
                await trainer.initialize()
                self.assertEqual(calls, [{"trust_remote_code": True}], name)
                if name == "ppo":
                    self.assertEqual(trainer._critic_client._tokenizer_vocab_size, len(tokenizer))
                trainer._artifacts.finish(trainer.state)
