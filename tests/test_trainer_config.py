"""Trainer configuration classes share one public contract layer."""

from __future__ import annotations

import os
import unittest
import warnings
from dataclasses import asdict

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 uses the declared backport.
    import tomli as tomllib

from triotune.api import NormConfig as APINormConfig
from triotune.api import PPOConfig as APIPPOConfig
from triotune.trainer import (
    BaseTrainerConfig,
    CheckpointConfig,
    DatasetConfig,
    DPOConfig,
    EvaluationConfig,
    ModelConfig,
    OPDConfig,
    OPSDConfig,
    OPSDObjectiveConfig,
    OPSDRolloutConfig,
    OPSDTeacherConfig,
    OptimizerConfig,
    OutputConfig,
    PPOActorConfig,
    PPOConfig,
    PPOCriticConfig,
    PPORolloutConfig,
    ReferenceConfig,
    ReportingConfig,
    SFTConfig,
    TeacherConfig,
    TrainingConfig,
)


class TrainerConfigTests(unittest.TestCase):
    def test_opsd_modules_defaults_and_boundaries(self):
        config = OPSDConfig(model={"name": "base"})
        self.assertIsInstance(config.rollout, OPSDRolloutConfig)
        self.assertIsInstance(config.objective, OPSDObjectiveConfig)
        self.assertIsInstance(config.teacher, OPSDTeacherConfig)
        self.assertTrue(config.teacher.fixed)
        self.assertEqual(config.objective.loss_type, "importance_sampling")
        self.assertEqual(config.rollout.top_k, -1)
        self.assertEqual(config.reporting.project, "trio-cookbook-opsd")
        with self.assertRaises(ValueError):
            OPSDRolloutConfig(temperature=0)
        with self.assertRaises(ValueError):
            OPSDTeacherConfig(fixed=True, dynamic=True)
        with self.assertRaises(ValueError):
            OPSDObjectiveConfig(loss_type="ppo")
    def test_media_is_shared_strict_and_round_trips(self):
        from types import MappingProxyType
        from triotune.api import MediaConfig
        from triotune.api.cli_args import DatasetSourcesConfig

        source = MediaConfig(
            enabled=True, base_dir="./images", allow_remote=True,
            processor_model_id="vendor/native-vision-assets",
        )
        for kind in (SFTConfig, DPOConfig, OPDConfig, PPOConfig):
            with self.subTest(kind=kind.__name__):
                config = kind(data={"media": source})
                self.assertIsInstance(config.data.media, MediaConfig)
                self.assertIsNot(config.data.media, source)
                rebuilt = kind.from_modules(asdict(config))
                self.assertEqual(asdict(rebuilt.data.media), asdict(source))
                self.assertIsNone(kind().data.media.enabled)
                for mode in (None, True, False):
                    original = kind(data={"media": {"enabled": mode}})
                    rebuilt = kind.from_modules(asdict(original))
                    self.assertIs(rebuilt.data.media.enabled, mode)
                readonly = kind(data=MappingProxyType({
                    "media": MappingProxyType({"enabled": True}),
                }))
                self.assertTrue(readonly.data.media.enabled)
                for invalid in (False, [], {"enabled": 1}, {"enabled": "auto"},
                                {"enabled": "false"}, {"allow_remote": "false"},
                                {"base_dir": " "}, {"base_dir": 7}, {"other": 1},
                                {"processor_model_id": " "}, {"processor_model_id": 7},
                                {"other": 1, 4: 2}):
                    with self.subTest(invalid=invalid), self.assertRaisesRegex((TypeError, ValueError), "data.media"):
                        kind.from_modules({"data": {"media": invalid}})
        for algorithm in PPOConfig.ALGORITHMS:
            config = PPOConfig.for_algorithm(algorithm, data={"media": {"enabled": True}})
            self.assertIsInstance(config.data, DatasetSourcesConfig)
            self.assertTrue(config.data.media.enabled)
        damaged = MediaConfig()
        damaged.enabled = "true"
        with self.assertRaisesRegex(ValueError, "data.media.enabled"):
            SFTConfig(data={"media": damaged})

    def test_python_media_base_is_fixed_when_context_resolves_it(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from triotune.api import MediaConfig
        from triotune.api.cli_args import _resolve_media_config_context

        with TemporaryDirectory() as directory:
            old_cwd = Path.cwd()
            os.chdir(directory)
            self.addCleanup(os.chdir, old_cwd)
            media = MediaConfig(base_dir="images")
            fixed = media.resolved(directory)
            self.assertEqual(fixed.base_dir, str(Path(directory) / "images"))
            self.assertEqual(media.base_dir, "images")
            self.assertEqual(fixed.resolved("/tmp/elsewhere").base_dir, fixed.base_dir)
            self.assertFalse(Path(fixed.base_dir).exists())
            for kind in (SFTConfig, DPOConfig, OPDConfig, PPOConfig):
                with self.subTest(kind=kind.__name__):
                    options = {"enable_thinking": False}
                    original = kind(data={
                        "media": {"base_dir": "images"},
                        "chat_template_kwargs": options,
                    })
                    context = _resolve_media_config_context(original)
                    self.assertIsNot(context, original)
                    self.assertEqual(
                        context.data.media.base_dir,
                        str(Path(directory) / "images"),
                    )
                    self.assertEqual(original.data.media.base_dir, "images")
                    self.assertEqual(context.chat_template_kwargs, options)
                    if hasattr(context, "rollout"):
                        self.assertEqual(context.rollout.chat_template_kwargs, options)
                    self.assertIs(_resolve_media_config_context(context), context)

    def test_shared_templates_keep_flat_and_typed_rollout_compatibility(self):
        from triotune.api.cli_args import OPDRolloutConfig

        options = {"enable_thinking": False}
        for kind in (SFTConfig, DPOConfig, OPDConfig, PPOConfig):
            with self.subTest(kind=kind.__name__):
                config = kind(chat_template_kwargs=options)
                self.assertEqual(config.data.chat_template_kwargs, options)
                config.chat_template_kwargs = {"enable_thinking": True}
                self.assertEqual(config.data.chat_template_kwargs, {"enable_thinking": True})
                with self.assertRaisesRegex(ValueError, "Conflicting"):
                    kind(data={"chat_template_kwargs": {}}, chat_template_kwargs=options)
        for kind, rollout_type in ((PPOConfig, PPORolloutConfig), (OPDConfig, OPDRolloutConfig)):
            rollout = rollout_type(chat_template_kwargs=options)
            config = kind(rollout=rollout)
            self.assertEqual(config.chat_template_kwargs, options)
            self.assertNotIn("chat_template_kwargs", asdict(config)["rollout"])
            config.rollout.chat_template_kwargs["extra"] = 1
            self.assertEqual(config.data.chat_template_kwargs["extra"], 1)
            self.assertEqual(rollout.chat_template_kwargs, options)
            config.rollout.chat_template_kwargs = {"enable_thinking": True}
            self.assertEqual(config.chat_template_kwargs, {"enable_thinking": True})
            rebuilt = kind.from_modules(asdict(config))
            self.assertEqual(rebuilt.chat_template_kwargs, config.chat_template_kwargs)
            legacy = kind.from_modules({"rollout": {"chat_template_kwargs": options}})
            self.assertEqual(legacy.data.chat_template_kwargs, options)
            with self.assertRaisesRegex(ValueError, "Conflicting"):
                kind(data={"chat_template_kwargs": {}}, rollout={"chat_template_kwargs": options})

    def test_algorithm_configs_inherit_common_controls_and_keep_defaults(self) -> None:
        expected = (
            (PPOConfig, 1, 1e-5, "trio-cookbook"),
            (DPOConfig, 1, 5e-6, "trio-cookbook-dpo"),
            (SFTConfig, 1, 2e-5, "trio-cookbook-sft"),
            (OPDConfig, 4, 1e-5, "trio-cookbook-opd"),
        )
        for config_class, batch_size, learning_rate, project in expected:
            with self.subTest(config=config_class.__name__):
                config = config_class()
                self.assertIsInstance(config, BaseTrainerConfig)
                self.assertEqual(config.batch_size, batch_size)
                self.assertEqual(config.learning_rate, learning_rate)
                self.assertEqual(config.project, project)
                self.assertEqual(
                    config.optimizer_params(),
                    {
                        "learning_rate": learning_rate,
                        "beta1": 0.9,
                        "beta2": 0.95,
                        "eps": 1e-8,
                        "weight_decay": 0.0,
                        "grad_clip_norm": 0.0,
                    },
                )

    def test_common_controls_have_one_validation_contract(self) -> None:
        for config_class in (PPOConfig, DPOConfig, SFTConfig, OPDConfig):
            with self.subTest(config=config_class.__name__, field="batch_size"):
                with self.assertRaisesRegex(ValueError, "batch_size"):
                    config_class(batch_size=0)
            with self.subTest(config=config_class.__name__, field="workspace"):
                with self.assertRaisesRegex(ValueError, "workspace"):
                    config_class(workspace=" ")
            with self.subTest(config=config_class.__name__, field="tags"):
                with self.assertRaisesRegex(ValueError, "tags"):
                    config_class(tags=[""])

    def test_epochs_is_shared_flattened_training_configuration(self) -> None:
        for config_class in (SFTConfig, DPOConfig, OPDConfig, PPOConfig):
            with self.subTest(config=config_class.__name__):
                flat = config_class(epochs=3)
                nested = config_class(training={"epochs": 3})
                self.assertEqual(flat.training.epochs, 3)
                self.assertEqual(asdict(flat)["training"]["epochs"], 3)
                self.assertEqual(asdict(flat), asdict(nested))
                self.assertIsNone(config_class().training.epochs)
        for invalid in (True, 0, -1, 1.5, "3"):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "epochs"):
                TrainingConfig(epochs=invalid)

    def test_output_configuration_has_one_explicit_disable_switch(self) -> None:
        config = SFTConfig(output={"output_dir": None})
        self.assertTrue(config.output.enabled)
        self.assertIsNone(config.output.output_dir)
        self.assertIsInstance(config.output, OutputConfig)
        self.assertFalse(SFTConfig(output={"enabled": False}).output.enabled)
        for values in (
            {"enabled": "false"},
            {"output_dir": " "},
            {"save_config": 1},
            {"save_result": None},
            {"save_train_log": 1},
            {"add_version": "false"},
        ):
            with self.subTest(values=values), self.assertRaises(ValueError):
                SFTConfig(output=values)

    def test_ppo_config_is_defined_by_the_public_api_contract(self) -> None:
        from triotune.trainer.ppo import NormConfig, PPOConfig

        self.assertIs(PPOConfig, APIPPOConfig)
        self.assertIs(NormConfig, APINormConfig)
        self.assertIsInstance(PPOConfig(), BaseTrainerConfig)
        self.assertIs(
            __import__("triotune.trainer.ppo.config", fromlist=["PPOConfig"]),
            __import__("triotune.api.cli_args", fromlist=["PPOConfig"]),
        )
        self.assertFalse(PPOConfig.for_algorithm("grpo").use_critic)
        self.assertTrue(PPOConfig.for_algorithm("ppo").use_critic)

    def test_optimizer_contract_exposes_decay_and_gradient_clipping(self) -> None:
        config = DPOConfig(weight_decay=0.01, grad_clip_norm=1.0)

        self.assertEqual(config.optimizer_params()["weight_decay"], 0.01)
        self.assertEqual(config.optimizer_params()["grad_clip_norm"], 1.0)
        for field in ("weight_decay", "grad_clip_norm"):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                DPOConfig(**{field: -1.0})

    def test_evaluation_schedule_rejects_invalid_limits(self) -> None:
        for config_class in (PPOConfig, DPOConfig, SFTConfig, OPDConfig):
            for kwargs in (
                {"eval_steps": -1},
                {"eval_steps": True},
                {"eval_steps": 1.5},
                {"eval_batch_size": 0},
                {"eval_batch_size": True},
                {"eval_max_batches": 0},
                {"eval_before_train": "yes"},
                {"eval_after_train": 1},
            ):
                with self.subTest(config=config_class.__name__, kwargs=kwargs):
                    with self.assertRaises(ValueError):
                        config_class(**kwargs)

    def test_flat_eval_settings_serialize_as_a_functional_module(self) -> None:
        settings = tomllib.loads(
            '[sft]\neval_steps = 50\neval_batch_size = 2\n'
            'eval_max_batches = 20\neval_after_train = false\n'
        )
        config = SFTConfig(**settings["sft"])

        self.assertEqual(config.eval_steps, 50)
        self.assertEqual(config.eval_batch_size, 2)
        self.assertEqual(config.eval_max_batches, 20)
        self.assertFalse(config.eval_before_train)
        self.assertFalse(config.eval_after_train)
        serialized = asdict(config)
        self.assertEqual(
            serialized["evaluation"],
            {
                "steps": 50,
                "before_train": False,
                "after_train": False,
                "batch_size": 2,
                "max_batches": 20,
            },
        )
        self.assertEqual(SFTConfig(**serialized), config)

    def test_reporting_serializes_only_canonical_logging_fields(self) -> None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            legacy = ReportingConfig(logging_step=4)

        self.assertTrue(
            any(item.category is DeprecationWarning for item in caught)
        )
        self.assertEqual(legacy.logging_steps, 4)
        self.assertEqual(
            asdict(legacy),
            {
                "report_to": None,
                "project": "trio-cookbook",
                "workspace": None,
                "tags": None,
                "run_name": None,
                "log_dir": None,
                "logging_steps": 4,
                "record_histograms": False,
            },
        )
        with self.assertRaisesRegex(ValueError, "cannot both be set"):
            ReportingConfig(logging_step=2, logging_steps=3)

    def test_ppo_composes_functional_modules(self) -> None:
        config = PPOConfig(
            training=TrainingConfig(batch_size=4, max_steps=10, seed=7),
            optimizer=OptimizerConfig(learning_rate=4e-5),
            checkpoint=CheckpointConfig(save_every=5),
            evaluation=EvaluationConfig(after_train=False),
            reporting=ReportingConfig(project="modular-config"),
            rollout=PPORolloutConfig(num_generations=8, max_tokens=256),
            actor=PPOActorConfig(eps_clip=0.1),
            critic=PPOCriticConfig(
                optimizer=OptimizerConfig(learning_rate=2e-5, beta2=0.99)
            ),
        )

        self.assertEqual(config.training.batch_size, 4)
        self.assertEqual(config.rollout.num_generations, 8)
        self.assertEqual(config.actor.eps_clip, 0.1)
        self.assertEqual(config.optimizer.learning_rate, 4e-5)
        self.assertEqual(config.critic.optimizer.learning_rate, 2e-5)
        self.assertEqual(config.critic.optimizer.beta2, 0.99)

    def test_flat_compatibility_routes_to_modules(self) -> None:
        config = PPOConfig(
            batch_size=3,
            learning_rate=3e-5,
            num_generations=6,
            critic_learning_rate=1e-5,
        )

        self.assertEqual(config.training.batch_size, 3)
        self.assertEqual(config.optimizer.learning_rate, 3e-5)
        self.assertEqual(config.rollout.num_generations, 6)
        self.assertEqual(config.critic.optimizer.learning_rate, 1e-5)
        config.eps_clip = 0.15
        self.assertEqual(config.actor.eps_clip, 0.15)

        inherited = PPOConfig(learning_rate=2e-4)
        self.assertEqual(inherited.critic.optimizer.learning_rate, 2e-4)

    def test_algorithm_yaml_adapters_build_functional_modules(self) -> None:
        dpo = DPOConfig.from_modules(
            {
                "training": {"batch_size": 2, "max_steps": 3},
                "optimizer": {"lr": 2e-5},
                "data": {"max_length": 256},
                "objective": {"beta": 0.2},
            }
        )
        sft = SFTConfig.from_modules(
            {
                "training": {"batch_size": 4},
                "data": {"max_length": 512},
                "execution": {"max_in_flight": 8},
            }
        )
        opd = OPDConfig.from_modules(
            {
                "rollout": {"max_completion_length": 128},
                "execution": {"max_concurrent_scoring": 4},
                "objective": {"kl_coef": 0.5},
            }
        )

        self.assertEqual(dpo.training.max_steps, 3)
        self.assertEqual(dpo.optimizer.learning_rate, 2e-5)
        self.assertEqual(dpo.objective.beta, 0.2)
        self.assertEqual(sft.data.max_length, 512)
        self.assertEqual(sft.execution.max_in_flight, 8)
        self.assertEqual(opd.rollout.max_completion_length, 128)
        self.assertEqual(opd.execution.max_concurrent_scoring, 4)
        self.assertEqual(opd.objective.kl_coef, 0.5)

    def test_algorithm_configs_can_describe_complete_experiments(self) -> None:
        model = ModelConfig(name="student", lora_rank=16)
        train_data = DatasetConfig(path="data/train.jsonl", max_examples=32)
        valid_data = DatasetConfig(path="data/valid.jsonl", split="test")

        ppo = PPOConfig(
            model=model,
            train_dataset=train_data,
            valid_dataset=valid_data,
            reference=ReferenceConfig(name="reference"),
        )
        dpo = DPOConfig(
            model=model,
            train_dataset=train_data,
            valid_dataset=valid_data,
            reference={"name": "reference"},
        )
        sft = SFTConfig(
            model=model,
            train_dataset=train_data,
            valid_dataset=valid_data,
        )
        opd = OPDConfig(
            model=model,
            train_dataset=train_data,
            valid_dataset=valid_data,
            teacher=TeacherConfig(name="teacher", model_path="trio://teacher"),
        )

        for config in (ppo, dpo, sft, opd):
            with self.subTest(config=type(config).__name__):
                self.assertEqual(config.model.name, "student")
                self.assertEqual(config.train_dataset.max_examples, 32)
                self.assertEqual(config.valid_dataset.split, "test")
        self.assertEqual(ppo.reference.name, "reference")
        self.assertEqual(dpo.reference.name, "reference")
        self.assertEqual(opd.teacher.model_path, "trio://teacher")

if __name__ == "__main__":
    unittest.main()
