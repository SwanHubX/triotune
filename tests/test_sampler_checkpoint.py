"""Sampler retention, exact CPU weights and all trainer lifecycle paths."""

import asyncio
import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import torch
from checkpoint_test_support import Client, Service
from recipes.calculator_agent import calculator_rows, calculator_workflow
from test_ppo_family import Future

import triotune
from triotune.agentrl import AgentOPDTrainingLoop, AgentTrainingLoop
from triotune.api import CheckpointConfig, PyTRIOConfig, ResourceMetadata, SamplerCheckpointConfig
from triotune.trainer import (
    DPOConfig,
    DPOTrainer,
    OPDConfig,
    OPDTrainer,
    PPOConfig,
    PPOTrainer,
    SFTConfig,
    SFTTrainer,
)
from triotune.utils.checkpoint import load_training_checkpoint
from triotune.utils.config import load_yaml_config
from triotune.utils.sampler_checkpoint import SamplerCheckpoint

ROOT = Path(__file__).resolve().parents[1]
PRESETS = (
    "ppo",
    "grpo",
    "drgrpo",
    "liteppo",
    "rloo",
    "reinforce",
    "reinforce_baseline",
    "gspo",
    "sapo",
    "cispo",
    "dapo",
)


class ExportClient(Client):
    def get_tokenizer(self):
        tokenizer = super().get_tokenizer()
        if not hasattr(tokenizer, "get_vocab"):
            tokenizer.get_vocab = lambda: {chr(i): i for i in range(256)}
        return tokenizer

    def save_state(self, *, name, **metadata):
        saved = super().save_state(name=name)
        self.service.train_metadata[saved.path] = metadata
        return saved

    def save_weights_for_sampler(self, *, name, ttl_seconds, **metadata):
        if self.service.export_error:
            raise RuntimeError("sampler export failed")
        self.service.exports.append(
            {
                "name": name,
                "ttl_seconds": ttl_seconds,
                "step": self.steps,
                "client": self,
                "weight": self.weight.detach().clone(),
                "metadata": metadata,
            }
        )
        return SimpleNamespace(path=f"trio://sampler/{name}")

    async def save_weights_for_sampler_async(self, **kwargs):
        return Future(self.save_weights_for_sampler(**kwargs))


class ExportService(Service):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.exports = []
        self.train_metadata = {}
        self.run_options = []
        self.export_error = False

    def create_lora_training_client(self, **kwargs):
        self.run_options.append(kwargs)
        client = ExportClient(self)
        self.clients.append(client)
        return client

    def create_training_client_from_state_with_optimizer(self, *, path, **metadata):
        self.run_options.append(metadata)
        self.loaded.append(path)
        client = ExportClient(self, self.saved[path])
        self.clients.append(client)
        return client


def config(kind, *, enabled=True, every=0, train_every=2, steps=3, pytrio=None, **checkpoint):
    values = {
        "pytrio": pytrio,
        "model": {"name": "policy", "lora_rank": 2},
        "training": {"batch_size": 1, "max_steps": steps, "seed": 0},
        "checkpoint": {
            "save_every": train_every,
            "sampler": {"enabled": enabled, "save_every": every, "ttl_seconds": 86400},
            **checkpoint,
        },
        "evaluation": {"before_train": False, "after_train": False},
    }
    if kind == "sft":
        return SFTConfig(**values, execution={"max_in_flight": 4})
    if kind == "dpo":
        return DPOConfig(**values)
    if kind == "opd":
        return OPDConfig(
            **values,
            teacher={"name": "teacher"},
            rollout={
                "num_generations": 1,
                "max_completion_length": 4,
            },
        )
    extra = {"actor": {"overlong_tokens": 2}} if kind == "dapo" else {}
    return PPOConfig.for_algorithm(
        kind, **values, rollout={"num_generations": 2, "max_tokens": 4}, **extra
    )


def rows(kind, steps=3):
    if kind == "sft":
        return [
            {"input_ids": [10 + i, 20, 30], "labels": [-100, 20, 30]}
            for i in range(steps)
        ]
    if kind == "dpo":
        return [
            {"messages": [10 + i, 20], "chosen": [30], "rejected": [40]}
            for i in range(steps)
        ]
    return [{"messages": [10 + i, 20]} for i in range(steps)]


def trainer_for(kind, args, data):
    if kind == "sft":
        return SFTTrainer(args=args, train_dataset=data)
    if kind == "dpo":
        return DPOTrainer(args=args, train_dataset=data)
    if kind == "opd":
        return OPDTrainer(args=args, train_dataset=data)
    return PPOTrainer(
        args=args,
        train_dataset=data,
        reward_fn=lambda completion_ids, **_: float(completion_ids[0] == 65),
    )


async def train(trainer):
    if isinstance(trainer, (DPOTrainer, OPDTrainer)):
        return await trainer.train_async()
    return await trainer.train()


class ConfigurationTests(unittest.TestCase):
    def test_sampler_exports_default_on_for_all_python_algorithms(self):
        configs = [
            SFTConfig(),
            DPOConfig(),
            OPDConfig(teacher={"name": "teacher"}),
            *(PPOConfig.for_algorithm(name) for name in PRESETS),
        ]
        for args in configs:
            with self.subTest(config=type(args).__name__):
                self.assertTrue(args.checkpoint.sampler.enabled)
                self.assertEqual(args.checkpoint.sampler.save_every, 0)

    def test_resource_instances_are_isolated_per_experiment_and_role(self):
        label = ResourceMetadata(display_name="original")
        shared = PyTRIOConfig(service_session=label, training_run=label)
        first = SFTConfig(pytrio=shared)
        second = SFTConfig(pytrio=shared, training_run_display_name="second")
        self.assertEqual(second.training_run_display_name, "second")
        self.assertEqual(second.service_session_display_name, "original")
        self.assertEqual(first.training_run_display_name, "original")
        self.assertEqual(shared.training_run.display_name, "original")
        self.assertEqual(label.display_name, "original")
        first.pytrio.training_run.description = "first only"
        self.assertIsNone(shared.training_run.description)
        self.assertIsNone(second.training_run_description)

    def test_mutated_settings_are_validated_before_any_client(self):
        for kind in ("sft", "dpo", "opd", "ppo"):
            with self.subTest(kind=kind), patch("pytrio.ServiceClient") as service:
                args = config(kind)
                args.pytrio.train_checkpoint.display_name = "{missing}"
                with self.assertRaisesRegex(ValueError, "template"):
                    trainer_for(kind, args, rows(kind))
                args.pytrio.train_checkpoint.display_name = None
                args.pytrio.training_run.description = "  "
                with self.assertRaisesRegex(ValueError, "non-empty"):
                    trainer_for(kind, args, rows(kind))
                service.assert_not_called()

    def test_template_and_all_configs_roundtrip(self):
        self.assertEqual(Path(triotune.__file__).resolve().parent, ROOT / "triotune")
        values = load_yaml_config(ROOT / "tests/configs/checkpoint.yaml")
        for kind in ("sft", "dpo", "opd", *PRESETS):
            with self.subTest(kind=kind):
                args = config(kind, **values["checkpoint"])
                self.assertIsInstance(args.checkpoint.sampler, SamplerCheckpointConfig)
                self.assertFalse(args.checkpoint.sampler.enabled)
                self.assertEqual(args.checkpoint.sampler.save_every, 0)
                self.assertEqual(asdict(args.checkpoint), values["checkpoint"])
                loaded = type(args).from_modules({"algorithm": kind, **values})
                self.assertEqual(asdict(loaded.checkpoint), values["checkpoint"])

    def test_resource_types_routes_and_templates(self):
        resources = PyTRIOConfig(training_run=ResourceMetadata(display_name="run"))
        for kind in ("sft", "dpo", "opd", *PRESETS):
            with self.subTest(kind=kind):
                args = config(kind, pytrio=resources)
                loaded = type(args).from_modules({"algorithm": kind, "pytrio": asdict(resources)})
                self.assertEqual(loaded.pytrio, resources)
                self.assertEqual(loaded.training_run_display_name, "run")
        for invalid in ("{", "}", "{}", "{unknown}", "{step.x}", "{step[0]}",
                        "{step!r}", "{algorithm:d}", "{step:{phase}}", "{step:999999d}"):
            with self.subTest(template=invalid), self.assertRaisesRegex(ValueError, "template"):
                SFTConfig(train_checkpoint_display_name=invalid)
        with self.assertRaisesRegex(ValueError, "template"):
            PyTRIOConfig(sampler_weights={"display_name": "{bad}"})

    def test_invalid_config_fails_locally(self):
        for fields in (
            {"enabled": "true"},
            {"enabled": 1},
            {"save_every": -1},
            {"save_every": True},
            {"save_every": 1.5},
            {"ttl_seconds": 0},
            {"ttl_seconds": -1},
            {"ttl_seconds": True},
        ):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                CheckpointConfig(sampler=fields)
        self.assertTrue(CheckpointConfig().sampler.enabled)
        self.assertIsNone(CheckpointConfig().sampler.ttl_seconds)
        self.assertEqual(
            CheckpointConfig(sampler={"enabled": True}).sampler.save_every, 0
        )


class TrainingSmokeTests(unittest.IsolatedAsyncioTestCase):
    async def test_truncation_after_rendering_and_lazy_client_snapshot(self):
        description = "测\n" * 257
        args = config("grpo", steps=1, display_name="旧" * 201, description=description,
                      pytrio={
                          "training_run": {"display_name": "名" * 201, "description": description},
                          "train_checkpoint": {"display_name": "权" * 198 + "{step:08d}"},
                          "sampler_weights": {"display_name": "{step:999d}", "description": description},
                      })
        service = ExportService()
        with patch("pytrio.ServiceClient", return_value=service) as factory:
            trainer = trainer_for("grpo", args, rows("grpo", 1))
            args.pytrio.training_run.display_name = "changed"
            args.pytrio.sampler_weights.display_name = "{invalid}"
            args.pytrio.train_checkpoint.display_name = "changed"
            args.checkpoint.display_name = "changed"
            state = await train(trainer)
        factory.assert_called_once_with(display_name="旧" * 200, description=description[:512])
        self.assertEqual(service.run_options[0]["display_name"], "名" * 200)
        self.assertEqual(service.run_options[0]["description"], description[:512])
        self.assertEqual(service.train_metadata[state.checkpoint_path],
                         {"display_name": "权" * 198 + "00", "description": description[:512]})
        self.assertEqual(len(service.exports[0]["metadata"]["display_name"]), 200)
        self.assertEqual(service.exports[0]["metadata"]["description"], description[:512])

    async def test_resume_at_target_reuses_train_and_sampler_paths(self):
        for kind in ("sft", "dpo", "opd", "grpo", "ppo", "agent", "agent_opd"):
            agent = kind.startswith("agent")
            algorithm = {"agent": "reinforce", "agent_opd": "opd"}.get(kind, kind)
            service = ExportService(agent=agent)
            with (self.subTest(kind=kind), tempfile.TemporaryDirectory() as directory,
                  patch("pytrio.ServiceClient", return_value=service)):
                async def run(resume=None):
                    args = config(algorithm, steps=1, train_every=0, state_dir=directory,
                                  resume_from=resume, display_name="new" if resume else "old")
                    data = calculator_rows()[:1] if agent else rows(algorithm, 1)
                    trainer = trainer_for(algorithm, args, data)
                    if agent:
                        loop = AgentOPDTrainingLoop if algorithm == "opd" else AgentTrainingLoop
                        return await loop(trainer, calculator_workflow()).train()
                    return await train(trainer)

                first = await run()
                before = list(service.saved)
                resumed = await run(first.checkpoint_manifest_path)
                self.assertEqual(resumed.global_step, first.global_step)
                self.assertEqual(list(service.saved), before)
                self.assertEqual(resumed.checkpoint_path, first.checkpoint_path)
                self.assertEqual(resumed.sampler_checkpoint_path, first.sampler_checkpoint_path)
                self.assertEqual(len(service.exports), 1)

    async def test_bare_train_uri_at_target_does_not_create_new_weights(self):
        for kind in ("sft", "dpo", "opd", "ppo", "grpo"):
            service = ExportService()
            with (self.subTest(kind=kind), tempfile.TemporaryDirectory() as directory,
                  patch("pytrio.ServiceClient", return_value=service)):
                prefix = "ppo" if kind in PRESETS else kind
                uri = f"trio://run/weights/{prefix}-trainer-step-00000001"
                source = ExportClient(service)
                source.steps = 1
                service.saved[uri] = {
                    "weight": source.weight.detach(), "optimizer": source.optimizer.state_dict(),
                    "steps": 1,
                }
                args = config(kind, steps=1, state_dir=directory, resume_from=uri)
                trainer = trainer_for(kind, args, rows(kind, 1))
                state = await train(trainer)
                self.assertEqual(state.checkpoint_path, uri)
                self.assertEqual(list(service.saved), [uri])
                self.assertEqual(service.exports, [])
                if kind == "ppo":
                    self.assertIsNone(state.checkpoint_manifest_path)

    async def test_missing_sampler_can_be_exported_without_resaving_train(self):
        service = ExportService()
        with (tempfile.TemporaryDirectory() as directory,
              patch("pytrio.ServiceClient", return_value=service)):
            data = rows("sft", 1)
            args = config("sft", steps=1, state_dir=directory, enabled=False)
            first = await train(trainer_for("sft", args, data))
            args = config("sft", steps=1, state_dir=directory,
                          resume_from=first.checkpoint_manifest_path)
            resumed = await train(trainer_for("sft", args, data))
            self.assertEqual(resumed.checkpoint_path, first.checkpoint_path)
            self.assertEqual(len(service.saved), 1)
            self.assertEqual(len(service.exports), 1)
            self.assertIsNotNone(resumed.sampler_checkpoint_path)

    async def test_injected_clients_keep_ownership_and_manual_saves_use_templates(self):
        service = ExportService()
        client = ExportClient(service)
        args = config("grpo", pytrio={
            "service_session": {"display_name": "unused"},
            "training_run": {"display_name": "unused"},
            "train_checkpoint": {"display_name": "policy {step}"},
            "sampler_weights": {"description": "export"},
        }, display_name="literal {legacy}")
        with patch("pytrio.ServiceClient") as factory:
            trainer = PPOTrainer(args=args, service_client=service, training_client=client)
            await trainer.initialize()
            trainer.state.global_step = 1
            path = await trainer.save_checkpoint()
            await trainer.save_sampler_checkpoint_async()
            await trainer.close()
        factory.assert_not_called()
        self.assertEqual(service.run_options, [])
        self.assertEqual(service.train_metadata[path], {"display_name": "policy 1"})
        self.assertEqual(service.exports[0]["metadata"], {
            "display_name": "literal {legacy}", "description": "export",
        })

    async def test_direct_sdk_recipe_forwards_only_resource_fields(self):
        from recipes import sft_huanhuan

        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory, "rows.json")
            data.write_text("[{}]")
            file = Path(directory, "labels.yaml")
            file.write_text(
                "pytrio:\n"
                "  service_session: {description: session}\n"
                "  training_run: {display_name: run}\n"
                "  train_checkpoint: {display_name: '{algorithm}-{phase}-{step}'}\n"
            )
            client = Mock()
            client.forward_backward_async = AsyncMock(return_value=Future(None))
            client.optim_step_async = AsyncMock(return_value=Future(None))
            client.save_state_async = AsyncMock(return_value=Future(SimpleNamespace(path="saved")))
            create = AsyncMock(return_value=client)
            with (
                patch(
                    "sys.argv",
                    [
                        "sft",
                        "--steps",
                        "1",
                        "--epochs",
                        "1",
                        "--pytrio-config",
                        str(file),
                    ],
                ),
                patch.object(sft_huanhuan, "DATA_FILE", data),
                patch.object(sft_huanhuan, "datum", return_value=(object(), 1)),
                patch("pytrio.ServiceClient") as factory,
            ):
                factory.return_value.create_lora_training_client_async = create
                await sft_huanhuan.main()
            factory.assert_called_once_with(description="session")
            self.assertEqual(create.call_args.kwargs["display_name"], "run")
            self.assertNotIn("description", create.call_args.kwargs)
            client.save_state_async.assert_awaited_once_with(
                name="sft-trainer-step-00000001", display_name="sft-final-1",
            )

    async def test_resource_metadata_isolated_and_rendered_at_save_time(self):
        resources = {
            "service_session": {"display_name": "session"},
            "training_run": {"description": "run only"},
            "train_checkpoint": {"display_name": "{algorithm}-{component}-{phase}-{step:08d}"},
            "sampler_weights": {"display_name": "{algorithm}-sample-{phase}-{step}", "description": "{step}"},
        }
        for kind in ("sft", "dpo", "opd", *PRESETS):
            with self.subTest(kind=kind):
                service = ExportService()
                args = config(kind, every=2, pytrio=resources, description="fallback")
                with patch("pytrio.ServiceClient", return_value=service) as factory:
                    state = await train(trainer_for(kind, args, rows(kind)))
                factory.assert_called_once_with(display_name="session", description="fallback")
                self.assertTrue(service.run_options)
                for run in service.run_options:
                    self.assertEqual(run["description"], "run only")
                    self.assertNotIn("display_name", run)
                algorithm = "ppo" if kind in PRESETS else kind
                label = kind.replace("_", "-")
                expected = {}
                for step, phase in [(2, "step"), (3, "final")]:
                    for component in (["actor", "critic"] if kind == "ppo" else ["actor"]):
                        name = "ppo-critic" if component == "critic" else algorithm
                        expected[f"{name}-trainer-step-{step:08d}"] = {
                            "display_name": f"{label}-{component}-{phase}-{step:08d}",
                            "description": "fallback",
                        }
                actual = {uri.split("/")[-1]: meta for uri, meta in service.train_metadata.items()}
                self.assertEqual(actual, expected)
                self.assertEqual([e["metadata"] for e in service.exports], [
                    {"display_name": f"{label}-sample-step-2", "description": "{step}"},
                    {"display_name": f"{label}-sample-final-3", "description": "{step}"},
                ])
                self.assertTrue(state.checkpoint_path.endswith(f"{algorithm}-trainer-step-00000003"))

    async def test_metadata_reaches_session_and_periodic_and_final_saves(self):
        metadata = {"display_name": "Training demo", "description": "Three updates"}
        for kind in ("sft", "dpo", "opd", "ppo", "grpo"):
            with self.subTest(kind=kind):
                service = ExportService()
                with patch("pytrio.ServiceClient", return_value=service) as factory:
                    trainer = trainer_for(
                        kind, config(kind, every=2, **metadata), rows(kind)
                    )
                    state = await train(trainer)
                factory.assert_called_once_with(**metadata)
                actor_kind = "ppo" if kind in PRESETS else kind
                names = [
                    f"{actor_kind}-trainer-step-{step:08d}" for step in (2, 3)
                ]
                if kind == "ppo":
                    names.extend(f"ppo-critic-trainer-step-{step:08d}" for step in (2, 3))
                self.assertEqual(
                    {path.rsplit("/", 1)[-1]: fields for path, fields in service.train_metadata.items()},
                    dict.fromkeys(names, metadata),
                )
                self.assertEqual(
                    [(item["step"], item["metadata"]) for item in service.exports],
                    [(2, metadata), (3, metadata)],
                )
                self.assertIn(state.checkpoint_path, service.saved)

    async def test_all_algorithms_disabled_final_and_independent_intervals(self):
        for kind in ("sft", "dpo", "opd", *PRESETS):
            for enabled, every, expected in (
                (False, 1, []),
                (True, 0, [3]),
                (True, 2, [2, 3]),
                (True, 3, [3]),
            ):
                with self.subTest(kind=kind, enabled=enabled, every=every):
                    service = ExportService()
                    with patch("pytrio.ServiceClient", return_value=service) as factory:
                        trainer = trainer_for(
                            kind, config(kind, enabled=enabled, every=every), rows(kind)
                        )
                        state = await train(trainer)
                    factory.assert_called_once_with()
                    self.assertTrue(all(not value for value in service.train_metadata.values()))
                    self.assertTrue(all(not item["metadata"] for item in service.exports))
                    actor = (
                        trainer._client
                        if kind == "sft" or kind in PRESETS
                        else trainer._training_client
                    )
                    self.assertEqual(
                        [item["step"] for item in service.exports], expected
                    )
                    self.assertTrue(
                        all(item["client"] is actor for item in service.exports)
                    )
                    self.assertTrue(
                        all(item["ttl_seconds"] == 86400 for item in service.exports)
                    )
                    self.assertEqual(
                        [
                            saved["steps"]
                            for uri, saved in service.saved.items()
                            if "critic" not in uri
                        ],
                        [2, 3],
                    )
                    self.assertEqual(state.global_step, 3)
                    self.assertNotIn("/sampler/", state.checkpoint_path)
                    if enabled:
                        self.assertIn("/sampler/", state.sampler_checkpoint_path)
                        self.assertTrue(
                            torch.equal(service.exports[-1]["weight"], actor.weight)
                        )
                        # A manual export at the already saved final step is a no-op.
                        self.assertEqual(
                            await trainer.save_sampler_checkpoint_async(),
                            state.sampler_checkpoint_path,
                        )
                        self.assertEqual(len(service.exports), len(expected))
                    else:
                        self.assertIsNone(state.sampler_checkpoint_path)
                        self.assertIsNone(await trainer.save_sampler_checkpoint_async())

    async def test_sft_pipeline_exports_the_named_step_before_later_updates(self):
        service = ExportService()
        with patch("pytrio.ServiceClient", return_value=service):
            trainer = trainer_for(
                "sft", config("sft", every=2, train_every=3, steps=5), rows("sft", 5)
            )
            await trainer.train()
        self.assertEqual([e["step"] for e in service.exports], [2, 4, 5])
        self.assertEqual(
            [e["name"] for e in service.exports],
            [f"sft-sampler-step-{step:08d}" for step in (2, 4, 5)],
        )
        self.assertEqual([s["steps"] for s in service.saved.values()], [3, 5])

    def test_sync_dpo_and_opd_entrypoints(self):
        for kind in ("dpo", "opd"):
            with self.subTest(kind=kind):
                service = ExportService()
                with patch("pytrio.ServiceClient", return_value=service):
                    trainer = trainer_for(
                        kind, config(kind, every=2, display_name="Sync demo", pytrio={
                            "train_checkpoint": {"display_name": "Train {phase}"},
                            "sampler_weights": {"display_name": "Sampler {phase}"},
                        }), rows(kind)
                    )
                    state = trainer.train()
                self.assertEqual([e["step"] for e in service.exports], [2, 3])
                self.assertEqual(list(service.train_metadata.values()), [
                    {"display_name": "Train step"}, {"display_name": "Train final"},
                ])
                self.assertEqual([e["metadata"] for e in service.exports], [
                    {"display_name": "Sampler step"}, {"display_name": "Sampler final"},
                ])
                self.assertIn("/sampler/", state.sampler_checkpoint_path)
                if kind == "dpo":
                    self.assertEqual(
                        trainer.save_sampler_checkpoint(), state.sampler_checkpoint_path
                    )

    async def test_pause_resume_and_old_manifests_keep_train_separate(self):
        for kind in ("sft", "dpo", "opd", "grpo"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as directory:
                service = ExportService()
                with patch("pytrio.ServiceClient", return_value=service) as factory:
                    args = config(kind, state_dir=directory)
                    head = trainer_for(kind, args, rows(kind))
                    method = head.train_async if kind in ("dpo", "opd") else head.train
                    await method(stop_after_step=1)
                    self.assertEqual(service.exports, [])
                    # Simulate an existing manifest written before Sampler metadata.
                    path = Path(head.state.checkpoint_manifest_path)
                    payload = json.loads(path.read_text())
                    payload["state"].pop("sampler_checkpoint_path", None)
                    path.write_text(json.dumps(payload))
                    self.assertEqual(
                        load_training_checkpoint(path)["state"]["global_step"], 1
                    )
                    resumed = trainer_for(
                        kind,
                        config(
                            kind, state_dir=directory, resume_from=str(path),
                            description="Continuation",
                            pytrio={"training_run": {"display_name": "resumed"}},
                        ),
                        rows(kind),
                    )
                    state = await train(resumed)
                self.assertEqual(factory.call_count, 2)
                factory.assert_called_with(description="Continuation")
                self.assertEqual(service.run_options[-1], {"display_name": "resumed"})
                self.assertEqual(service.train_metadata[head.state.checkpoint_path], {})
                self.assertEqual(
                    service.train_metadata[state.checkpoint_path],
                    {"description": "Continuation"},
                )
                self.assertEqual([e["step"] for e in service.exports], [3])
                self.assertEqual(service.exports[-1]["metadata"], {"description": "Continuation"})
                self.assertEqual(
                    load_training_checkpoint(state.checkpoint_manifest_path)["state"][
                        "sampler_checkpoint_path"
                    ],
                    state.sampler_checkpoint_path,
                )

    async def test_export_failure_preserves_train_checkpoint(self):
        for kind in ("sft", "dpo", "opd", "grpo"):
            with self.subTest(kind=kind):
                service = ExportService()
                service.export_error = True
                with patch("pytrio.ServiceClient", return_value=service):
                    trainer = trainer_for(kind, config(kind, steps=1), rows(kind, 1))
                    with self.assertRaisesRegex(RuntimeError, "sampler export failed"):
                        await train(trainer)
                self.assertIsNotNone(trainer.state.checkpoint_path)
                self.assertIsNone(trainer.state.sampler_checkpoint_path)
                self.assertIsNone(trainer._sampler_checkpoint.saved_step)

    async def test_final_evaluation_failure_skips_final_only_export(self):
        for kind in ("sft", "dpo", "opd", "grpo"):
            with self.subTest(kind=kind):
                service = ExportService()
                with patch("pytrio.ServiceClient", return_value=service):
                    args = config(kind, steps=1)
                    args.evaluation.after_train = True
                    trainer = trainer_for(kind, args, rows(kind, 1))
                    trainer.eval_dataset = rows(kind, 1)
                    method = {
                        "sft": "evaluate",
                        "dpo": "evaluate_async",
                        "opd": "_evaluate_async",
                        "grpo": "evaluate",
                    }[kind]
                    with patch.object(
                        trainer,
                        method,
                        new=AsyncMock(side_effect=RuntimeError("eval failed")),
                    ):
                        with self.assertRaisesRegex(RuntimeError, "eval failed"):
                            await train(trainer)
                self.assertEqual(service.exports, [])
                self.assertIsNone(trainer.state.sampler_checkpoint_path)

    async def test_agent_ppo_and_opd_use_same_policy(self):
        for kind in ("reinforce", "opd"):
            for every, expected in ((0, [3]), (2, [2, 3]), (3, [3])):
                with self.subTest(kind=kind, every=every):
                    service = ExportService(agent=True)
                    with patch("pytrio.ServiceClient", return_value=service):
                        trainer = trainer_for(
                            kind, config(kind, every=every, pytrio={
                                "train_checkpoint": {"display_name": "Train {phase}"},
                                "sampler_weights": {"display_name": "Agent {phase}"},
                            }),
                            calculator_rows()[:3],
                        )
                        loop_type = (
                            AgentOPDTrainingLoop if kind == "opd" else AgentTrainingLoop
                        )
                        state = await loop_type(trainer, calculator_workflow()).train()
                    self.assertEqual([e["step"] for e in service.exports], expected)
                    self.assertEqual(
                        [e["metadata"] for e in service.exports],
                        [{"display_name": "Agent step" if every and step % every == 0 else "Agent final"}
                         for step in expected],
                    )
                    self.assertEqual(
                        service.train_metadata[state.checkpoint_path],
                        {"display_name": "Train final"},
                    )
                    self.assertIn("/sampler/", state.sampler_checkpoint_path)
                    self.assertNotIn("/sampler/", state.checkpoint_path)

    async def test_no_completed_updates_and_invalid_response_do_not_publish(self):
        policy = SamplerCheckpoint(SamplerCheckpointConfig(enabled=True), "sft")
        state = SimpleNamespace(global_step=0, sampler_checkpoint_path=None)
        client = Mock(spec=["save_weights_for_sampler"])
        reporter = Mock()
        self.assertIsNone(await policy.save_async(client, state, reporter))
        client.assert_not_called()
        self.assertEqual(client.mock_calls, [])
        state.global_step = 1
        client.save_weights_for_sampler.return_value = SimpleNamespace(path="")
        with self.assertRaisesRegex(TypeError, "no checkpoint path"):
            await policy.save_async(client, state, reporter)
        self.assertIsNone(state.sampler_checkpoint_path)
        reporter.log_text.assert_not_called()
        client.save_weights_for_sampler.assert_called_once_with(
            name="sft-sampler-step-00000001", ttl_seconds=None
        )

    async def test_future_failure_and_cancellation_leave_export_unpublished(self):
        for error in (RuntimeError("remote save failed"), asyncio.CancelledError()):
            with self.subTest(error=type(error).__name__):
                policy = SamplerCheckpoint(SamplerCheckpointConfig(enabled=True), "opd")
                state = SimpleNamespace(
                    global_step=1, sampler_checkpoint_path="trio://previous"
                )
                reporter = Mock()

                class FailedFuture:
                    def __await__(self):
                        async def resolve():
                            await asyncio.sleep(0)
                            raise error

                        return resolve().__await__()

                class AsyncClient:
                    async def save_weights_for_sampler_async(self, **kwargs):
                        return FailedFuture()

                with self.assertRaises(type(error)):
                    await policy.save_async(AsyncClient(), state, reporter)
                self.assertEqual(state.sampler_checkpoint_path, "trio://previous")
                self.assertIsNone(policy.saved_step)
                reporter.log_text.assert_not_called()


if __name__ == "__main__":
    unittest.main()
