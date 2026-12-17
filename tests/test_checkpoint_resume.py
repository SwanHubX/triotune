"""Continuous N-step runs must match independent K + (N-K) trainer instances."""

import asyncio
import hashlib
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from checkpoint_test_support import Service
from recipes.calculator_agent import calculator_rows, calculator_workflow

from triotune import PPOConfig, PPOTrainer
from triotune.agentrl import AgentConfig, AgentTrainingLoop
from triotune.trainer import (
    DPOConfig,
    DPOTrainer,
    OPDConfig,
    OPDTrainer,
    SFTConfig,
    SFTTrainer,
)
from triotune.utils.checkpoint import capture_rng, load_training_checkpoint, restore_rng
from triotune.utils.dataloader import dataset_identity
from triotune.utils.metrics import MetricsAPI


class ResumeTests(unittest.IsolatedAsyncioTestCase):
    async def test_shared_partitions_reject_old_critic_strategy_and_accept_old_actor_only(self):
        for critic_enabled in (True, False):
            with self.subTest(critic_enabled=critic_enabled), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                service = Service()

                def config(resume=None):
                    value = self.config("ppo", root, resume=resume)
                    value.use_critic = critic_enabled
                    return value

                with patch("pytrio.ServiceClient", return_value=service):
                    head = PPOTrainer(args=config(), train_dataset=self.rows("ppo"),
                                      reward_fn=lambda **kw: kw["row"]["reward"])
                    await head.train(stop_after_step=1)
                payload = load_training_checkpoint(head.state.checkpoint_manifest_path)
                payload["identity"].pop("ppo_partition_strategy")
                # Simulate the old independent critic config, even when counts match.
                payload["identity"]["config"]["critic"]["n_minibatches"] = 1
                payload["identity_sha256"] = hashlib.sha256(json.dumps(
                    payload["identity"], sort_keys=True, ensure_ascii=False, allow_nan=False,
                ).encode()).hexdigest()
                path = root / "old-partitions.json"
                path.write_text(json.dumps(payload))
                if critic_enabled:
                    with patch("pytrio.ServiceClient") as remote:
                        with self.assertRaisesRegex(ValueError, "partition strategy.*incompatible"):
                            PPOTrainer(args=config(str(path)), train_dataset=self.rows("ppo"))
                        remote.assert_not_called()
                else:
                    with patch("pytrio.ServiceClient", return_value=service):
                        resumed = PPOTrainer(args=config(str(path)), train_dataset=self.rows("ppo"),
                                             reward_fn=lambda **kw: kw["row"]["reward"])
                        await resumed.train()
                    self.assertEqual(resumed.state.global_step, 3)
                    self.assertEqual(resumed.state.optimizer_steps, 6)

    def test_default_agent_loop_keeps_pre_gigpo_checkpoint_identity(self):
        with tempfile.TemporaryDirectory() as root:
            trainer = PPOTrainer(
                args=self.config("agent", root),
                train_dataset=self.rows("agent"),
                eval_dataset=self.rows("agent")[:1],
            )
            AgentTrainingLoop(
                trainer,
                calculator_workflow(),
                config=AgentConfig(max_concurrency=1),
            )
            identity = trainer._checkpoint.loop["identity"]
            self.assertNotIn("batch_advantage_provider", identity)
            self.assertNotIn("anchor_observer", identity)
            self.assertNotIn(
                "reference_kl_coef",
                trainer._checkpoint.identity["config"]["actor"],
            )
            enabled_config = self.config("agent", Path(root) / "reference-kl")
            enabled_config.reference_kl_coef = 0.01
            enabled = PPOTrainer(
                args=enabled_config,
                train_dataset=self.rows("agent"),
                eval_dataset=self.rows("agent")[:1],
            )
            self.assertEqual(
                enabled._checkpoint.identity["config"]["actor"][
                    "reference_kl_coef"
                ],
                0.01,
            )

    async def test_ppo_initialization_failure_keeps_reporter_cleanup(self):
        from unittest.mock import AsyncMock

        with tempfile.TemporaryDirectory() as root:
            trainer = PPOTrainer(
                args=self.config("ppo", root),
                train_dataset=self.rows("ppo"),
                reward_fn=lambda **kwargs: 1.0,
            )
            with (
                patch.object(
                    trainer,
                    "initialize",
                    new=AsyncMock(side_effect=ConnectionError("load failed")),
                ),
                patch.object(trainer, "close", new=AsyncMock()) as close,
                self.assertRaisesRegex(ConnectionError, "load failed"),
            ):
                await trainer.train()
            close.assert_awaited_once_with(
                state="crashed",
                error="load failed",
                finalize_artifacts=False,
            )
            self.assertFalse(trainer._checkpoint.in_train_loop)

    async def test_filtered_rows_resume_at_raw_cursor_not_step_times_batch_size(self):
        data = [{"messages": [10 + i, 20], "drop": i % 2 == 0} for i in range(4)]

        def reward(*, row, completion_ids, **kwargs):
            return float(not row["drop"] and completion_ids[0] == 65)

        with tempfile.TemporaryDirectory() as root:
            root = Path(root)

            def config(path, resume=None):
                value = self.config("ppo", path, resume=resume)
                value.max_steps = 2
                value.num_generations = 2
                value.dynamic_sampling = True
                return value

            with patch("pytrio.ServiceClient", return_value=Service()):
                full = PPOTrainer(
                    args=config(root / "full"), train_dataset=data, reward_fn=reward
                )
                await full.train()
            service = Service()
            with patch("pytrio.ServiceClient", return_value=service):
                head = PPOTrainer(
                    args=config(root / "split"), train_dataset=data, reward_fn=reward
                )
                await head.train(stop_after_step=1)
                self.assertEqual(head.state.data_cursor, 2)
                resumed = PPOTrainer(
                    args=config(root / "split", head.state.checkpoint_manifest_path),
                    train_dataset=data,
                    reward_fn=reward,
                )
                await resumed.train()
            self.assertEqual(resumed.state.data_cursor, 4)
            self.assertEqual(resumed._next_group, 4)
            self.assert_client_equal(full._client, resumed._client)

    def test_sync_dpo_and_opd_resume_keep_optimizer_state(self):
        for kind, trainer_type in (("dpo", DPOTrainer), ("opd", OPDTrainer)):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as root:
                root = Path(root)
                data = self.rows(kind)
                with patch("pytrio.ServiceClient", return_value=Service()):
                    full = trainer_type(
                        args=self.config(kind, root / "full"), train_dataset=data
                    )
                    full.train()
                service = Service()
                with patch("pytrio.ServiceClient", return_value=service):
                    head = trainer_type(
                        args=self.config(kind, root / "split"), train_dataset=data
                    )
                    head.train(stop_after_step=1)
                    resumed = trainer_type(
                        args=self.config(
                            kind,
                            root / "split",
                            resume=head.state.checkpoint_manifest_path,
                        ),
                        train_dataset=data,
                    )
                    resumed.train()
                self.assert_client_equal(
                    full._training_client, resumed._training_client
                )
                self.assertEqual(resumed.state.data_cursor, 3)

    async def test_fixed_output_and_state_paths_isolate_restarts_and_resume_branches(self):
        for kind in ("sft", "dpo", "opd", "ppo", "agent"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                parent = root / "experiment"

                def config(resume=None):
                    value = self.config(kind, parent / "state", resume=resume)
                    value.output.add_version = True
                    value.output.output_dir = str(parent)
                    return value

                service = Service(agent=kind == "agent")
                with patch("pytrio.ServiceClient", return_value=service):
                    head, owner = await self.make(kind, config())
                    await self.train(kind, owner, stop=1)
                    source = Path(head.state.checkpoint_manifest_path)
                    original = {p: p.read_bytes() for p in head._artifacts.paths.run_dir.rglob("*") if p.is_file()}
                    first_run = json.loads(head._artifacts.paths.run.read_text())
                    branches = []
                    for _ in range(2):
                        resumed_config = config(str(source))
                        resumed_config.checkpoint.state_dir = None
                        trainer, resumed_owner = await self.make(kind, resumed_config)
                        await self.train(kind, resumed_owner, stop=2)
                        branches.append(trainer)
                        paths = trainer._artifacts.paths
                        self.assertEqual(Path(trainer.state.checkpoint_manifest_path).parent, paths.run_dir / "state")
                        record = json.loads(paths.run.read_text())
                        self.assertEqual(record["source_run_id"], first_run["run_id"])
                        self.assertEqual(record["start_step"], 1)
                        self.assertEqual(record["global_step"], 2)
                        self.assertEqual(record["start_mode"], "full_resume")
                        self.assertEqual(trainer.state.optimizer_steps, 4 if kind == "ppo" else 2)
                    fresh, fresh_owner = await self.make(kind, config())
                    await self.train(kind, fresh_owner, stop=1)
                    self.assertNotEqual(fresh.state.checkpoint_manifest_path, str(source))
                    self.assertEqual(Path(fresh.state.checkpoint_manifest_path).parent, fresh._artifacts.paths.run_dir / "state")
                    self.assertEqual(len(list(parent.glob("v*-*"))), 4)
                    for path, content in original.items():
                        self.assertEqual(path.read_bytes(), content)
                    first_client = getattr(branches[0], "_client", None) or branches[0]._training_client
                    second_client = getattr(branches[1], "_client", None) or branches[1]._training_client
                    self.assert_client_equal(first_client, second_client)

    async def test_standalone_state_directory_versions_restarts_and_resume_branches(self):
        for kind in ("sft", "dpo", "opd", "ppo", "agent"):
            for output_enabled in (True, False):
                with self.subTest(kind=kind, output_enabled=output_enabled), tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    state_root = root / "states"

                    def config(resume=None):
                        value = self.config(kind, state_root, resume=resume)
                        value.output.add_version = True
                        value.output.enabled = output_enabled
                        value.output.output_dir = str(root / "runs")
                        return value

                    service = Service(agent=kind == "agent")
                    with patch("pytrio.ServiceClient", return_value=service):
                        head, owner = await self.make(kind, config())
                        await self.train(kind, owner, stop=1)
                        source = Path(head.state.checkpoint_manifest_path)
                        original = source.read_bytes()
                        self.assertTrue(source.parent.name.startswith("v0-"))
                        self.assertEqual(source.parent.parent, state_root)
                        for index in (1, 2):
                            trainer, owner = await self.make(kind, config(str(source)))
                            await self.train(kind, owner, stop=2)
                            manifest = Path(trainer.state.checkpoint_manifest_path)
                            self.assertTrue(manifest.parent.name.startswith(f"v{index}-"))
                            self.assertEqual(manifest.parent.parent, state_root)
                            self.assertEqual(trainer.state.optimizer_steps, 4 if kind == "ppo" else 2)
                            if output_enabled:
                                paths = trainer._artifacts.paths
                                self.assertEqual(paths.state, manifest.parent)
                                self.assertEqual(paths.run_dir.parent, root / "runs")
                                self.assertEqual(json.loads(paths.config.read_text())["checkpoint"]["state_dir"], str(manifest.parent))
                        fresh, owner = await self.make(kind, config())
                        await self.train(kind, owner, stop=1)
                        self.assertTrue(Path(fresh.state.checkpoint_manifest_path).parent.name.startswith("v3-"))
                    self.assertEqual(source.read_bytes(), original)
                    self.assertEqual(len(list(state_root.glob("v*-*"))), 4)
                    if not output_enabled:
                        self.assertFalse((root / "runs").exists())

    async def test_external_state_directory_uses_the_same_output_version(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self.config("sft", root / "external-state")
            config.output.add_version = True
            config.output.output_dir = str(root / "experiment")
            with patch("pytrio.ServiceClient", return_value=Service()):
                trainer, owner = await self.make("sft", config)
                await self.train("sft", owner, stop=1)
            self.assertEqual(Path(trainer.state.checkpoint_manifest_path).parent,
                             root / "external-state" / trainer._artifacts.paths.run_dir.name)

    async def test_versioned_output_resume_isolates_manifest_from_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch("pytrio.ServiceClient", return_value=Service()):
                config = self.config("sft", root / "source-state")
                config.output.add_version = True
                config.output.output_dir = str(root / "runs")
                head, owner = await self.make("sft", config)
                await self.train("sft", owner, stop=1)
                source = Path(head.state.checkpoint_manifest_path)
                resumed_config = self.config("sft", root, resume=str(source))
                resumed_config.checkpoint.state_dir = None
                resumed_config.output.add_version = True
                resumed_config.output.output_dir = str(root / "runs")
                resumed, owner = await self.make("sft", resumed_config)
                await self.train("sft", owner, stop=2)
            self.assertEqual(
                Path(resumed.state.checkpoint_manifest_path).parent,
                resumed._artifacts.paths.run_dir / "state",
            )
            self.assertEqual(resumed._artifacts.paths.run_dir.parent, root / "runs")
            self.assertTrue(source.is_file())

    async def test_shared_exact_state_directory_rejects_another_run_at_the_same_step(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self.config("sft", root / "shared")
            config.output.enabled = False
            with patch("pytrio.ServiceClient", return_value=Service()):
                first, owner = await self.make("sft", config)
                await self.train("sft", owner, stop=1)
                source = Path(first.state.checkpoint_manifest_path)
                original = source.read_bytes()
                second, owner = await self.make("sft", config)
                with self.assertRaisesRegex(FileExistsError, "Checkpoint manifest already exists"):
                    await self.train("sft", owner, stop=1)
            self.assertEqual(source.read_bytes(), original)

    def config(self, kind, root, *, resume=None, save_every=1):
        values = {
            "model": {"name": "policy", "lora_rank": 2},
            "training": {"max_steps": 3, "batch_size": 1, "seed": 0},
            "optimizer": {"learning_rate": 0.001},
            "checkpoint": {
                "state_dir": str(root),
                "resume_from": resume,
                "save_every": save_every,
            },
            "evaluation": {"before_train": True, "after_train": True, "steps": 2},
            "reporting": {"report_to": None},
            "output": {"add_version": False},
        }
        if kind == "sft":
            return SFTConfig(**values, execution={"max_in_flight": 4})
        if kind == "dpo":
            return DPOConfig(**values)
        if kind == "opd":
            return OPDConfig(
                **values,
                teacher={"name": "teacher"},
                rollout={"num_generations": 1, "max_completion_length": 4},
            )
        return PPOConfig.for_algorithm(
            "reinforce" if kind == "agent" else "ppo",
            **values,
            rollout={"num_generations": 1, "max_tokens": 256},
            actor={
                "reward_norm": None,
                "adv_norm": None,
                "update_epochs": 2 if kind == "ppo" else 1,
            },
            critic={"update_epochs": 2} if kind == "ppo" else None,
        )

    def rows(self, kind):
        if kind == "agent":
            return [dict(calculator_rows()[0], task_id=f"task-{i}") for i in range(3)]
        if kind == "sft":
            return [
                {"input_ids": [10 + i, 20, 30 + i], "labels": [-100, 20, 30 + i]}
                for i in range(3)
            ]
        if kind == "dpo":
            return [
                {"messages": [10 + i, 20], "chosen": [30 + i], "rejected": [40 + i]}
                for i in range(3)
            ]
        return [{"messages": [10 + i, 20], "reward": float(i % 2)} for i in range(3)]

    async def make(self, kind, config):
        rows = self.rows(kind)
        valid = rows[:1]
        if kind in {"ppo", "agent"}:
            trainer = PPOTrainer(
                args=config,
                train_dataset=rows,
                eval_dataset=valid,
                reward_fn=lambda **kw: kw["row"]["reward"],
            )
            if kind == "agent":
                owner = AgentTrainingLoop(
                    trainer,
                    calculator_workflow(),
                    config=AgentConfig(max_concurrency=1),
                )
            else:
                owner = trainer
            await trainer.initialize()
        else:
            trainer = {"sft": SFTTrainer, "dpo": DPOTrainer, "opd": OPDTrainer}[kind](
                args=config, train_dataset=rows, eval_dataset=valid
            )
            owner = trainer
        return trainer, owner

    async def train(self, kind, owner, stop=None):
        method = owner.train_async if kind in {"dpo", "opd"} else owner.train
        return await method(stop_after_step=stop)

    def assert_client_equal(self, before, after):
        torch.testing.assert_close(before.weight, after.weight, rtol=0, atol=0)
        left, right = before.optimizer.state_dict(), after.optimizer.state_dict()
        self.assertEqual(left["param_groups"], right["param_groups"])
        for key in left["state"][0]:
            torch.testing.assert_close(
                left["state"][0][key], right["state"][0][key], rtol=0, atol=0
            )

    async def test_all_trainers_match_weights_adam_inputs_lr_and_accounting(self):
        for kind in ("sft", "dpo", "opd", "ppo", "agent"):
            for interval in (0, 1, 2):
                with (
                    self.subTest(kind=kind, save_every=interval),
                    tempfile.TemporaryDirectory() as root,
                ):
                    root = Path(root)
                    continuous = Service(agent=kind == "agent")
                    with patch("pytrio.ServiceClient", return_value=continuous):
                        full, owner = await self.make(
                            kind, self.config(kind, root / "full", save_every=interval)
                        )
                        await self.train(kind, owner)
                    split = Service(agent=kind == "agent")
                    with patch("pytrio.ServiceClient", return_value=split):
                        head, first_owner = await self.make(
                            kind, self.config(kind, root / "split", save_every=interval)
                        )
                        await self.train(kind, first_owner, stop=1)
                        manifest = head.state.checkpoint_manifest_path
                        self.assertEqual(head.state.data_cursor, 1)
                        self.assertEqual(
                            load_training_checkpoint(manifest)["state"]["global_step"],
                            1,
                        )
                        # Simulate unrelated process RNGs before reconstruction.
                        random.seed(999)
                        np.random.seed(999)
                        torch.manual_seed(999)
                        resumed, second_owner = await self.make(
                            kind,
                            self.config(
                                kind,
                                root / "split",
                                resume=manifest,
                                save_every=interval,
                            ),
                        )
                        self.assertEqual(resumed.state.global_step, 1)
                        await self.train(kind, second_owner)
                    component_count = 2 if kind == "ppo" else 1
                    self.assertEqual(len(split.loaded), component_count)
                    for i in range(component_count):
                        self.assert_client_equal(
                            continuous.clients[i], split.clients[i + component_count]
                        )
                        self.assertEqual(
                            continuous.clients[i].inputs,
                            split.clients[i].inputs
                            + split.clients[i + component_count].inputs,
                        )
                        self.assertEqual(
                            continuous.clients[i].lrs,
                            split.clients[i].lrs
                            + split.clients[i + component_count].lrs,
                        )
                        self.assertEqual(
                            continuous.clients[i].random_draws,
                            split.clients[i].random_draws
                            + split.clients[i + component_count].random_draws,
                        )
                    self.assertEqual(continuous.samples, split.samples)
                    self.assertEqual(full.state.global_step, resumed.state.global_step)
                    self.assertEqual(
                        full.state.optimizer_steps, resumed.state.optimizer_steps
                    )
                    self.assertEqual(full.state.data_cursor, resumed.state.data_cursor)
                    expected = load_training_checkpoint(
                        full.state.checkpoint_manifest_path
                    )
                    actual = load_training_checkpoint(
                        resumed.state.checkpoint_manifest_path
                    )
                    self.assertEqual(expected["runtime"], actual["runtime"])
                    for key in full.state.metrics:
                        if key.startswith(("usage/", "eval/")) and "elapsed" not in key:
                            self.assertEqual(
                                full.state.metrics[key], resumed.state.metrics[key], key
                            )
                    if kind == "agent":
                        self.assertEqual(owner._seed_offset, second_owner._seed_offset)
                        self.assertEqual(
                            owner._baseline_episodes, second_owner._baseline_episodes
                        )
                        self.assertEqual(
                            [u["policy_versions"] for u in owner.update_history],
                            [u["policy_versions"] for u in second_owner.update_history],
                        )

    async def test_bad_identity_is_rejected_before_remote_client_creation(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            service = Service()
            with patch("pytrio.ServiceClient", return_value=service):
                first, owner = await self.make("sft", self.config("sft", root))
                await self.train("sft", owner, stop=1)
            path = first.state.checkpoint_manifest_path
            for change in ("lr", "data", "version", "rng"):
                config = self.config("sft", root, resume=path)
                rows = self.rows("sft")
                payload = json.loads(Path(path).read_text())
                if change == "lr":
                    config.learning_rate *= 2
                elif change == "data":
                    rows.reverse()
                else:
                    if change == "version":
                        payload["format_version"] = 999
                    else:
                        payload["rng"]["python"] = []
                    altered = root / f"{change}.json"
                    altered.write_text(json.dumps(payload))
                    config.checkpoint.resume_from = str(altered)
                with (
                    self.subTest(change=change),
                    patch("pytrio.ServiceClient") as remote,
                ):
                    with self.assertRaises((ValueError, TypeError, IndexError)):
                        SFTTrainer(
                            args=config,
                            train_dataset=rows,
                            eval_dataset=rows[:1]
                            if change != "data"
                            else self.rows("sft")[:1],
                        )
                    remote.assert_not_called()

    async def test_max_steps_target_is_part_of_checkpoint_identity(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            rows = self.rows("sft")
            service = Service()
            with patch("pytrio.ServiceClient", return_value=service):
                trainer = SFTTrainer(
                    args=self.config("sft", root), train_dataset=rows
                )
                await trainer.train(stop_after_step=1)

            config = self.config(
                "sft", root, resume=trainer.state.checkpoint_manifest_path
            )
            config.max_steps += 1
            with (
                patch("pytrio.ServiceClient") as remote,
                self.assertRaisesRegex(ValueError, "identity does not match"),
            ):
                SFTTrainer(args=config, train_dataset=rows)
            remote.assert_not_called()

    async def test_legacy_ppo_checkpoint_defaults_after_hash_validation(self):
        with tempfile.TemporaryDirectory() as root:
            rows = self.rows("ppo")
            root = Path(root)
            with patch("pytrio.ServiceClient", return_value=Service()):
                trainer = PPOTrainer(
                    args=self.config("ppo", root),
                    train_dataset=rows,
                    reward_fn=lambda **kw: 1,
                )
                await trainer.train(stop_after_step=1)
            payload = json.loads(Path(trainer.state.checkpoint_manifest_path).read_text())
            saved_rollout = payload["identity"]["config"]["rollout"]
            for name, value in (
                ("async_rollouts", False),
                ("rollout_prefetch_capacity", 1),
                ("max_policy_staleness", 0),
            ):
                self.assertEqual(saved_rollout.pop(name), value)

            path = root / "previous.json"

            def write_manifest(*, rehash=True):
                if rehash:
                    payload["identity_sha256"] = hashlib.sha256(
                        json.dumps(
                            payload["identity"], sort_keys=True,
                            ensure_ascii=False, allow_nan=False,
                        ).encode("utf-8")
                    ).hexdigest()
                path.write_text(json.dumps(payload), encoding="utf-8")

            def resume():
                return PPOTrainer(
                    args=self.config("ppo", root, resume=str(path)),
                    train_dataset=rows,
                    reward_fn=lambda **kw: 1,
                )

            write_manifest(rehash=False)
            with self.assertRaisesRegex(ValueError, "identity hash"):
                resume()
            write_manifest()
            self.assertEqual(resume()._checkpoint.loaded["state"]["global_step"], 1)
            saved_rollout["rollout_prefetch_capacity"] = 2
            write_manifest()
            with self.assertRaisesRegex(ValueError, "schedule is incomplete"):
                resume()

    async def test_async_ppo_checkpoint_inherits_mode_and_resumes_raw_cursor(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            rows = self.rows("ppo")
            service = Service()
            first_config = self.config("ppo", root)
            first_config.rollout.async_rollouts = True
            first_config.rollout.max_policy_staleness = 1

            with patch("pytrio.ServiceClient", return_value=service):
                first = PPOTrainer(
                    args=first_config,
                    train_dataset=rows,
                    reward_fn=lambda **kw: kw["row"]["reward"],
                )
                await first.train(stop_after_step=1)

            path = first.state.checkpoint_manifest_path
            payload = load_training_checkpoint(path)
            self.assertTrue(
                payload["identity"]["config"]["rollout"]["async_rollouts"]
            )
            self.assertEqual(payload["state"]["data_cursor"], 1)
            self.assertEqual(payload["runtime"]["_next_group"], 1)

            resumed = PPOTrainer(
                args=self.config("ppo", root, resume=path),
                train_dataset=rows,
                reward_fn=lambda **kw: kw["row"]["reward"],
            )
            self.assertEqual(resumed._rollout_schedule, (True, 1, 1))
            with patch("pytrio.ServiceClient", return_value=service):
                await resumed.train(stop_after_step=2)

            self.assertEqual(resumed.state.global_step, 2)
            self.assertEqual(resumed.state.data_cursor, 2)
            self.assertEqual(resumed._next_group, 2)
            self.assertEqual(service.samples[-1][0], rows[1]["messages"])
            self.assertEqual(service.samples[-1][1:], (1, 2))

    async def test_async_resume_at_saved_target_reuses_remote_checkpoint(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            rows = self.rows("ppo")[:1]
            service = Service()
            config = self.config("ppo", root, save_every=2)
            config.max_steps = 1
            config.rollout.async_rollouts = True
            config.rollout.max_policy_staleness = 1
            with patch("pytrio.ServiceClient", return_value=service):
                first = PPOTrainer(
                    args=config,
                    train_dataset=rows,
                    reward_fn=lambda **kw: kw["row"]["reward"],
                )
                state = await first.train(stop_after_step=1)

            manifest = load_training_checkpoint(state.checkpoint_manifest_path)
            actor_uri = manifest["components"]["actor"]["uri"]
            saved_client_count = len(service.saved)
            resumed_config = self.config(
                "ppo", root, resume=state.checkpoint_manifest_path, save_every=2
            )
            resumed_config.max_steps = 1
            resumed = PPOTrainer(
                args=resumed_config,
                train_dataset=rows,
                reward_fn=lambda **kw: kw["row"]["reward"],
            )
            with patch("pytrio.ServiceClient", return_value=service):
                await resumed.train()

            self.assertEqual(resumed.state.global_step, 1)
            self.assertEqual(resumed.state.data_cursor, 1)
            self.assertEqual(len(service.saved), saved_client_count)
            self.assertEqual(
                load_training_checkpoint(resumed.state.checkpoint_manifest_path)[
                    "components"
                ]["actor"]["uri"],
                actor_uri,
            )

    async def test_prefetch_completion_before_update_failure_keeps_manifest(self):
        from triotune.trainer.ppo.actor import PPOActor

        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            rows = self.rows("ppo")
            service = Service()
            first_config = self.config("ppo", root, save_every=3)
            first_config.rollout.async_rollouts = True
            first_config.rollout.max_policy_staleness = 1
            with patch("pytrio.ServiceClient", return_value=service):
                first = PPOTrainer(
                    args=first_config,
                    train_dataset=rows,
                    reward_fn=lambda **kw: kw["row"]["reward"],
                )
                await first.train(stop_after_step=1)

            manifest_path = Path(first.state.checkpoint_manifest_path)
            original_manifest = manifest_path.read_bytes()
            previous = load_training_checkpoint(manifest_path)
            previous_usage = previous["runtime"]["_sample_input_tokens"]
            resumed = PPOTrainer(
                args=self.config("ppo", root, resume=str(manifest_path), save_every=3),
                train_dataset=rows,
                reward_fn=lambda **kw: kw["row"]["reward"],
            )
            prefetch_completed = asyncio.Event()
            original_collect = resumed._collect_prefetched
            collected_batches = 0

            async def signal_after_prefetch(*args, **kwargs):
                nonlocal collected_batches
                batch = await original_collect(*args, **kwargs)
                collected_batches += 1
                if collected_batches == 2:
                    prefetch_completed.set()
                return batch

            async def fail_update_after_prefetch(actor, batch, **kwargs):
                await prefetch_completed.wait()
                raise ConnectionError("optimizer result is unknown")

            resumed._collect_prefetched = signal_after_prefetch
            with (
                patch("pytrio.ServiceClient", return_value=service),
                patch.object(PPOActor, "update", new=fail_update_after_prefetch),
                self.assertRaisesRegex(ConnectionError, "result is unknown"),
            ):
                await resumed.train()

            self.assertTrue(prefetch_completed.is_set())
            self.assertEqual(collected_batches, 2)
            self.assertEqual(manifest_path.read_bytes(), original_manifest)
            self.assertEqual(
                load_training_checkpoint(manifest_path)["state"]["global_step"], 1
            )
            self.assertEqual(resumed.state.data_cursor, 1)
            self.assertEqual(resumed._sample_input_tokens, previous_usage)
            self.assertTrue(resumed._async_update_failed)

    async def test_async_checkpoint_rejects_mode_conflict_and_invalid_schedule(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            rows = self.rows("ppo")
            config = self.config("ppo", root)
            config.rollout.async_rollouts = True
            config.rollout.max_policy_staleness = 1
            with patch("pytrio.ServiceClient", return_value=Service()):
                trainer = PPOTrainer(
                    args=config,
                    train_dataset=rows,
                    reward_fn=lambda **kw: kw["row"]["reward"],
                )
                await trainer.train(stop_after_step=1)

            path = Path(trainer.state.checkpoint_manifest_path)
            with patch("pytrio.ServiceClient") as remote:
                mismatch = self.config("ppo", root, resume=str(path))
                mismatch.rollout.async_rollouts = False
                with self.assertRaisesRegex(ValueError, "saved async_rollouts=True"):
                    PPOTrainer(
                        args=mismatch,
                        train_dataset=rows,
                        reward_fn=lambda **kw: kw["row"]["reward"],
                    )
                remote.assert_not_called()

            payload = json.loads(path.read_text(encoding="utf-8"))
            saved_rollout = payload["identity"]["config"]["rollout"]
            saved_rollout["rollout_prefetch_capacity"] = 2
            payload["identity_sha256"] = hashlib.sha256(
                json.dumps(
                    payload["identity"],
                    sort_keys=True,
                    ensure_ascii=False,
                    allow_nan=False,
                ).encode("utf-8")
            ).hexdigest()
            malformed = root / "invalid-schedule.json"
            malformed.write_text(json.dumps(payload), encoding="utf-8")
            with patch("pytrio.ServiceClient") as remote:
                with self.assertRaisesRegex(ValueError, "schedule is invalid"):
                    PPOTrainer(
                        args=self.config("ppo", root, resume=str(malformed)),
                        train_dataset=rows,
                        reward_fn=lambda **kw: kw["row"]["reward"],
                    )
                remote.assert_not_called()

    async def _async_ppo_resume_at_step_one(self, root):
        """Create a complete asynchronous PPO checkpoint and restore its trainer."""

        root = Path(root)
        rows = self.rows("ppo")
        service = Service()
        config = self.config("ppo", root)
        config.rollout.async_rollouts = True
        config.rollout.max_policy_staleness = 1
        with patch("pytrio.ServiceClient", return_value=service):
            first = PPOTrainer(
                args=config,
                train_dataset=rows,
                reward_fn=lambda **kw: kw["row"]["reward"],
            )
            await first.train(stop_after_step=1)

        manifest = Path(first.state.checkpoint_manifest_path)
        previous_manifest = manifest.read_bytes()
        resumed = PPOTrainer(
            args=self.config("ppo", root, resume=str(manifest)),
            train_dataset=rows,
            reward_fn=lambda **kw: kw["row"]["reward"],
        )
        return service, resumed, manifest, previous_manifest

    async def test_async_critic_save_failure_keeps_previous_manifest(self):
        from triotune.trainer.ppo.critic import PyTRIOCritic
        from triotune.trainer.rl_trainer import save_checkpoint_async

        with tempfile.TemporaryDirectory() as root:
            service, resumed, manifest, previous = (
                await self._async_ppo_resume_at_step_one(root)
            )
            actor_saved = asyncio.Event()

            async def save_actor_before_critic(*args, **kwargs):
                result = await save_checkpoint_async(*args, **kwargs)
                actor_saved.set()
                return result

            async def fail_critic_save(critic, step, *, final=False):
                await actor_saved.wait()
                raise RuntimeError("critic save failed")

            with (
                patch("pytrio.ServiceClient", return_value=service),
                patch(
                    "triotune.trainer.rl_trainer.save_checkpoint_async",
                    new=save_actor_before_critic,
                ),
                patch.object(
                    PyTRIOCritic, "save_checkpoint", new=fail_critic_save
                ),
                self.assertRaisesRegex(RuntimeError, "critic save failed"),
            ):
                await resumed.train(stop_after_step=2)

            self.assertEqual(manifest.read_bytes(), previous)
            self.assertEqual(
                load_training_checkpoint(manifest)["state"]["global_step"], 1
            )
            self.assertFalse((Path(root) / "ppo-step-00000002.json").exists())

    async def test_async_sampler_and_accounting_failures_keep_previous_manifest(self):
        from contextlib import ExitStack

        from triotune.utils.metrics import MetricsAPI

        for failure in ("sampler", "accounting"):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as root:
                service, resumed, manifest, previous = (
                    await self._async_ppo_resume_at_step_one(root)
                )
                with ExitStack() as stack:
                    stack.enter_context(
                        patch("pytrio.ServiceClient", return_value=service)
                    )
                    if failure == "sampler":

                        def sampler_due(step, *, final=False):
                            return step == 2

                        async def fail_sampler_save(*args, **kwargs):
                            raise RuntimeError("sampler export failed")

                        stack.enter_context(
                            patch.object(
                                resumed._sampler_checkpoint, "due", sampler_due
                            )
                        )
                        stack.enter_context(
                            patch.object(
                                resumed._sampler_checkpoint,
                                "save_async",
                                fail_sampler_save,
                            )
                        )
                        expected_error = "sampler export failed"
                        exception_type = RuntimeError
                    else:
                        publish = MetricsAPI.publish

                        def fail_accounting(
                            metrics_api, values, *, step, exclude=None
                        ):
                            if step == 2 and "usage/sample_input_tokens" in values:
                                raise OSError("usage accounting failed")
                            return publish(
                                metrics_api, values, step=step, exclude=exclude
                            )

                        stack.enter_context(
                            patch.object(MetricsAPI, "publish", fail_accounting)
                        )
                        expected_error = "usage accounting failed"
                        exception_type = OSError

                    with self.assertRaisesRegex(exception_type, expected_error):
                        await resumed.train(stop_after_step=2)

                self.assertEqual(manifest.read_bytes(), previous)
                self.assertEqual(
                    load_training_checkpoint(manifest)["state"]["global_step"], 1
                )
                self.assertFalse((Path(root) / "ppo-step-00000002.json").exists())

    async def test_async_atomic_publish_failure_keeps_previous_manifest(self):
        import os

        with tempfile.TemporaryDirectory() as root:
            service, resumed, manifest, previous = (
                await self._async_ppo_resume_at_step_one(root)
            )
            link = os.link
            target = Path(root) / "ppo-step-00000002.json"

            def fail_step_two_manifest(source, destination):
                if Path(destination) == target:
                    raise OSError("manifest replacement failed")
                return link(source, destination)

            with (
                patch("pytrio.ServiceClient", return_value=service),
                patch(
                    "triotune.utils.checkpoint.os.link",
                    side_effect=fail_step_two_manifest,
                ),
                self.assertRaisesRegex(OSError, "manifest replacement failed"),
            ):
                await resumed.train(stop_after_step=2)

            self.assertEqual(manifest.read_bytes(), previous)
            self.assertEqual(
                load_training_checkpoint(manifest)["state"]["global_step"], 1
            )
            self.assertFalse(target.exists())
            self.assertFalse(list(Path(root).glob(".state-*")))

    async def test_legacy_reporting_checkpoint_resumes_after_field_rename(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            rows = self.rows("sft")
            service = Service()
            with patch("pytrio.ServiceClient", return_value=service):
                trainer = SFTTrainer(
                    args=self.config("sft", root),
                    train_dataset=rows,
                )
                await trainer.train(stop_after_step=1)

            payload = json.loads(
                Path(trainer.state.checkpoint_manifest_path).read_text()
            )
            identity_config = payload["identity"]["config"]
            identity_config["logging_step"] = identity_config.pop(
                "logging_steps"
            )
            payload["identity_sha256"] = hashlib.sha256(
                json.dumps(
                    payload["identity"],
                    sort_keys=True,
                    ensure_ascii=False,
                    allow_nan=False,
                ).encode("utf-8")
            ).hexdigest()
            payload["reporting"].pop("_histogram_window")
            legacy_path = root / "legacy-reporting.json"
            legacy_path.write_text(json.dumps(payload), encoding="utf-8")

            config = self.config("sft", root, resume=str(legacy_path))
            with patch("pytrio.ServiceClient", return_value=service):
                resumed = SFTTrainer(args=config, train_dataset=rows)

            self.assertEqual(resumed.state.global_step, 1)
            self.assertEqual(resumed._metrics_api._histogram_window, {})

    async def test_failed_remote_save_keeps_previous_manifest(self):
        with (
            tempfile.TemporaryDirectory() as root,
            patch("pytrio.ServiceClient", return_value=Service()) as service,
        ):
            trainer, owner = await self.make("sft", self.config("sft", root))
            await self.train("sft", owner, stop=1)
            original = Path(trainer.state.checkpoint_manifest_path).read_bytes()
            service.return_value.fail_save = True
            with self.assertRaisesRegex(RuntimeError, "save failed"):
                await trainer._save_state()
            self.assertEqual(
                Path(trainer.state.checkpoint_manifest_path).read_bytes(), original
            )

    async def test_metric_failure_does_not_publish_a_partial_dpo_boundary(self):
        with (
            tempfile.TemporaryDirectory() as root,
            patch("pytrio.ServiceClient", return_value=Service()),
        ):
            trainer, owner = await self.make("dpo", self.config("dpo", root))
            with (
                patch.object(
                    trainer._metrics_api,
                    "record",
                    side_effect=OSError("metric write failed"),
                ),
                self.assertRaisesRegex(OSError, "metric write failed"),
            ):
                await self.train("dpo", owner)
            self.assertIsNone(trainer.state.checkpoint_manifest_path)
            self.assertFalse(list(Path(root).glob("*.json")))

    async def test_interrupted_boundary_replays_pending_evaluation(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            full_service, split_service = Service(), Service()
            config = self.config("ppo", root / "full")
            config.eval_steps = 1
            with patch("pytrio.ServiceClient", return_value=full_service):
                full, owner = await self.make("ppo", config)
                await self.train("ppo", owner)
            config = self.config("ppo", root / "split")
            config.eval_steps = 1
            with patch("pytrio.ServiceClient", return_value=split_service):
                head, owner = await self.make("ppo", config)
                save = head._checkpoint.remote_saved

                def interrupted(trainer):
                    save(trainer)
                    raise ConnectionError("interrupted before scheduled evaluation")

                with (
                    patch.object(
                        head._checkpoint, "remote_saved", side_effect=interrupted
                    ),
                    self.assertRaises(ConnectionError),
                ):
                    await self.train("ppo", owner)
                path = head.state.checkpoint_manifest_path
                self.assertEqual(
                    load_training_checkpoint(path)["runtime"]["_last_eval_step"], 0
                )
                config = self.config("ppo", root / "split", resume=path)
                config.eval_steps = 1
                resumed, owner = await self.make("ppo", config)
                await self.train("ppo", owner)
            self.assertEqual(full_service.samples, split_service.samples)
            self.assert_client_equal(full_service.clients[0], split_service.clients[2])
            self.assertEqual(
                full.state.metrics["usage/train_tokens_total"],
                resumed.state.metrics["usage/train_tokens_total"],
            )

    async def test_atomic_local_publish_failure_retains_last_complete_record(self):
        with (
            tempfile.TemporaryDirectory() as root,
            patch("pytrio.ServiceClient", return_value=Service()),
        ):
            trainer, owner = await self.make("sft", self.config("sft", root))
            await self.train("sft", owner, stop=1)
            path = Path(trainer.state.checkpoint_manifest_path)
            original = path.read_bytes()
            with (
                patch(
                    "triotune.utils.checkpoint.os.replace",
                    side_effect=OSError("disk unavailable"),
                ),
                self.assertRaises(OSError),
            ):
                trainer._checkpoint.publish(trainer)
            self.assertEqual(path.read_bytes(), original)
            self.assertFalse(list(Path(root).glob(".state-*")))

    def test_reporting_window_resumes_without_flushing_a_partial_window(self):
        from unittest.mock import Mock

        full_run, head_run, tail_run = Mock(), Mock(), Mock()
        full = MetricsAPI(full_run, logging_steps=3)
        head = MetricsAPI(head_run, logging_steps=3)
        for api in (full, head):
            api.record(
                {"train/loss": 1.0, "reward/mean": 1.0, "reward/std": 0.2},
                step=1,
                histograms={"train/length": [1, 2]},
            )
        state = json.loads(json.dumps(head.state_dict()))
        head.finish(flush=False)
        head_run.log.assert_not_called()
        tail = MetricsAPI(tail_run, logging_steps=3)
        tail.load_state_dict(state)
        for api in (full, tail):
            api.record(
                {"train/loss": 3.0, "reward/mean": 2.0, "reward/std": 0.4},
                step=2,
                histograms={"train/length": [3]},
            )
            api.record(
                {"train/loss": 5.0, "reward/mean": 3.0, "reward/std": 0.6},
                step=3,
                histograms={"train/length": [4, 5]},
            )
        self.assertEqual(full_run.log.call_args, tail_run.log.call_args)
        self.assertEqual(
            full_run.log_histogram.call_args,
            tail_run.log_histogram.call_args,
        )

        legacy_state = dict(state)
        legacy_state.pop("_histogram_window")
        legacy = MetricsAPI(Mock(), logging_steps=3)
        legacy.load_state_dict(legacy_state)
        self.assertEqual(legacy._histogram_window, {})

    def test_metrics_api_accepts_deprecated_logging_step_keyword(self):
        with self.assertWarns(DeprecationWarning):
            api = MetricsAPI(logging_step=3)
        self.assertEqual(api._logging_steps, 3)

    async def test_one_shot_source_rejected_before_remote_work(self):
        with (
            tempfile.TemporaryDirectory() as root,
            patch("pytrio.ServiceClient") as remote,
        ):
            with self.assertRaisesRegex(ValueError, "random-access"):
                SFTTrainer(
                    args=self.config("sft", root), train_dataset=iter(self.rows("sft"))
                )
            remote.assert_not_called()

    def test_rng_roundtrip_and_data_order_identity(self):
        state = capture_rng()
        expected = (random.random(), np.random.random(), torch.rand(2))
        restore_rng(json.loads(json.dumps(state)))
        actual = (random.random(), np.random.random(), torch.rand(2))
        self.assertEqual(expected[:2], actual[:2])
        torch.testing.assert_close(expected[2], actual[2], rtol=0, atol=0)
        self.assertNotEqual(dataset_identity([1, 2]), dataset_identity([2, 1]))

    def test_calculator_manifest_paths_follow_experiment_location(self):
        from examples.agent.calculator.train import load_experiment

        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "experiment.yaml"
            path.write_text(
                "trainer:\n  model: {name: policy}\n  checkpoint:\n"
                "    state_dir: states\n    resume_from: states/previous.json\n"
            )
            config, *_ = load_experiment(path)
            self.assertEqual(config.checkpoint.state_dir, str(Path(root) / "states"))
            self.assertEqual(
                config.checkpoint.resume_from, str(Path(root) / "states/previous.json")
            )

    async def test_complete_mode_rejects_manual_steps_without_a_data_cursor(self):
        with (
            tempfile.TemporaryDirectory() as root,
            patch("pytrio.ServiceClient", return_value=Service()),
        ):
            trainer, _ = await self.make("sft", self.config("sft", root))
            with self.assertRaisesRegex(ValueError, "manual step"):
                await trainer.step(self.rows("sft")[:1])
            self.assertEqual(trainer._client.steps, 0)


if __name__ == "__main__":
    unittest.main()
