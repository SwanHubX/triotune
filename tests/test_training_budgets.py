"""Audit raw-row budgets through each trainer's real update entry point."""

import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import test_agent_opd as agent_opd_support
import test_checkpoint_resume as resume_support
from checkpoint_test_support import Service
from recipes.calculator_agent import calculator_workflow
from test_opd_trainer import _Service

from triotune import PPOTrainer
from triotune.agentrl import AgentConfig, AgentOPDTrainingLoop, AgentTrainingLoop
from triotune.trainer import DPOTrainer, OPDTrainer, SFTTrainer


class IterableRows:
    def __init__(self, rows):
        self.rows = rows

    def __iter__(self):
        return iter(self.rows)


class TrainingBudgetTests(unittest.IsolatedAsyncioTestCase):
    def service(self, kind):
        if kind == "agent_opd":
            service = _Service()
            service.teacher_values = {"teacher": -0.5}
            return service
        return Service(agent=kind == "agent")

    def make(
        self,
        kind,
        root,
        *,
        epochs=None,
        max_steps=None,
        count=5,
        source="sized",
        async_rollouts=False,
        on_system_failure="raise",
    ):
        helper = resume_support.ResumeTests()
        base_kind = "opd" if kind == "agent_opd" else kind
        config = helper.config(base_kind, root)
        config.epochs, config.max_steps, config.batch_size = epochs, max_steps, 2
        config.checkpoint.state_dir = None
        config.checkpoint.save_every = 0
        config.evaluation.before_train = config.evaluation.after_train = False
        config.evaluation.steps = 0
        config.output.enabled = False
        if kind == "ppo":
            config.rollout.async_rollouts = async_rollouts
            config.rollout.max_policy_staleness = int(async_rollouts)
        template = helper.rows("agent" if kind == "agent_opd" else kind)
        raw_rows = [dict(template[index % len(template)]) for index in range(count)]
        rows = (
            raw_rows
            if source == "sized"
            else IterableRows(raw_rows)
            if source == "iterable"
            else iter(raw_rows)
        )
        trainer = {
            "sft": SFTTrainer,
            "dpo": DPOTrainer,
            "opd": OPDTrainer,
            "ppo": PPOTrainer,
            "agent": PPOTrainer,
            "agent_opd": OPDTrainer,
        }[kind](args=config, train_dataset=rows)
        if kind == "ppo":
            trainer.reward_fn = lambda **kw: kw["row"]["reward"]
        owner = trainer
        if kind in {"agent", "agent_opd"}:
            owner = (AgentTrainingLoop if kind == "agent" else AgentOPDTrainingLoop)(
                trainer,
                calculator_workflow(),
                config=AgentConfig(
                    async_rollouts=async_rollouts,
                    max_policy_staleness=int(async_rollouts),
                    on_system_failure=on_system_failure,
                ),
            )
        if kind == "agent_opd":

            async def snapshot(**kwargs):
                return agent_opd_support.FullAgentLoopTests.policy(
                    trainer.state.behavior_policy_version
                )

            trainer.create_sampling_snapshot = snapshot
        trainer._run_reporter.stream = io.StringIO()
        owner._run_reporter.stream = io.StringIO()
        batches = []
        if kind in {"agent", "agent_opd"}:
            original = owner.workflow.collect

            async def collect(rows, *args, **kwargs):
                batches.append(len(rows))
                return await original(rows, *args, **kwargs)

            owner.workflow.collect = collect
        elif kind == "ppo":
            original = trainer._collect_rollout_groups

            async def collect_groups(rows, *args, **kwargs):
                result = await original(rows, *args, **kwargs)
                if result[-1]:
                    batches.append(result[-1])
                return result

            trainer._collect_rollout_groups = collect_groups
        else:
            method = (
                "_submit_step"
                if kind == "sft"
                else "step_async"
                if kind == "dpo"
                else "_step_async"
            )
            original = getattr(trainer, method)

            async def update(rows, *args, **kwargs):
                batches.append(len(rows))
                return await original(rows, *args, **kwargs)

            setattr(trainer, method, update)
        return trainer, owner, batches

    async def run_training(self, kind, owner):
        method = owner.train_async if kind in {"dpo", "opd"} else owner.train
        return await method()

    async def test_ppo_103_rows_keep_three_group_tail_with_four_minibatches(self):
        for asynchronous in (False, True):
            with self.subTest(asynchronous=asynchronous), tempfile.TemporaryDirectory() as root:
                trainer, owner, batches = self.make(
                    "ppo", root, epochs=1, count=103, async_rollouts=asynchronous,
                )
                trainer.args.batch_size = 4
                trainer.args.num_generations = 2
                trainer.args.ppo_n_minibatches = 4
                trainer.args.critic_n_minibatches = 8
                trainer.args.critic_update_epochs = 3
                service = self.service("ppo")
                with patch("pytrio.ServiceClient", return_value=service):
                    state = await self.run_training("ppo", owner)
                self.assertEqual(batches, [4] * 25 + [3])
                self.assertEqual((state.global_step, state.data_cursor), (26, 103))
                self.assertEqual(state.optimizer_steps, (25 * 4 + 3) * 2)
                self.assertEqual(state.critic_optimizer_steps, (25 * 8 + 6) * 3)
                self.assertEqual(state.metrics["actor/minibatches"], 3)
                self.assertEqual(state.metrics["critic/minibatches"], 6)

    async def test_all_algorithms_keep_tails_and_honor_epoch_or_step_budgets(self):
        for kind in ("sft", "dpo", "opd", "ppo", "agent", "agent_opd"):
            for source in ("sized", "iterable"):
                for epochs, max_steps, expected in (
                    (None, None, [2, 2, 1]),
                    (1, 20, [2, 2, 1]),
                    (2, 1, [2, 2, 1, 2, 2, 1]),
                    (None, 5, [2, 2, 1, 2, 2]),
                ):
                    with (
                        self.subTest(
                            kind=kind, source=source, epochs=epochs, max_steps=max_steps
                        ),
                        tempfile.TemporaryDirectory() as root,
                    ):
                        service = self.service(kind)
                        with patch("pytrio.ServiceClient", return_value=service):
                            _trainer, owner, batches = self.make(
                                kind,
                                Path(root),
                                epochs=epochs,
                                max_steps=max_steps,
                                source=source,
                            )
                            state = await self.run_training(kind, owner)
                        self.assertEqual(state.global_step, len(expected))
                        if (
                            source == "sized"
                            or epochs is not None
                            or max_steps is not None
                        ):
                            self.assertEqual(state.data_cursor, sum(expected))
                        self.assertEqual(batches, expected)
                        if kind == "ppo":
                            self.assertGreater(state.optimizer_steps, state.global_step)

    async def test_one_shot_inputs_meet_target_or_report_requested_and_completed_steps(
        self,
    ):
        for kind in ("sft", "dpo", "opd", "ppo", "agent", "agent_opd"):
            for target in (2, 4):
                with (
                    self.subTest(kind=kind, target=target),
                    tempfile.TemporaryDirectory() as root,
                ):
                    service = self.service(kind)
                    with patch("pytrio.ServiceClient", return_value=service):
                        trainer, owner, _batches = self.make(
                            kind, Path(root), max_steps=target, source="one-shot"
                        )
                        if target == 2:
                            self.assertEqual(
                                (await self.run_training(kind, owner)).global_step, 2
                            )
                        else:
                            with self.assertRaisesRegex(
                                ValueError, "target 4, completed 3"
                            ):
                                await self.run_training(kind, owner)
                            self.assertEqual(trainer.state.global_step, 3)

    async def test_empty_one_shot_inputs_report_zero_completed_steps(self):
        for kind in ("sft", "dpo", "opd", "ppo", "agent", "agent_opd"):
            with (
                self.subTest(kind=kind),
                tempfile.TemporaryDirectory() as root,
                patch("pytrio.ServiceClient", return_value=self.service(kind)),
            ):
                _, owner, _ = self.make(
                    kind, Path(root), count=0, max_steps=2, source="one-shot"
                )
                with self.assertRaisesRegex(ValueError, "target 2, completed 0"):
                    await self.run_training(kind, owner)

    async def test_sft_matches_documented_103_row_budgets(self):
        for epochs, max_steps, steps, rows in (
            (None, None, 26, 103),
            (1, None, 26, 103),
            (1, 201, 26, 103),
            (None, 201, 201, 797),
            (None, 34, 34, 135),
        ):
            with (
                self.subTest(epochs=epochs, max_steps=max_steps),
                tempfile.TemporaryDirectory() as root,
            ):
                with patch("pytrio.ServiceClient", return_value=Service()):
                    trainer, owner, batches = self.make(
                        "sft", Path(root), epochs=epochs, max_steps=max_steps, count=103
                    )
                    trainer.args.batch_size = 4
                    state = await self.run_training("sft", owner)
                self.assertEqual((state.global_step, state.data_cursor), (steps, rows))
                self.assertEqual(sum(batches), rows)
                self.assertEqual(batches[25], 3)

    async def test_async_rollouts_replay_sized_and_unknown_length_sources(self):
        for kind in ("ppo", "agent"):
            for source in ("sized", "iterable"):
                with (
                    self.subTest(kind=kind, source=source),
                    tempfile.TemporaryDirectory() as root,
                ):
                    with patch("pytrio.ServiceClient", return_value=self.service(kind)):
                        _trainer, owner, batches = self.make(
                            kind,
                            Path(root),
                            max_steps=5,
                            source=source,
                            async_rollouts=True,
                        )
                        state = await self.run_training(kind, owner)
                    self.assertEqual((state.global_step, state.data_cursor), (5, 9))
                    self.assertEqual(batches[:5], [2, 2, 1, 2, 2])

    async def test_ppo_stops_after_one_epoch_without_informative_groups(self):
        for source in ("sized", "iterable"):
            for asynchronous in (False, True):
                with (
                    self.subTest(source=source, asynchronous=asynchronous),
                    tempfile.TemporaryDirectory() as root,
                ):
                    with patch(
                        "pytrio.ServiceClient", return_value=self.service("ppo")
                    ):
                        trainer, owner, _batches = self.make(
                            "ppo",
                            Path(root),
                            max_steps=5,
                            source=source,
                            async_rollouts=asynchronous,
                        )
                        trainer.args.dynamic_sampling = True
                        trainer.args.max_empty_batches = 100
                        trainer.reward_fn = lambda **kwargs: 0.0
                        with self.assertRaisesRegex(
                            ValueError, "no trainable (update|rollout) in epoch 1"
                        ):
                            await self.run_training("ppo", owner)
                    self.assertEqual(
                        (trainer.state.global_step, trainer.state.data_cursor), (0, 5)
                    )

    async def test_agent_filtered_tail_advances_cursor_and_next_empty_epoch_stops(self):
        for source in ("sized", "iterable"):
            for asynchronous in (False, True):
                with (
                    self.subTest(source=source, asynchronous=asynchronous),
                    tempfile.TemporaryDirectory() as root,
                ):
                    with patch(
                        "pytrio.ServiceClient", return_value=self.service("agent")
                    ):
                        trainer, owner, _batches = self.make(
                            "agent",
                            Path(root),
                            max_steps=5,
                            source=source,
                            async_rollouts=asynchronous,
                            on_system_failure="drop_group",
                        )
                        # Scoring alone retains valid episodes. Mark the final
                        # task of pass one, then all of pass two as failed.
                        trainer.args.max_empty_batches = 100
                        original = owner.workflow.runner.run
                        seen = 0

                        async def run(row, *args, _original=original, **kwargs):
                            nonlocal seen
                            seen += 1
                            index = seen
                            episode = await _original(row, *args, **kwargs)
                            if index >= 5:
                                episode.status, episode.score = "sampling_failure", None
                            return episode

                        owner.workflow.runner.run = run
                        with self.assertRaisesRegex(
                            ValueError, "no trainable (update|rollout) in epoch 2"
                        ):
                            await self.run_training("agent", owner)
                    self.assertEqual(
                        (trainer.state.global_step, trainer.state.data_cursor), (2, 10)
                    )
