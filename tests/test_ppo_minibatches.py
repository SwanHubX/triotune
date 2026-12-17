"""PPO partitions use active samples and preflight both optimizer inputs."""

import unittest
import warnings
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import torch
from test_ppo_critic import Service
from test_ppo_family import raw_config, trajectory

from triotune import PPOConfig, PPOTrainer
from triotune.trainer.ppo import PPOActor, PyTRIOCritic, prepare_advantages
from triotune.trainer.ppo.actor import minibatches
from triotune.trainer.ppo.datum import batch_datums
from triotune.trainer.ppo.loss import make_loss_fn
from triotune.trainer.ppo.minibatch import MinibatchPartition, plan_minibatches


class MinibatchTests(unittest.TestCase):
    def test_clamped_groups_preserve_frozen_rows_and_prompt_mean(self):
        ts = [trajectory(1, "a"), trajectory(3, "a"), trajectory(5, "b"),
              trajectory(99, "masked")]
        config = raw_config(loss_aggregation="prompt_mean")
        batch = prepare_advantages(ts, config)
        batch.masks[-1] = [False, False]
        chunks = list(minibatches(batch, 4))
        self.assertEqual([len(c.trajectories) for c in chunks], [2, 1])
        self.assertEqual([c.prompt_mean_scale for c in chunks], [1, 1])
        losses = []
        for chunk in chunks:
            for t, adv, prox, weight in zip(
                chunk.trajectories, chunk.advantages, chunk.proximal_logprobs,
                chunk.loss_weights, strict=True,
            ):
                index = ts.index(t)
                self.assertIs(adv, batch.advantages[index])
                self.assertIs(prox, batch.proximal_logprobs[index])
                self.assertEqual(weight, batch.loss_weights[index])
            tensors = [torch.tensor([0., -1., -1.], requires_grad=True)
                       for _ in chunk.trajectories]
            loss, _ = make_loss_fn(chunk, config)(batch_datums(chunk), tensors)
            losses.append(loss.item())
        self.assertAlmostEqual(np.mean(losses), -3.5)

    def test_zero_active_groups_and_invalid_counts_are_diagnosed(self):
        batch = prepare_advantages([trajectory()], raw_config())
        for count in (0, -1, True, 1.5):
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, "positive integer"):
                list(minibatches(batch, count))
        batch.masks[0] = [False, False]
        with self.assertRaisesRegex(ValueError, "no active prompt groups"):
            list(minibatches(batch, 4))

    def test_oversized_config_warns_but_positive_counts_remain_legal(self):
        # assertWarns scans sys.modules and can import optional Transformers
        # vision backends through their lazy module aliases during discovery.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UserWarning)
            config = PPOConfig(batch_size=2, ppo_n_minibatches=4)
        self.assertTrue(any(
            issubclass(item.category, UserWarning)
            and "actor.ppo_n_minibatches=4" in str(item.message)
            for item in caught
        ))
        self.assertEqual(config.ppo_n_minibatches, 4)
        with self.assertRaisesRegex(ValueError, "must equal"):
            PPOConfig(batch_size=2, num_generations=2, critic_n_minibatches=5)

    def test_legacy_count_follows_shared_count_or_requires_equality(self):
        for legacy in ({}, {"critic": {"n_minibatches": None}}, {"critic_n_minibatches": None}):
            config = PPOConfig(batch_size=4, ppo_n_minibatches=2, **legacy)
            self.assertIsNone(config.critic.n_minibatches)
        for legacy in ({"critic": {"n_minibatches": 2}}, {"critic_n_minibatches": 2}):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", DeprecationWarning)
                PPOConfig(batch_size=4, ppo_n_minibatches=2, **legacy)
            self.assertTrue(any(
                issubclass(item.category, DeprecationWarning)
                and "critic.n_minibatches is deprecated" in str(item.message)
                for item in caught
            ))
        for value in (0, -1, True, 1.5, 3):
            with self.subTest(value=value), patch("pytrio.ServiceClient") as remote:
                with self.assertRaises(ValueError):
                    PPOConfig(ppo_n_minibatches=2, critic={"n_minibatches": value})
                remote.assert_not_called()

    def test_plan_rejects_split_missing_duplicate_and_empty_groups(self):
        ts = [trajectory(group="a"), trajectory(group="a"), trajectory(group="b")]
        masks = [[True, True] for _ in ts]
        plan = plan_minibatches(ts, masks, 2)
        self.assertEqual([part.indices for part in plan.partitions], [(0, 1), (2,)])
        invalid = (
            (MinibatchPartition(("a",), (0,)), plan.partitions[1]),
            (plan.partitions[0], plan.partitions[0]),
            (plan.partitions[0], MinibatchPartition((), ())),
            (plan.partitions[0],),
        )
        for parts in invalid:
            with self.subTest(parts=parts), self.assertRaises(ValueError):
                replace(plan, partitions=parts).validate(ts, masks, 2)

    def test_constant_component_does_not_require_other_components_decay_horizon(self):
        config = PPOConfig(
            epochs=1,
            optimizer={"scheduler": {"type": "linear"}},
            critic={"optimizer": {"scheduler": {"type": "constant"}}},
        )
        # The trainer resolves the decaying component's horizon with its data.
        # A constant component receives None and must not re-resolve its peer.
        self.assertIsNone(PyTRIOCritic(None, config, (1, 0))._lr_total_steps)
        config.optimizer.scheduler.type = "constant"
        config.critic.optimizer.scheduler.type = "linear"
        self.assertIsNone(PPOActor(None, config)._lr_total_steps)

    def test_critic_zero_active_rows_and_invalid_counts_are_diagnosed(self):
        critic = PyTRIOCritic(None, PPOConfig(), (1, 0))
        ts = [trajectory(values=[0, 0, 0])]
        with self.assertRaisesRegex(ValueError, "no active trajectories"):
            critic.validate_update(ts, [[1, 1]], [[False, False]])
        for count in (0, -1, True, 1.5):
            critic.config.critic_n_minibatches = count
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, "integer"):
                critic.validate_update(ts, [[1, 1]], [[True, True]])


class MinibatchUpdateTests(unittest.IsolatedAsyncioTestCase):
    async def test_custom_critic_keeps_legacy_validation_and_explicit_plan_support(self):
        class LegacyCritic:
            def __init__(self):
                self.validated = self.updated = None

            async def compute_values(self, trajectories):
                return [[0.0] * (len(t.completion_tokens) + 1) for t in trajectories]

            def validate_update(self, trajectories, returns, masks):
                self.validated = list(trajectories)

            async def update(self, trajectories, returns, masks):
                self.updated = list(trajectories)
                return {"critic/loss": 0.0}

        class PlannedCritic(LegacyCritic):
            async def update(self, trajectories, returns, masks, *, partitions):
                self.partitions = partitions
                return await super().update(trajectories, returns, masks)

        class PositionalCritic(LegacyCritic):
            async def update(self, trajectories, returns, masks, *partitions):
                return await super().update(trajectories, returns, masks)

        for critic_type, count in (
            (LegacyCritic, 1),
            (LegacyCritic, 2),
            (PositionalCritic, 2),
            (PlannedCritic, 2),
        ):
            with self.subTest(critic=critic_type.__name__, count=count):
                critic, client = critic_type(), Service().actor
                trainer = PPOTrainer(
                    "test-model", PPOConfig(batch_size=2, ppo_n_minibatches=count),
                    critic=critic, training_client=client,
                )
                trajectories = [trajectory(group="a"), trajectory(group="b")]
                if critic_type is not PlannedCritic and count == 2:
                    # A legacy update cannot preserve multiple optimizer boundaries.
                    with self.assertRaisesRegex(ValueError, "must accept partitions"):
                        await trainer.step(trajectories)
                    self.assertIsNone(critic.updated)
                    self.assertEqual(client.version, 0)
                else:
                    await trainer.step(trajectories)
                    self.assertEqual(critic.validated, trajectories)
                    self.assertEqual(critic.updated, trajectories)
                    if count == 2:
                        self.assertEqual(len(critic.partitions.partitions), 2)
                await trainer.close()

    async def test_real_updates_use_the_same_members_and_one_plan(self):
        for backend in ("custom", "native"):
            for counts in ((4, 4, 4, 4), (3, 1, 2, 4)):
                with self.subTest(backend=backend, counts=counts):
                    service = Service()
                    config = PPOConfig(
                        batch_size=4, ppo_n_minibatches=2,
                        update_epochs=2, critic_update_epochs=3,
                        loss_backend=backend, adv_norm=None,
                    )
                    ts = [trajectory(group=str(group), n=1 + group * 4 + answer)
                          for group, count in enumerate(counts) for answer in range(count)]
                    expected = [ts[:sum(counts[:2])], ts[sum(counts[:2]):]]
                    expected_tokens = [[t.prompt_tokens + t.completion_tokens for t in chunk]
                                       for chunk in expected]
                    trainer = PPOTrainer("test-model", config, service_client=service)
                    with patch("triotune.trainer.rl_trainer.plan_minibatches", wraps=plan_minibatches) as planner:
                        stats = await trainer.step(ts)
                    self.assertEqual(planner.call_count, 1)
                    actor_data = [call[1] for call in service.actor.calls
                                  if call[0] in {"custom", "native"}]
                    critic_data = [call[1] for call in service.critic.calls if call[0] == "custom"]
                    self.assertEqual(len(actor_data), 4)
                    self.assertEqual(len(critic_data), 6)
                    for index, data in enumerate(actor_data):
                        # Actor datums omit the final input token after causal shift.
                        self.assertEqual([d.model_input.to_ints() for d in data],
                                         [tokens[:-1] for tokens in expected_tokens[index % 2]])
                    for index, data in enumerate(critic_data):
                        self.assertEqual([d.model_input.to_ints() for d in data][::2],
                                         expected_tokens[index % 2])
                    self.assertEqual(stats["actor/minibatches"], stats["critic/minibatches"])
                    await trainer.close()

    async def test_mutated_legacy_conflict_fails_before_client_creation(self):
        trainer = PPOTrainer("test-model", PPOConfig())
        trainer.args.critic.n_minibatches = 2
        with patch("pytrio.ServiceClient") as remote:
            with self.assertRaisesRegex(ValueError, "must equal"):
                await trainer.step([trajectory()])
            remote.assert_not_called()

    async def test_invalid_critic_plan_cannot_submit_actor_gradients(self):
        service = Service()
        trainer = PPOTrainer("test-model", PPOConfig(batch_size=2, ppo_n_minibatches=2), service_client=service)
        await trainer.initialize()
        validator = trainer.critic.validate_update

        def invalid(ts, returns, masks, *, partitions):
            corrupt = replace(partitions, partitions=(partitions.partitions[0],) * 2)
            return validator(ts, returns, masks, partitions=corrupt)

        trainer.critic.validate_update = invalid
        with self.assertRaisesRegex(ValueError, "each active comparison group"):
            await trainer.step([trajectory(group="a"), trajectory(group="b")])
        self.assertFalse(any(call[0] in {"custom", "native"} for call in service.actor.calls))
        self.assertEqual(service.actor.version, 0)
        self.assertEqual(service.critic.version, 0)
        await trainer.close()

    async def test_actor_and_critic_share_group_partitions_after_masking(self):
        for backend in ("custom", "native"):
            with self.subTest(backend=backend):
                service = Service()
                config = PPOConfig(
                    batch_size=4, num_generations=2, ppo_n_minibatches=4,
                    critic_n_minibatches=4, update_epochs=2, critic_update_epochs=3,
                    loss_backend=backend, adv_norm=None,
                )
                trainer = PPOTrainer("test-model", config, service_client=service)
                await trainer.initialize()
                prepare = trainer._actor.prepare
                observed = {}

                async def masked(ts):
                    batch = await prepare(ts)
                    # One whole group and one sibling trajectory are ignored.
                    batch.masks[1] = [False, False]
                    batch.masks[-1] = [False, False]
                    observed["batch"] = batch
                    return batch

                trainer._actor.prepare = masked
                stats = await trainer.step([
                    trajectory(1, "a"), trajectory(2, "a"),
                    trajectory(3, "a"), trajectory(4, "b"), trajectory(5, "c"),
                ])
                self.assertEqual(service.actor.version, 4)
                self.assertEqual(service.critic.version, 6)
                self.assertEqual(stats["actor/minibatches_configured"], 4)
                self.assertEqual(stats["actor/active_prompt_groups"], 2)
                self.assertEqual(stats["actor/minibatches"], 2)
                self.assertEqual(stats["critic/active_trajectories"], 3)
                self.assertEqual(stats["critic/minibatches"], 2)
                self.assertEqual(stats["critic/active_prompt_groups"], 2)
                self.assertEqual(stats["actor/optimizer_steps_this_batch"], 4)
                self.assertEqual(stats["critic/optimizer_steps_this_batch"], 6)
                self.assertEqual(trainer.state.optimizer_steps, 4)
                self.assertEqual(trainer.state.critic_optimizer_steps, 6)
                self.assertEqual(observed["batch"].masks[-1], [False, False])
                await trainer.close()

    async def test_scoring_and_update_accept_a_single_trajectory(self):
        service = Service()
        config = PPOConfig(batch_size=4, ppo_n_minibatches=4)
        trainer = PPOTrainer("test-model", config, service_client=service)
        stats = await trainer.step([trajectory()])
        self.assertEqual(stats["critic/minibatches"], 1)
        self.assertEqual(service.critic.version, 1)
        await trainer.close()

    async def test_predictable_input_errors_cannot_partially_update_either_client(self):
        for error in ("actor_shape", "critic_values", "zero_masks", "critic_count"):
            with self.subTest(error=error):
                service = Service()
                trainer = PPOTrainer("test-model", PPOConfig(), service_client=service)
                await trainer.initialize()
                prepare = trainer._actor.prepare

                async def invalid(ts):
                    batch = await prepare(ts)
                    if error == "actor_shape":
                        batch.advantages[-1] = []
                    elif error == "critic_values":
                        batch.trajectories[-1].values = None
                    elif error == "zero_masks":
                        batch.masks = [[False, False] for _ in ts]
                    else:
                        trainer.args.critic_n_minibatches = 0
                    return batch

                trainer._actor.prepare = invalid
                with self.assertRaises(ValueError):
                    await trainer.step([trajectory(group="a"), trajectory(group="b")])
                for client in (service.actor, service.critic):
                    self.assertEqual(client.version, 0)
                    self.assertFalse(any(call[0] in {"custom", "forward_backward"}
                                         for call in client.calls))
                self.assertEqual(trainer.state.optimizer_steps, 0)
                self.assertEqual(trainer.state.critic_optimizer_steps, 0)
                await trainer.close()

    async def test_direct_actor_rejects_zero_masks_without_remote_work(self):
        service = Service()
        actor = PPOActor(service.actor, raw_config())
        batch = await actor.prepare([trajectory()])
        batch.masks[0] = [False, False]
        with self.assertRaisesRegex(ValueError, "no active prompt groups"):
            await actor.update(batch)
        self.assertEqual(service.actor.calls, [])
