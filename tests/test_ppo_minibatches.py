"""PPO partitions use active samples and preflight both optimizer inputs."""

import unittest

import numpy as np
import torch
from test_ppo_critic import Service
from test_ppo_family import raw_config, trajectory

from triotune import PPOConfig, PPOTrainer
from triotune.trainer.ppo import PPOActor, PyTRIOCritic, prepare_advantages
from triotune.trainer.ppo.actor import minibatches
from triotune.trainer.ppo.datum import batch_datums
from triotune.trainer.ppo.loss import make_loss_fn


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
        with self.assertWarnsRegex(UserWarning, "actor.ppo_n_minibatches=4"):
            config = PPOConfig(batch_size=2, ppo_n_minibatches=4)
        self.assertEqual(config.ppo_n_minibatches, 4)
        with self.assertWarnsRegex(UserWarning, "critic.n_minibatches=5"):
            PPOConfig(batch_size=2, num_generations=2, critic_n_minibatches=5)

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
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, "positive integer"):
                critic.validate_update(ts, [[1, 1]], [[True, True]])


class MinibatchUpdateTests(unittest.IsolatedAsyncioTestCase):
    async def test_actor_and_critic_cap_independently_after_masking(self):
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
                self.assertEqual(service.critic.version, 9)
                self.assertEqual(stats["actor/minibatches_configured"], 4)
                self.assertEqual(stats["actor/active_prompt_groups"], 2)
                self.assertEqual(stats["actor/minibatches"], 2)
                self.assertEqual(stats["critic/active_trajectories"], 3)
                self.assertEqual(stats["critic/minibatches"], 3)
                self.assertEqual(stats["actor/optimizer_steps_this_batch"], 4)
                self.assertEqual(stats["critic/optimizer_steps_this_batch"], 9)
                self.assertEqual(trainer.state.optimizer_steps, 4)
                self.assertEqual(trainer.state.critic_optimizer_steps, 9)
                self.assertEqual(observed["batch"].masks[-1], [False, False])
                await trainer.close()

    async def test_scoring_and_update_accept_a_single_trajectory(self):
        service = Service()
        config = PPOConfig(batch_size=4, critic_n_minibatches=4)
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
