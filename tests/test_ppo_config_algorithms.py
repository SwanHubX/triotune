"""Configuration files can select every supported PPO-family algorithm."""

from __future__ import annotations

import unittest
import warnings
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import yaml

from triotune.api import NormConfig, PPOConfig
from triotune.utils.config import load_yaml_config
from triotune.cli.main import build_parser
from triotune.cli.rl import resolve_settings


class PPOConfigFileTests(unittest.TestCase):
    """Exercise algorithm selection without creating remote PyTRIO clients."""

    def test_shared_minibatch_config_through_yaml_and_cli_overrides(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "ppo.yaml"
            path.write_text(
                "algorithm: ppo\nmodel: {name: base}\ntraining: {batch_size: 4}\n"
                "actor: {ppo_n_minibatches: 2}\ncritic: {n_minibatches: null}\n"
            )
            parser = build_parser(algorithm="ppo")
            for options, expected, warning in (
                ([], None, False),
                (["--set", "critic.n_minibatches=2"], 2, True),
                (["--set", "critic_n_minibatches=2"], 2, True),
            ):
                with self.subTest(options=options), patch("pytrio.ServiceClient") as remote:
                    ns = parser.parse_args(["rl", "train", "--config", str(path), *options])
                    # Local warning capture avoids probing lazy optional modules
                    # loaded by unrelated tests during full-suite discovery.
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always", DeprecationWarning)
                        config = resolve_settings(ns)[0]
                    deprecated = any(
                        issubclass(item.category, DeprecationWarning)
                        and "critic.n_minibatches is deprecated" in str(item.message)
                        for item in caught
                    )
                    self.assertEqual(deprecated, warning)
                    self.assertEqual(config.critic.n_minibatches, expected)
                    self.assertEqual(config.ppo_n_minibatches, 2)
                    remote.assert_not_called()
            for key in ("critic.n_minibatches", "critic_n_minibatches"):
                ns = parser.parse_args(["rl", "train", "--config", str(path), "--set", key + "=3"])
                with self.assertRaisesRegex(ValueError, "must equal"):
                    resolve_settings(ns)
            path.write_text(path.read_text().replace("n_minibatches: null", "n_minibatches: 3"))
            with self.assertRaisesRegex(ValueError, "must equal"):
                PPOConfig.from_modules(load_yaml_config(path))

    _ALGORITHM_EXPECTATIONS = {
        "ppo": {"use_critic": True, "reward_norm": None},
        "grpo": {"use_critic": False, "reward_norm": NormConfig()},
        "drgrpo": {"use_critic": False, "reward_norm": NormConfig("group", None)},
        "liteppo": {"use_critic": False, "reward_norm": NormConfig("group", "batch")},
        "rloo": {
            "use_critic": False,
            "reward_norm": NormConfig("group", None, mean_leave1out=True),
        },
        "reinforce": {"use_critic": False, "reward_norm": None},
        "reinforce_baseline": {
            "use_critic": False,
            "reward_norm": NormConfig("group", None),
        },
        "gspo": {"use_critic": False, "importance_sampling_level": "sequence"},
        "sapo": {"use_critic": False, "loss_type": "sapo"},
        "cispo": {
            "use_critic": False,
            "loss_type": "cispo",
            "eps_clip": 1.0,
            "eps_clip_higher": 4.0,
        },
        "dapo": {
            "use_critic": False,
            "dynamic_sampling": True,
            "eps_clip": 0.2,
            "eps_clip_higher": 0.28,
            "overlong_tokens": 128,
        },
    }

    @staticmethod
    def _write_config(directory: str, algorithm: str) -> Path:
        path = Path(directory) / f"{algorithm}.yaml"
        path.write_text(
            f"""algorithm: {algorithm}
training:
  batch_size: 2
  max_steps: 7
optimizer:
  lr: 0.00002
rollout:
  group_size: 4
  max_new_tokens: 128
""",
            encoding="utf-8",
        )
        return path

    def test_yaml_algorithm_switch_selects_each_ppo_family_preset(self) -> None:
        with TemporaryDirectory() as directory:
            for algorithm, expected in self._ALGORITHM_EXPECTATIONS.items():
                with self.subTest(algorithm=algorithm):
                    settings = load_yaml_config(self._write_config(directory, algorithm))
                    config = PPOConfig.from_modules(settings)

                    self.assertEqual(config.batch_size, 2)
                    self.assertEqual(config.max_steps, 7)
                    self.assertEqual(config.learning_rate, 2e-5)
                    self.assertEqual(config.num_generations, 4)
                    self.assertEqual(config.max_tokens, 128)
                    for field, value in expected.items():
                        self.assertEqual(getattr(config, field), value, field)

    def test_nested_async_rollout_roundtrip(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "rollout.yaml"
            path.write_text(
                "rollout:\n  async_rollouts: true\n  rollout_prefetch_capacity: 1\n"
                "  max_policy_staleness: 1\n",
                encoding="utf-8",
            )
            settings = load_yaml_config(path)
            for config in (PPOConfig(**settings), PPOConfig.from_modules(settings)):
                rollout = asdict(config.rollout)
                self.assertEqual(PPOConfig(rollout=yaml.safe_load(yaml.safe_dump(rollout))).rollout, config.rollout)
                self.assertTrue(config.rollout.async_rollouts)
        self.assertIsNone(PPOConfig().rollout.async_rollouts)
        self.assertIsNone(PPOConfig().rollout.max_policy_staleness)
        self.assertIsNone(PPOConfig(rollout={"async_rollouts": None}).rollout.async_rollouts)

    def test_rollout_inputs_preserve_omitted_null_and_false(self):
        omitted = PPOConfig()
        explicit_null = PPOConfig(rollout={"async_rollouts": None})
        explicit_false = PPOConfig(rollout={"async_rollouts": False})

        self.assertIsNone(omitted.rollout.async_rollouts)
        self.assertIsNone(explicit_null.rollout.async_rollouts)
        self.assertIs(explicit_false.rollout.async_rollouts, False)

    def test_rollout_schedule_rejects_invalid_fields(self):
        for rollout in (
            {"async_rollouts": 1},
            {"rollout_prefetch_capacity": True},
            {"rollout_prefetch_capacity": 0},
            {"max_policy_staleness": False},
            {"max_policy_staleness": -1},
        ):
            with self.subTest(rollout=rollout), self.assertRaisesRegex(ValueError, "rollout"):
                PPOConfig(rollout=rollout)

    def test_unknown_algorithm_is_rejected_from_a_config_file(self) -> None:
        with TemporaryDirectory() as directory:
            path = self._write_config(directory, "not_a_ppo_algorithm")
            settings = load_yaml_config(path)

        with self.assertRaisesRegex(ValueError, "Unknown PPO preset"):
            PPOConfig.from_modules(settings)


if __name__ == "__main__":
    unittest.main()
