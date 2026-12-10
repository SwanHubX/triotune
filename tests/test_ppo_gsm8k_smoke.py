"""Local contracts for the remote GSM8K PPO smoke recipe."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch


ROOT = Path(__file__).resolve().parents[1]
RECIPE_PATH = ROOT / "tests/recipes/train_ppo.py"
CONFIG_PATH = ROOT / "tests/configs/ppo_gsm8k.yaml"
SPEC = importlib.util.spec_from_file_location("ppo_gsm8k_smoke_recipe", RECIPE_PATH)
assert SPEC is not None and SPEC.loader is not None
recipe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(recipe)


class PPOGSM8KSmokeTests(unittest.TestCase):
    def test_default_config_is_a_20_step_observable_ppo_run(self) -> None:
        settings = recipe.load_settings(CONFIG_PATH)
        dataset = settings.pop("dataset")
        config = recipe.PPOConfig.from_modules(settings)

        self.assertEqual(config.algorithm_name, "ppo")
        self.assertEqual(config.max_steps, 20)
        self.assertEqual(config.batch_size, 2)
        self.assertTrue(config.use_critic)
        self.assertEqual(config.eval_steps, 10)
        self.assertTrue(config.eval_before_train)
        self.assertTrue(config.eval_after_train)
        self.assertTrue(config.checkpoint.sampler.enabled)
        self.assertEqual(config.checkpoint.sampler.save_every, 10)
        self.assertEqual(config.report_to, "swanlab")
        self.assertIsNone(config.workspace)
        self.assertEqual(dataset["name"], "openai/gsm8k")
        self.assertEqual(dataset["train_split"], "train")
        self.assertEqual(dataset["validation_split"], "test")

    def test_reward_is_binary_exact_match_for_the_last_boxed_answer(self) -> None:
        cases = (
            ("42", r"work... \boxed{42}", 1.0),
            ("1200", r"\boxed{$1,200.}", 1.0),
            ("42", r"\boxed{10}, then \boxed{42}", 1.0),
            ("42", r"\boxed{41}", 0.0),
            ("42", "42", 0.0),
        )
        for answer, completion, expected in cases:
            with self.subTest(completion=completion):
                self.assertEqual(
                    recipe.gsm8k_reward(
                        row={"answer": answer},
                        completion=completion,
                        completion_ids=[],
                    ),
                    expected,
                )

    def test_cli_uses_disjoint_splits_and_prints_machine_readable_summary(self) -> None:
        raw = {"question": "What is 6 times 7?", "answer": "work\n#### 42"}

        def load_dataset(name, subset, *, split, cache_dir):
            self.assertEqual((name, subset), ("openai/gsm8k", "main"))
            self.assertTrue(cache_dir.endswith(".cache/huggingface"))
            self.assertIn(split, {"train[:4]", "test[:2]"})
            return [raw]

        state = SimpleNamespace(
            metrics={
                "time/train_runtime": 1.5,
                "time/eval": 0.25,
                "usage/train_tokens_total": 123.0,
                "eval/success_rate": 0.5,
            }
        )
        with (
            patch.object(recipe, "load_dataset", side_effect=load_dataset) as loader,
            patch.object(recipe, "PPOTrainer") as trainer,
            patch("builtins.print") as output,
        ):
            trainer.return_value.train = AsyncMock(return_value=state)
            recipe.main(
                [
                    "--config",
                    str(CONFIG_PATH),
                    "--steps",
                    "3",
                    "--train-samples",
                    "4",
                    "--validation-samples",
                    "2",
                ]
            )

        self.assertEqual(loader.call_count, 2)
        call = trainer.call_args.kwargs
        self.assertEqual(call["args"].max_steps, 3)
        self.assertEqual(call["train_dataset"][0]["answer"], "42")
        self.assertIn("\\boxed{}", call["eval_dataset"][0]["messages"][0]["content"])
        self.assertIs(call["reward_fn"], recipe.gsm8k_reward)
        trainer.return_value.train.assert_awaited_once_with()
        summary = output.call_args_list[-1].args[0]
        self.assertTrue(summary.startswith("PPO_SMOKE_RESULT="))
        self.assertIn('"time/eval": 0.25', summary)
        self.assertIn('"eval/success_rate": 0.5', summary)

    def test_prepare_only_never_constructs_remote_trainer(self) -> None:
        raw = {"question": "What is 1 plus 1?", "answer": "work\n#### 2"}
        with (
            patch.object(recipe, "load_dataset", return_value=[raw]),
            patch.object(recipe, "PPOTrainer") as trainer,
            patch("builtins.print"),
        ):
            recipe.main(
                [
                    "--config",
                    str(CONFIG_PATH),
                    "--train-samples",
                    "1",
                    "--validation-samples",
                    "1",
                    "--prepare-only",
                ]
            )
        trainer.assert_not_called()


if __name__ == "__main__":
    unittest.main()
