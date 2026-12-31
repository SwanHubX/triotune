"""OPSD Trainer policy-version and fixed-teacher lifecycle tests."""

import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from triotune.api import OPSDConfig
from triotune.trainer.opd_trainer import OPSDState, OPSDTrainer


class OPSDTrainerTests(unittest.IsolatedAsyncioTestCase):
    async def test_pre_training_evaluation_runs_before_the_first_update(self):
        trainer = OPSDTrainer.__new__(OPSDTrainer)
        trainer.args = OPSDConfig(evaluation={"before_train": True, "after_train": False})
        trainer.state = OPSDState()
        trainer._total_tokens = 0
        trainer._last_eval_step = None
        trainer._ensure_run_started = Mock()
        trainer.train_dataset = [{"problem": "train"}]
        trainer.eval_dataset = [{"problem": "valid"}]
        trainer.evaluate_async = AsyncMock()
        trainer.close = AsyncMock()

        async def first_update(rows):
            trainer.evaluate_async.assert_awaited_once_with(trainer.eval_dataset)
            raise RuntimeError("stop after checking the baseline")

        trainer.step_async = first_update
        with self.assertRaisesRegex(RuntimeError, "stop after checking the baseline"):
            await trainer.train_async()

    async def test_successful_update_invalidates_student_sampler(self):
        trainer = OPSDTrainer.__new__(OPSDTrainer)
        trainer.args = SimpleNamespace(
            objective=SimpleNamespace(loss_type="importance_sampling"),
        )
        trainer.state = OPSDState()
        trainer._busy = False
        trainer._requires_restart = False
        trainer._student_sampler = object()
        trainer._ensure_run_started = lambda: None
        trainer._prompts = lambda rows: [SimpleNamespace(student_tokens=[1])]
        sample = SimpleNamespace(rollout=SimpleNamespace(
            completion_tokens=[2], behavior_logprobs=[-1.0],
        ), teacher_logprobs=[-0.5], datum=SimpleNamespace(model_input=[1, 2]))
        trainer.execution_plan = SimpleNamespace(
            materialize=AsyncMock(return_value=[sample]),
            update=AsyncMock(return_value=SimpleNamespace(
                forward=SimpleNamespace(metrics={}), optimizer=SimpleNamespace(metrics={}),
            )),
        )
        trainer._training_client = object()
        trainer._teacher_client = object()
        trainer._sampling_seed_offset = 0
        trainer._sample_input_tokens = 0
        trainer._sample_output_tokens = 0
        trainer._total_tokens = 0
        trainer._metrics_api = SimpleNamespace(record=lambda *args, **kwargs: None)
        trainer.args = SimpleNamespace(
            objective=SimpleNamespace(loss_type="importance_sampling"),
            checkpoint=SimpleNamespace(save_every=0),
            epochs=None,
            max_steps=1,
            batch_size=1,
        )
        trainer._checkpoint = SimpleNamespace(enabled=False)
        trainer._sampler_checkpoint = SimpleNamespace(due=lambda *args, **kwargs: False)
        trainer.train_dataset = None
        with patch(
            "triotune.trainer.opd_trainer.optimizer_params",
            return_value=SimpleNamespace(learning_rate=1e-5),
        ):
            metrics = await trainer.step_async([{"problem": "x", "solution": "y"}])
        self.assertEqual(trainer.state.global_step, 1)
        self.assertEqual(trainer.state.behavior_policy_version, 1)
        self.assertIsNone(trainer._student_sampler)
        self.assertEqual(metrics["distill/reverse_kl_sampled"], -0.5)
        self.assertEqual(metrics["usage/train_tokens_total"], 2.0)
