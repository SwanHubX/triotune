"""Focused contracts for compact terminal metric selection."""

import math
import unittest
from unittest.mock import Mock

from triotune.utils.terminal import (
    AGENT_OPD_TRAIN_FIELDS,
    AGENT_PPO_TRAIN_FIELDS,
    DPO_TRAIN_FIELDS,
    OPD_TRAIN_FIELDS,
    PPO_TRAIN_FIELDS,
    SFT_EVAL_FIELDS,
    SFT_TRAIN_FIELDS,
    format_progress_metrics,
    progress_metric_line,
    write_progress_metrics,
    write_step_progress,
)


class TerminalProgressTests(unittest.TestCase):
    def test_each_training_profile_displays_per_step_token_count(self):
        profiles = (
            SFT_TRAIN_FIELDS,
            DPO_TRAIN_FIELDS,
            PPO_TRAIN_FIELDS,
            OPD_TRAIN_FIELDS,
            AGENT_PPO_TRAIN_FIELDS,
            AGENT_OPD_TRAIN_FIELDS,
        )
        for fields in profiles:
            with self.subTest(fields=fields):
                self.assertEqual(
                    format_progress_metrics({"usage/train_tokens": 1234}, fields),
                    {"step_tokens": "1234"},
                )

    def test_sft_train_uses_stable_order_and_metric_specific_precision(self):
        formatted = format_progress_metrics(
            {
                "train/loss": 1.28451276,
                "train/token_accuracy": 0.64128572,
                "train/learning_rate": 8.5e-5,
                "grad_norm": 0.87315625,
                "usage/train_tokens_total": 18432,
            },
            SFT_TRAIN_FIELDS,
        )

        self.assertEqual(
            formatted,
            {
                "loss": "1.2845",
                "token_acc": "0.6413",
                "lr": "8.50e-05",
                "grad_norm": "0.8732",
                "train_tokens_total": "18432",
            },
        )

    def test_eval_omits_training_only_and_invalid_metrics(self):
        formatted = format_progress_metrics(
            {
                "eval/loss": 1.1024,
                "eval/perplexity": 3.0114,
                "train/learning_rate": 1e-5,
                "train/grad_norm": 0.5,
                "unused": math.nan,
            },
            SFT_EVAL_FIELDS,
        )

        self.assertEqual(formatted, {"loss": "1.1024", "ppl": "3.0114"})

    def test_missing_values_are_omitted_and_fallback_names_are_supported(self):
        self.assertEqual(
            format_progress_metrics(
                {
                    "train/loss": 0.4,
                    "reward/accuracy": 0.75,
                    "reward/margin": 0.3,
                    "optim/lr": 5e-6,
                    "grad_norm": 0.6,
                },
                DPO_TRAIN_FIELDS,
            ),
            {
                "loss": "0.4000",
                "accuracy": "0.7500",
                "margin": "0.3000",
                "lr": "5.00e-06",
                "grad_norm": "0.6000",
            },
        )
        self.assertNotIn(
            "reward",
            format_progress_metrics(
                {"reward/mean": True, "train/loss": 0.1},
                PPO_TRAIN_FIELDS,
            ),
        )

    def test_write_progress_metrics_uses_a_separate_numeric_mapping_line(self):
        progress = Mock()
        formatted = write_progress_metrics(
            progress,
            {"eval/loss": 0.25, "eval/perplexity": 1.284},
            SFT_EVAL_FIELDS,
        )

        progress.write.assert_called_once_with(
            "{'loss': 0.2500, 'ppl': 1.2840}",
            file=progress.fp,
        )
        self.assertEqual(
            progress_metric_line(formatted),
            "{'loss': 0.2500, 'ppl': 1.2840}",
        )

    def test_rl_and_distillation_profiles_exclude_noncore_diagnostics(self):
        ppo = format_progress_metrics(
            {
                "reward/mean": 0.6,
                "train/loss": 0.1,
                "policy/update_approx_kl": 0.02,
                "train/learning_rate": 1e-6,
                "train/grad_norm": 0.4,
                "usage/train_tokens_total": 100,
                "critic/loss": 0.8,
                "policy/clip_fraction": 0.3,
            },
            PPO_TRAIN_FIELDS,
        )
        self.assertEqual(
            set(ppo),
            {"reward", "loss", "kl", "lr", "grad_norm", "train_tokens_total"},
        )

        opd = format_progress_metrics(
            {
                "train/loss": 0.08,
                "distill/reverse_kl_sampled": 0.14,
                "optim/lr": 1e-6,
                "optim/grad_norm": 0.45,
                "usage/train_tokens_total": 64,
                "policy/importance_ratio_mean": 1.02,
            },
            OPD_TRAIN_FIELDS,
        )
        self.assertEqual(
            set(opd),
            {"loss", "reverse_kl", "lr", "grad_norm", "train_tokens_total"},
        )

        agent = format_progress_metrics(
            {
                "agent/reward_mean": 0.7,
                "agent/success_rate": 0.5,
                "train/loss": 0.1,
                "policy/update_approx_kl": 0.02,
                "usage/train_tokens_total": 100,
                "agent/tool_error_rate": 0.2,
            },
            AGENT_PPO_TRAIN_FIELDS,
        )
        self.assertEqual(
            set(agent),
            {"reward", "success", "loss", "kl", "train_tokens_total"},
        )

    def test_step_output_persists_progress_before_the_metric_mapping(self):
        progress = Mock()
        progress.n = 3
        progress.total = 10
        callback = Mock()
        formatted = write_step_progress(
            progress,
            {"train/loss": 0.5, "usage/train_tokens_total": 32},
            SFT_TRAIN_FIELDS,
            log_callback=callback,
        )

        progress.refresh.assert_called_once_with()
        self.assertEqual(
            [call.args[0] for call in progress.fp.write.call_args_list],
            ["\n", "{'loss': 0.5000, 'train_tokens_total': 32}\n"],
        )
        self.assertEqual(
            formatted,
            {"loss": "0.5000", "train_tokens_total": "32"},
        )
        callback.assert_called_once_with(
            step=3,
            total=10,
            metrics={"train/loss": 0.5, "usage/train_tokens_total": 32},
        )


if __name__ == "__main__":
    unittest.main()
