"""Cross-cutting trainer utilities preserve metrics and checkpoint behavior."""

import asyncio
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from triotune.trainer import PPOConfig
from triotune.utils.checkpoint import (
    checkpoint_path,
    save_checkpoint,
    save_checkpoint_async,
)
from triotune.utils.dataloader import (
    EpochProgress,
    EpochAwareRows,
    iter_batches,
    iter_replayable_batches,
    iter_training_batches,
    num_batches,
    validate_iterable_replay,
)
from triotune.utils.datums import causal_datum, materialize_datum
from triotune.utils.metrics import (
    MetricsAPI,
    accumulate_metrics,
    averaged_metrics,
    finish_run,
    normalize_metrics,
    start_run,
)
from triotune.utils.scoring import (
    completion_logprobs,
    score_completion,
    score_completion_async,
)


class LoggingTests(unittest.TestCase):
    def test_deferred_metrics_create_no_backend_or_history_until_start(self):
        with tempfile.TemporaryDirectory() as directory, patch(
            "triotune.utils.metrics.swanlab.init"
        ) as init:
            log_dir = f"{directory}/logs"
            config = PPOConfig(report_to="swanlab", log_dir=log_dir)
            api = MetricsAPI.from_config(
                config,
                default_name="deferred",
                metadata={"model": "example/model"},
                defer_start=True,
            )

            self.assertIsNone(api.history_path)
            self.assertFalse(Path(log_dir).exists())
            init.assert_not_called()

            api.start()

            self.assertTrue(Path(api.history_path).is_file())
            init.assert_called_once()

    def test_sparse_metrics_have_independent_counts_and_windows(self):
        window = {}
        accumulate_metrics(window, {"loss": 2.0, "grad_norm": 4.0})
        accumulate_metrics(window, {"loss": 6.0})
        self.assertEqual(averaged_metrics(window), {"loss": 4.0, "grad_norm": 4.0})
        self.assertEqual(window["loss"], (8.0, 2))
        window.clear()
        self.assertEqual(averaged_metrics(window), {})
        accumulate_metrics(window, {"loss": 10.0})
        self.assertEqual(averaged_metrics(window), {"loss": 10.0})

    def test_run_initialization_retains_config_and_metadata(self):
        args = PPOConfig.for_algorithm(
            "grpo",
            report_to="swanlab",
            run_name="custom",
            tags=["grpo"],
            workspace="team",
        )
        with patch("triotune.utils.metrics.swanlab.init") as init:
            self.assertIs(start_run(args, default_name="fallback", metadata={"model": "test"}), init.return_value)
        self.assertEqual(init.call_args.kwargs["name"], "custom")
        self.assertEqual(init.call_args.kwargs["workspace"], "team")
        self.assertEqual(init.call_args.kwargs["config"]["model"], "test")
        self.assertEqual(
            init.call_args.kwargs["config"]["rollout"]["num_generations"],
            args.rollout.num_generations,
        )
        self.assertEqual(init.call_args.kwargs["tags"], ["grpo"])

    def test_wandb_run_uses_entity_text_histogram_steps_and_finish_status(self):
        backend_run = Mock()
        backend_run.summary = {}
        table = Mock()
        wandb = SimpleNamespace(
            init=Mock(return_value=backend_run),
            Table=Mock(return_value=table),
            Histogram=Mock(side_effect=lambda values: ("histogram", values)),
        )
        config = PPOConfig(
            report_to="wandb", project="project", workspace="team",
            run_name="run", tags=["test"], log_dir="logs", logging_steps=2,
        )
        with patch.dict(sys.modules, {"wandb": wandb}):
            api = MetricsAPI.from_config(
                config, default_name="fallback", metadata={"model": "test"}
            )
            api.record({"loss": 2.0}, step=1)
            api.record(
                {"loss": 4.0}, step=2,
                histograms={"train/input_tokens": [2, 3]},
            )
            api.log_text(key="sample/text", data="hello", step=2, caption="prompt")
            api.finish(state="crashed", error="failed")

        self.assertEqual(wandb.init.call_args.kwargs["entity"], "team")
        self.assertEqual(wandb.init.call_args.kwargs["dir"], "logs")
        backend_run.log.assert_any_call(
            {"train/loss": 3.0, "train/step": 2.0}, step=2
        )
        wandb.Histogram.assert_called_once_with([2.0, 3.0])
        table.add_data.assert_called_once_with("prompt", "hello")
        self.assertEqual(backend_run.summary["run/status"], "crashed")
        self.assertEqual(backend_run.summary["run/error"], "failed")
        backend_run.finish.assert_called_once_with(exit_code=1)

    def test_wandb_missing_optional_dependency_has_install_hint(self):
        config = PPOConfig(report_to="wandb")
        with patch.dict(sys.modules, {"wandb": None}):
            with self.assertRaisesRegex(RuntimeError, r"triotune\[wandb\]"):
                start_run(config, default_name="run", metadata={})

    def test_tensorboard_events_include_scalars_text_and_final_status(self):
        from tensorboard.backend.event_processing.event_accumulator import (
            EventAccumulator,
        )
        from tensorboard.plugins.hparams.plugin_data_pb2 import HParamsPluginData

        with tempfile.TemporaryDirectory() as directory:
            config = PPOConfig(
                report_to="tensorboard",
                log_dir=directory,
                run_name="test run",
                logging_steps=2,
                record_histograms=True,
            )
            api = MetricsAPI.from_config(
                config,
                default_name="fallback",
                metadata={"model": "example/model"},
            )

            api.record(
                {"train/loss": 1.0},
                step=1,
                histograms={"train/input_tokens_per_example": [2, 3]},
            )
            api.record(
                {"train/loss": 3.0},
                step=2,
                histograms={"train/input_tokens_per_example": [4]},
            )
            api.log_text(
                key="sample/text",
                data=["first", "second"],
                caption=["Prompt 1", "Prompt 2"],
                step=2,
            )
            api.finish(state="crashed", error="remote failure")

            event_dir = Path(directory) / "test-run"
            self.assertTrue(list(event_dir.glob("events.out.tfevents.*")))
            events = EventAccumulator(str(event_dir)).Reload()
            hparams_dir = next(event_dir.glob("hparams-*"))
            hparams = EventAccumulator(str(hparams_dir)).Reload()

        loss = events.Scalars("train/loss")
        self.assertEqual([(event.step, event.value) for event in loss], [(2, 2.0)])
        self.assertIn("run/config/text_summary", events.Tags()["tensors"])
        self.assertIn("sample/text/text_summary", events.Tags()["tensors"])
        self.assertIn("run/status/text_summary", events.Tags()["tensors"])
        self.assertIn("run/error/text_summary", events.Tags()["tensors"])
        histogram = events.Histograms("train/input_tokens_per_example")[0]
        self.assertEqual(histogram.step, 2)
        self.assertEqual(histogram.histogram_value.num, 3)
        self.assertEqual(histogram.histogram_value.min, 2)
        self.assertEqual(histogram.histogram_value.max, 4)
        self.assertEqual(hparams.Scalars("train/loss")[0].value, 2.0)
        self.assertEqual(hparams.Scalars("hparams/final_step")[0].value, 2.0)
        self.assertEqual(hparams.Scalars("hparams/success")[0].value, 0.0)
        plugin = hparams.PluginTagToContent("hparams")
        session = HParamsPluginData.FromString(
            plugin["_hparams_/session_start_info"]
        ).session_start_info
        self.assertEqual(
            session.hparams["model.name"].string_value,
            "example/model",
        )
        self.assertIn("optimizer.learning_rate", session.hparams)
        self.assertEqual(
            session.hparams["reporting.logging_steps"].number_value,
            2,
        )
        self.assertTrue(
            session.hparams["reporting.record_histograms"].bool_value
        )
        self.assertNotIn("train_dataset.loader_options", session.hparams)

    def test_tensorboard_resume_purges_only_reused_event_steps(self):
        from tensorboard.backend.event_processing.event_accumulator import (
            EventAccumulator,
        )

        with tempfile.TemporaryDirectory() as directory:
            config = PPOConfig(
                report_to="tensorboard",
                log_dir=directory,
                run_name="resumed",
            )
            first = MetricsAPI.from_config(
                config,
                default_name="fallback",
                metadata={"model": "example/model"},
            )
            for step in range(1, 16):
                first.publish({"train/loss": float(step)}, step=step)
            first.finish()

            resumed = MetricsAPI.from_config(
                config,
                default_name="fallback",
                metadata={"model": "example/model"},
                purge_step=11,
            )
            resumed.publish({"train/loss": 101.0}, step=11)
            resumed.finish()

            event_dir = Path(directory) / "resumed"
            events = EventAccumulator(str(event_dir)).Reload()
            values = [
                (event.step, event.value)
                for event in events.Scalars("train/loss")
            ]

            fresh = MetricsAPI.from_config(
                PPOConfig(
                    report_to="tensorboard",
                    log_dir=directory,
                    run_name="fresh",
                ),
                default_name="fallback",
                metadata={"model": "example/model"},
                purge_step=11,
            )
            fresh_purge_step = fresh._run._writer.purge_step
            fresh.finish()

        self.assertEqual(
            values,
            [(step, float(step)) for step in range(1, 11)] + [(11, 101.0)],
        )
        self.assertIsNone(fresh_purge_step)

    def test_finish_disabled_and_failed_runs(self):
        finish_run(None, state="success")
        run = Mock()
        finish_run(run, state="crashed", error="remote failure")
        run.finish.assert_called_once_with(state="crashed", error="remote failure")

    def test_metrics_api_normalizes_and_averages_arbitrary_metrics(self):
        run = Mock()
        api = MetricsAPI(run, logging_steps=2)

        api.record(
            {
                "loss_mean": 2.0,
                "optim/lr": 1e-5,
                "reward/score": 0.5,
                "ignored": float("nan"),
                "flag": True,
            },
            step=1,
        )
        api.record(
            {"loss_mean": 4.0, "reward/score": 1.5},
            step=2,
        )

        run.log.assert_called_once_with(
            {
                "train/loss_mean": 3.0,
                "train/learning_rate": 1e-5,
                "reward/score": 1.0,
                "train/step": 2.0,
            },
            step=2,
        )

    def test_metrics_api_uses_weights_and_pools_standard_deviations(self):
        run = Mock()
        api = MetricsAPI(run, logging_steps=2)
        api.record(
            {"reward/mean": 0.0, "reward/std": 0.0, "reward/min": -1.0},
            weights={"reward/mean": 1, "reward/std": 1},
            step=1,
        )
        api.record(
            {"reward/mean": 2.0, "reward/std": 0.0, "reward/min": 1.0},
            weights={"reward/mean": 3, "reward/std": 3},
            step=2,
        )
        payload = run.log.call_args.args[0]
        self.assertEqual(payload["reward/mean"], 1.5)
        self.assertAlmostEqual(payload["reward/std"], math.sqrt(0.75))
        self.assertEqual(payload["reward/min"], -1.0)

    def test_metrics_api_publishes_eval_and_finishes_once(self):
        run = Mock()
        api = MetricsAPI(run)

        self.assertEqual(
            api.publish({"eval/loss": 0.25}, step=3),
            {"eval/loss": 0.25},
        )
        api.log_text(key="checkpoint/path", data="trio://saved", step=3)
        api.finish()
        api.finish()

        run.log.assert_called_once_with(
            {"eval/loss": 0.25, "train/step": 3.0},
            step=3,
        )
        run.log_text.assert_called_once_with(
            key="checkpoint/path",
            data="trio://saved",
            step=3,
        )
        run.finish.assert_called_once_with(state="success", error=None)

    def test_finish_flushes_a_partial_logging_window(self):
        run = Mock()
        api = MetricsAPI(run, logging_steps=3)
        api.record(
            {"train/loss": 1.0},
            step=1,
            histograms={"train/length": [2, 3]},
        )
        api.finish()
        run.log.assert_called_once_with(
            {"train/loss": 1.0, "train/step": 1.0},
            step=1,
        )
        run.log_histogram.assert_called_once_with(
            key="train/length",
            values=[2.0, 3.0],
            step=1,
        )

    def test_histograms_ignore_empty_and_nonfinite_values(self):
        run = Mock()
        api = MetricsAPI(run, logging_steps=1)

        api.record(
            {"train/loss": 1.0},
            step=1,
            histograms={"train/length": [True, float("nan"), float("inf")]},
        )

        run.log_histogram.assert_not_called()

    def test_metrics_api_writes_step_checkpoint_and_final_jsonl(self):
        with tempfile.TemporaryDirectory() as folder:
            api = MetricsAPI(log_dir=folder)
            path = api.history_path

            api.record({"train/loss": 0.5, "usage/train_tokens": 4}, step=1)
            api.publish({"eval/loss": 0.25}, step=1)
            api.log_text(
                key="checkpoint/actor_path",
                data="trio://saved",
                step=1,
            )
            api.finish()
            api.finish()

            self.assertIsNotNone(path)
            with open(path, encoding="utf-8") as stream:
                rows = [json.loads(line) for line in stream]
        self.assertEqual(
            [row["event"] for row in rows],
            ["metrics", "metrics", "checkpoint", "finish"],
        )
        self.assertEqual(rows[0]["metrics"]["train/loss"], 0.5)
        self.assertEqual(rows[2]["path"], "trio://saved")
        self.assertEqual(rows[-1]["state"], "success")
        self.assertEqual(rows[-1]["metrics"]["eval/loss"], 0.25)

    def test_normalize_metrics_supports_algorithm_namespaces(self):
        self.assertEqual(
            normalize_metrics(
                {
                    "train/loss": 1,
                    "eval/loss": 2,
                    "policy/entropy": 3,
                    "distill/reverse_kl": 4,
                    "grad_norm": 5,
                    "text": "not-a-scalar",
                }
            ),
            {
                "train/loss": 1.0,
                "eval/loss": 2.0,
                "policy/entropy": 3.0,
                "distill/reverse_kl": 4.0,
                "train/grad_norm": 5.0,
            },
        )

    def test_iter_batches_is_lazy_and_limits_validation_batches(self):
        rows = (index for index in range(5))
        self.assertEqual(list(iter_batches(rows, 2)), [[0, 1], [2, 3], [4]])
        self.assertEqual(
            list(iter_batches(range(10), 3, max_batches=2)),
            [[0, 1, 2], [3, 4, 5]],
        )
        with self.assertRaisesRegex(ValueError, "batch_size"):
            list(iter_batches([], 0))

    def test_training_batches_keep_epoch_tails_and_absolute_cursors(self):
        rows = list("abcde")
        batches = iter_training_batches(rows, 2)
        first_epoch = [next(batches) for _ in range(3)]
        second_epoch = [next(batches) for _ in range(3)]

        self.assertEqual(
            [batch for batch, _, _ in first_epoch],
            [["a", "b"], ["c", "d"], ["e"]],
        )
        self.assertEqual([end for _, end, _ in first_epoch], [2, 4, 5])
        self.assertEqual([end for _, end, _ in second_epoch], [7, 9, 10])
        self.assertEqual([ended for _, _, ended in first_epoch], [False, False, True])
        self.assertEqual([ended for _, _, ended in second_epoch], [False, False, True])

    def test_training_batches_use_deterministic_epoch_row_factory(self):
        rows = list("abcd")

        def factory(epoch):
            offset = epoch % len(rows)
            return rows[offset:] + rows[:offset]

        dataset = EpochAwareRows(rows, factory, identity={"seed": 7})
        batches = iter_training_batches(dataset, 2)

        self.assertEqual(next(batches), (["a", "b"], 2, False))
        self.assertEqual(next(batches), (["c", "d"], 4, True))
        self.assertEqual(next(batches), (["b", "c"], 6, False))

    def test_replayable_iterables_detect_eof_and_keep_short_tail_batches(self):
        class Rows:
            def __iter__(self):
                return iter(range(5))

        batches = list(iter_replayable_batches(Rows(), 2, epochs=2))
        self.assertEqual(
            [(batch.rows, batch.end_cursor, batch.completed_epochs) for batch in batches],
            [
                ([0, 1], 2, 0),
                ([2, 3], 4, 0),
                ([4], 5, 1),
                ([0, 1], 7, 1),
                ([2, 3], 9, 1),
                ([4], 10, 2),
            ],
        )
        exact = list(iter_replayable_batches(Rows(), 5, epochs=1))
        self.assertEqual(exact[-1].completed_epochs, 1)

    def test_epoch_factory_can_replay_a_one_shot_base_iterator(self):
        class Rows:
            def __iter__(self):
                return self

            def __next__(self):
                raise AssertionError("Must read the epoch factory")

            def rows_for_epoch(self, epoch):
                return iter([epoch, epoch + 10, epoch + 20])

        batches = iter_replayable_batches(Rows(), 2, epochs=None)
        self.assertEqual([next(batches).rows for _ in range(4)], [[0, 10], [20], [1, 11], [21]])

    def test_epoch_progress_stops_at_first_pass_without_updates(self):
        progress = EpochProgress("PPO", 5)
        progress.observe(0, 5)
        progress.observe(1, 6)
        progress.observe(1, 6)
        with self.assertRaisesRegex(ValueError, "no trainable update in epoch 2"):
            progress.observe(2, 6)

    def test_one_shot_iterators_can_meet_max_steps_in_one_pass(self):
        rows = iter([0, 1, 2])
        state = SimpleNamespace(global_step=0, data_cursor=0)
        self.assertFalse(
            validate_iterable_replay(
                rows,
                epochs=None,
                max_steps=2,
                state=state,
                checkpoint_enabled=False,
                stop_after_step=None,
                algorithm="PPO",
            )
        )
        with self.assertRaisesRegex(ValueError, "fresh iterator"):
            validate_iterable_replay(
                rows,
                epochs=2,
                max_steps=None,
                state=state,
                checkpoint_enabled=False,
                stop_after_step=None,
                algorithm="PPO",
            )

    def test_num_batches_reports_known_totals_without_consuming_streams(self):
        self.assertEqual(num_batches(range(5), 2), 3)
        self.assertEqual(num_batches(range(5), 2, max_batches=2), 2)
        rows = (index for index in range(5))
        self.assertIsNone(num_batches(rows, 2, max_batches=2))
        self.assertEqual(list(rows), list(range(5)))

    def test_generic_datum_helpers_preserve_algorithm_loss_inputs(self):
        calls = []

        def model_input(tokens):
            calls.append(("model", list(tokens)))
            return ("model", list(tokens))

        def datum_factory(*, model_input, loss_fn_inputs):
            calls.append(("datum", model_input, loss_fn_inputs))
            return {"model_input": model_input, "loss_fn_inputs": loss_fn_inputs}

        datum = causal_datum(
            [10, 11, 12],
            [-100, 12],
            model_input_factory=model_input,
            datum_factory=datum_factory,
        )
        self.assertEqual(datum["model_input"], ("model", [10, 11]))
        self.assertEqual(datum["loss_fn_inputs"], {"target_tokens": [-100, 12]})
        self.assertEqual(calls[0], ("model", [10, 11]))

        generic = materialize_datum(
            [1, 2],
            {"target_tokens": [2], "advantages": [0.5]},
            model_input_factory=model_input,
            datum_factory=datum_factory,
        )
        self.assertEqual(
            generic["loss_fn_inputs"],
            {"target_tokens": [2], "advantages": [0.5]},
        )


class CheckpointTests(unittest.TestCase):
    def test_sync_save_resolves_sdk_future_and_preserves_name(self):
        future = SimpleNamespace(result=lambda: SimpleNamespace(path="trio://saved"))
        client = SimpleNamespace(save_state=Mock(return_value=future))
        self.assertEqual(save_checkpoint(client, "dpo", 12), "trio://saved")
        client.save_state.assert_called_once_with(name="dpo-trainer-step-00000012")

    def test_invalid_checkpoint_paths_are_rejected(self):
        for value in (None, "", 7, False):
            with self.subTest(path=value), self.assertRaisesRegex(TypeError, "save_state_async"):
                checkpoint_path(SimpleNamespace(path=value), method="save_state_async")
        with self.assertRaisesRegex(TypeError, "no checkpoint path"):
            checkpoint_path(SimpleNamespace())

    def test_sync_remote_error_propagates(self):
        client = SimpleNamespace(save_state=Mock(side_effect=RuntimeError("save failed")))
        with self.assertRaisesRegex(RuntimeError, "save failed"):
            save_checkpoint(client, "grpo", 1)


class ScoringTests(unittest.TestCase):
    def test_completion_logprobs_validate_full_sequence_alignment(self):
        self.assertEqual(
            completion_logprobs(
                [None, -0.1, -0.2, -0.3],
                prompt_length=2,
                completion_length=2,
                source="Reference",
            ),
            [-0.2, -0.3],
        )
        with self.assertRaisesRegex(ValueError, "full prompt plus completion"):
            completion_logprobs(
                [None, -0.1],
                prompt_length=2,
                completion_length=1,
            )
        for values in ([None, -0.1, None], [None, -0.1, float("nan")], [None, -0.1, 0.1]):
            with self.subTest(values=values), self.assertRaisesRegex(
                ValueError, "finite, nonpositive"
            ):
                completion_logprobs(
                    values,
                    prompt_length=2,
                    completion_length=1,
                )

    def test_score_completion_uses_exact_prompt_completion_tokens(self):
        requests = []

        def model_input(tokens):
            requests.append(("input", list(tokens)))
            return tuple(tokens)

        client = SimpleNamespace(
            compute_logprobs=Mock(
                side_effect=lambda value: [None, -0.1, -0.2, -0.3]
            )
        )
        self.assertEqual(
            score_completion(
                client,
                [10, 11],
                [12, 13],
                model_input_factory=model_input,
                source="Teacher",
            ),
            [-0.2, -0.3],
        )
        self.assertEqual(requests, [("input", [10, 11, 12, 13])])
        client.compute_logprobs.assert_called_once_with((10, 11, 12, 13))


class AsyncCheckpointTests(unittest.IsolatedAsyncioTestCase):
    async def test_async_save_resolves_both_sdk_stages(self):
        class Future:
            def result(self):
                raise AssertionError("Async saves must not call blocking result().")

            def __await__(self):
                async def resolve():
                    await asyncio.sleep(0)
                    return SimpleNamespace(path="trio://async")
                return resolve().__await__()

        client = SimpleNamespace(save_state_async=AsyncMock(return_value=Future()))
        self.assertEqual(await save_checkpoint_async(client, "opd", 2), "trio://async")
        client.save_state_async.assert_awaited_once_with(name="opd-trainer-step-00000002")

    async def test_missing_path_and_remote_error_propagate(self):
        client = SimpleNamespace(save_state_async=AsyncMock(return_value=SimpleNamespace(path="")))
        with self.assertRaisesRegex(TypeError, "save_state_async"):
            await save_checkpoint_async(client, "grpo", 1)
        client.save_state_async.side_effect = RuntimeError("remote failure")
        with self.assertRaisesRegex(RuntimeError, "remote failure"):
            await save_checkpoint_async(client, "grpo", 1)

    async def test_cancelled_save_drains_the_request(self):
        entered, released = asyncio.Event(), asyncio.Event()

        async def save_state_async(**kwargs):
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                released.set()

        task = asyncio.create_task(save_checkpoint_async(
            SimpleNamespace(save_state_async=save_state_async), "opd", 1,
        ))
        await asyncio.wait_for(entered.wait(), 1)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(released.is_set())


class AsyncScoringTests(unittest.IsolatedAsyncioTestCase):
    async def test_score_completion_async_resolves_sdk_method(self):
        client = SimpleNamespace(
            compute_logprobs_async=AsyncMock(
                return_value=[None, -0.1, -0.2]
            )
        )
        values = await score_completion_async(
            client,
            [1, 2],
            [3],
            model_input_factory=tuple,
        )
        self.assertEqual(values, [-0.2])
        client.compute_logprobs_async.assert_awaited_once_with((1, 2, 3))
