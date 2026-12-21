from __future__ import annotations

import asyncio
import io
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from triotune.trainer import SFTConfig, SFTTrainer


class _Tokenizer:
    eos_token_id = 255

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        return [ord(char) for char in text]

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        return_dict: bool = False,
        return_assistant_tokens_mask: bool = False,
        enable_thinking: bool = False,
    ) -> object:
        segments = [f"{message['role']}:{message['content']};" for message in messages]
        text = "".join(segments) + ("assistant:" if add_generation_prompt else "")
        if not tokenize:
            return text
        tokens = self.encode(text)
        if not return_dict:
            return tokens
        mask = [bit for message, segment in zip(messages, segments, strict=True)
                for bit in [int(message["role"] == "assistant")] * len(segment)]
        return {"input_ids": tokens, "assistant_masks": mask}


class _NoMaskTokenizer(_Tokenizer):
    def apply_chat_template(self, *args: object, **kwargs: object) -> object:
        output = super().apply_chat_template(*args, **kwargs)
        if isinstance(output, dict):
            output.pop("assistant_masks")
        return output


class _Future:
    def __init__(self, value: object) -> None:
        self.value = value

    async def _resolve(self) -> object:
        await asyncio.sleep(0)
        return self.value

    def result(self) -> object:
        raise AssertionError("The async trainer must not block on result().")

    def __await__(self):
        return self._resolve().__await__()


class _Client:
    def __init__(self) -> None:
        self.datums: list[object] = []
        self.optim_calls = 0
        self.fail_forward = False
        self.saved: list[str] = []
        self.events: list[str] = []
        self.eval_calls = 0

    def get_tokenizer(self) -> _Tokenizer:
        return _Tokenizer()

    def forward_backward(self, datums: list[object], **kwargs: object) -> object:
        self.events.append("forward")
        self.datums = datums
        assert kwargs == {"loss_fn": "cross_entropy", "auto_shift": False}
        if self.fail_forward:
            raise RuntimeError("forward failed")
        return SimpleNamespace(
            metrics={"loss_mean": 0.5, "token_count": 2, "token_accuracy": 0.75}
        )

    def forward(self, datums: list[object], **kwargs: object) -> object:
        self.events.append("evaluate")
        self.eval_calls += 1
        assert kwargs == {"loss_fn": "cross_entropy", "auto_shift": False}
        token_count = sum(
            target != -100
            for datum in datums
            for target in datum.loss_fn_inputs["target_tokens"].data
        )
        return SimpleNamespace(
            metrics={"loss_mean": 0.25, "loss_sum": 0.25 * token_count,
                     "token_count": token_count}
        )

    async def forward_async(self, datums: list[object], **kwargs: object) -> object:
        return _Future(self.forward(datums, **kwargs))

    def optim_step(self, params: object) -> object:
        self.events.append("optim")
        self.optim_calls += 1
        return SimpleNamespace(metrics={"grad_norm": 0.1})

    def save_state(self, *, name: str) -> object:
        self.events.append(name)
        self.saved.append(name)
        return SimpleNamespace(path=f"checkpoint://{name}")

    async def forward_backward_async(self, datums: list[object], **kwargs: object) -> object:
        return _Future(self.forward_backward(datums, **kwargs))

    async def optim_step_async(self, params: object) -> object:
        return _Future(self.optim_step(params))

    async def save_state_async(self, *, name: str) -> object:
        return _Future(self.save_state(name=name))

    async def save_weights_for_sampler_async(
        self, *, name: str, ttl_seconds: int | None = None
    ) -> object:
        return _Future(SimpleNamespace(path=f"sampler://{name}"))


class _Run:
    def __init__(self) -> None:
        self.logs: list[object] = []
        self.text: tuple[str, str, int] | None = None
        self.finished = False

    def log(self, values: object, *, step: int) -> None:
        self.logs.append((values, step))

    def log_text(self, *, key: str, data: str, step: int) -> None:
        self.text = (key, data, step)

    def finish(self, **kwargs: object) -> None:
        self.finished = True


class SFTTrainerTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.client = _Client()
        self.run = _Run()
        service = patch("triotune.trainer.sft_trainer.trio.ServiceClient")
        swanlab = patch(
            "triotune.utils.metrics.swanlab.init",
            return_value=self.run,
        )
        self.service = service.start()
        swanlab.start()
        self.addCleanup(service.stop)
        self.addCleanup(swanlab.stop)
        self.service.return_value.create_lora_training_client.return_value = self.client

    def trainer(self, **kwargs: object) -> SFTTrainer:
        return SFTTrainer("test-model", args=SFTConfig(**kwargs))

    def test_unknown_image_support_preflights_local_adapter_before_client_creation(self) -> None:
        events = []

        def inspect(*args, **kwargs):
            events.append("local-preflight")
            return {
                "server": "unknown",
                "dependencies": "available",
                "processor": "available_local",
                "template": "unverified",
                "status": "unverified",
                "detail": "template check pending",
            }

        create = self.service.return_value.create_lora_training_client
        create.side_effect = lambda **kwargs: (events.append("training-client"), self.client)[1]
        with patch("triotune.trainer.sft_trainer.require_media_dependencies"), patch(
            "triotune.trainer.sft_trainer.inspect_local_media_adapter", side_effect=inspect
        ):
            trainer = self.trainer(data={"media": {"enabled": True}})

        self.assertEqual(events, ["local-preflight", "training-client"])
        self.assertEqual(
            trainer._artifacts.metadata["image_validation"]["actor"]["status"],
            "unverified",
        )

    def test_reporting_uses_configured_logging_interval(self) -> None:
        trainer = self.trainer(logging_steps=3)
        self.assertEqual(trainer._metrics_api._logging_steps, 3)

    def test_logging_interval_and_histogram_switch_are_validated(self) -> None:
        self.assertEqual(SFTConfig().logging_steps, 1)
        self.assertFalse(SFTConfig().record_histograms)
        for value in (0, -1, 1.5, True):
            with self.subTest(value=value), self.assertRaisesRegex(
                ValueError, "logging_steps"
            ):
                SFTConfig(logging_steps=value)
        with self.assertRaisesRegex(ValueError, "record_histograms"):
            SFTConfig(record_histograms=1)

    async def test_step_starts_artifacts_and_close_finalizes_result(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "runs"
            trainer = self.trainer(output={"output_dir": str(root)})
            status_stream = io.StringIO()
            trainer._run_reporter.stream = status_stream
            self.assertTrue(root.exists())
            self.assertEqual(len(list(root.glob("v*-*"))), 1)

            await trainer.step([{"text": "ab"}])
            self.assertIn("Preparing the first training update", status_stream.getvalue())
            paths = trainer._artifacts.paths
            running = json.loads(paths.run.read_text())
            self.assertEqual(running["status"], "running")
            self.assertTrue(trainer._metrics_api.history_path)
            self.assertIn(" STEP ", paths.train_log.read_text(encoding="utf-8"))

            await trainer.close()
            result = json.loads(paths.result.read_text())
            self.assertEqual(result["status"], "success")
            self.assertEqual(result["global_step"], 1)
            self.assertIn(
                "INFO status=success",
                paths.train_log.read_text(encoding="utf-8"),
            )

    async def test_disabled_output_preserves_no_default_history_behavior(self) -> None:
        trainer = self.trainer(output={"enabled": False})
        await trainer.step([{"text": "ab"}])

        self.assertIsNone(trainer._artifacts.paths)
        self.assertIsNone(trainer._metrics_api.history_path)

    async def test_optimizer_submitted_before_forward_result(self) -> None:
        trainer = self.trainer()
        submitted, release = asyncio.Event(), asyncio.Event()

        class PendingFuture(_Future):
            async def _resolve(self) -> object:
                submitted.set()
                await release.wait()
                return self.value

        async def forward(datums: list[object], **kwargs: object) -> object:
            return PendingFuture(SimpleNamespace(metrics={"loss_mean": 0.5}))

        with patch.object(self.client, "forward_backward_async", side_effect=forward):
            task = asyncio.create_task(trainer.step([{"text": "ab"}]))
            try:
                await asyncio.wait_for(submitted.wait(), timeout=1)
                self.assertEqual(self.client.optim_calls, 1)
                self.assertEqual(trainer.state.global_step, 0)
                release.set()
                await asyncio.wait_for(task, timeout=1)
                self.assertEqual(self.client.optim_calls, 1)
            finally:
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)

    async def test_pipeline_submits_batches_and_checkpoints_in_order(self) -> None:
        trainer = self.trainer(report_to="swanlab", max_steps=3, save_every=2)
        status_stream = io.StringIO()
        trainer._run_reporter.stream = status_stream
        trainer.train_dataset = [{"text": "ab"}] * 3
        release, all_submitted = asyncio.Event(), asyncio.Event()
        count = 0

        class PendingFuture(_Future):
            async def _resolve(self) -> object:
                await release.wait()
                return self.value

        async def forward(datums: list[object], **kwargs: object) -> object:
            nonlocal count
            result = self.client.forward_backward(datums, **kwargs)
            count += 1
            if count == 3:
                all_submitted.set()
            return PendingFuture(result) if count == 1 else _Future(result)

        with (
            patch.object(self.client, "forward_backward_async", side_effect=forward),
            patch("triotune.utils.lifecycle.FIRST_UPDATE_WAIT_SECONDS", 0.01),
        ):
            task = asyncio.create_task(trainer.train())
            try:
                await asyncio.wait_for(all_submitted.wait(), 1)
                self.assertEqual(self.client.events, [
                    "forward", "optim", "forward", "optim", "sft-trainer-step-00000002", "forward", "optim",
                ])
                self.assertEqual(self.run.logs, [])
                self.assertEqual(trainer.state.global_step, 0)
                self.assertIn("Preparing and submitting the first training batch", status_stream.getvalue())
                self.assertIn("Waiting for the first training update", status_stream.getvalue())
                await asyncio.sleep(0.035)
                self.assertIn("elapsed:", status_stream.getvalue())
                release.set()
                state = await asyncio.wait_for(task, 1)
                self.assertEqual(state.global_step, 3)
                self.assertEqual([step for _, step in self.run.logs], [1, 2, 3, 3])
                self.assertEqual(state.checkpoint_path, "checkpoint://sft-trainer-step-00000003")
                total = sum(values["time/step"] for values, _ in self.run.logs[:3])
                self.assertAlmostEqual(total, state.metrics["time/train"])
                output = status_stream.getvalue()
                await asyncio.sleep(0.025)
                self.assertEqual(status_stream.getvalue(), output)
            finally:
                release.set()
                if not task.done():
                    task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    async def test_validation_uses_forward_without_optimizer_or_state_step(self) -> None:
        trainer = self.trainer()

        with patch(
            "triotune.trainer.sft_trainer.tqdm",
            side_effect=lambda rows, **kwargs: rows,
        ) as progress:
            metrics = await trainer.evaluate([{"text": "ab"}, {"text": "cd"}])

        self.assertEqual(metrics["eval/loss"], 0.25)
        self.assertAlmostEqual(metrics["eval/perplexity"], math.exp(0.25))
        self.assertEqual(metrics["eval/examples"], 2.0)
        self.assertEqual(self.client.eval_calls, 2)
        self.assertEqual(self.client.optim_calls, 0)
        self.assertEqual(trainer.state.global_step, 0)
        self.assertEqual(
            progress.call_args.kwargs,
            {
                "total": 2,
                "desc": "SFT eval",
                "unit": "batch",
                "dynamic_ncols": True,
            },
        )

    async def test_train_schedules_initial_and_periodic_validation_once(self) -> None:
        trainer = self.trainer(
            max_steps=1,
            eval_before_train=True,
            eval_steps=1,
            eval_after_train=True,
        )
        trainer.train_dataset = [{"text": "train"}]
        trainer.eval_dataset = [{"text": "valid"}]

        state = await trainer.train()

        self.assertEqual(state.global_step, 1)
        self.assertEqual(self.client.optim_calls, 1)
        self.assertEqual(self.client.eval_calls, 2)

    async def test_epochs_take_precedence_and_keep_each_tail_batch(self) -> None:
        trainer = self.trainer(epochs=2, max_steps=1, batch_size=2)
        trainer.train_dataset = [{"text": "a"}, {"text": "b"}, {"text": "c"}]

        state = await trainer.train()

        self.assertEqual(state.global_step, 4)
        self.assertEqual(state.data_cursor, 6)
        self.assertEqual(state.metrics["train/epoch"], 2.0)

    async def test_epochs_replay_unknown_length_reiterable_source(self) -> None:
        class Rows:
            def __iter__(self):
                return iter([{"text": "a"}, {"text": "b"}, {"text": "c"}])

        trainer = self.trainer(epochs=2, max_steps=1, batch_size=2)
        trainer.train_dataset = Rows()

        state = await trainer.train()

        self.assertEqual(state.global_step, 4)
        self.assertEqual(state.data_cursor, 6)
        self.assertEqual(state.metrics["train/epoch"], 2.0)

    async def test_max_steps_replays_unknown_length_reiterable_source(self) -> None:
        class Rows:
            def __iter__(self):
                return iter([{"text": "a"}, {"text": "b"}, {"text": "c"}])

        trainer = self.trainer(max_steps=5, batch_size=2)
        trainer.train_dataset = Rows()

        state = await trainer.train()

        self.assertEqual(state.global_step, 5)
        self.assertEqual(state.data_cursor, 8)
        self.assertEqual(state.metrics["train/epoch"], 2.0)

    async def test_eval_dataset_runs_every_50_completed_steps_after_pipeline_drain(self):
        trainer = SFTTrainer(
            "test-model",
            args=SFTConfig(max_steps=101, eval_steps=50, eval_after_train=False),
            train_dataset=[{"text": "train"}] * 101,
            eval_dataset=[{"text": "held-out"}],
        )
        evaluated = []
        evaluate = trainer.evaluate

        async def track_evaluate(*args, **kwargs):
            evaluated.append(trainer.state.global_step)
            self.assertEqual(self.client.optim_calls, trainer.state.global_step)
            return await evaluate(*args, **kwargs)

        trainer.evaluate = track_evaluate
        await trainer.train()

        self.assertEqual(evaluated, [50, 100])
        self.assertEqual(self.client.eval_calls, 2)
        self.assertEqual(self.client.optim_calls, 101)

    async def test_eval_limits_apply_to_full_eval_dataset_without_training(self):
        trainer = self.trainer(eval_batch_size=2, eval_max_batches=1)
        trainer.eval_dataset = [{"text": "ab"}] * 5

        metrics = await trainer.evaluate()

        self.assertEqual(metrics["eval/examples"], 2)
        self.assertEqual(self.client.eval_calls, 1)
        self.assertEqual(self.client.optim_calls, 0)

    async def test_eval_rejects_backend_count_that_includes_condition_positions(self):
        trainer = self.trainer()
        trainer.eval_dataset = [{"prompt": "context", "completion": "a"}]
        with patch.object(self.client, "forward", return_value=SimpleNamespace(
            metrics={"loss_mean": 0.25, "token_count": 999},
        )):
            with self.assertRaisesRegex(ValueError, "effective text targets"):
                await trainer.evaluate()
        self.assertEqual(self.client.optim_calls, 0)

    async def test_eval_steps_without_dataset_only_trains(self):
        trainer = self.trainer(eval_steps=1, max_steps=2, eval_before_train=True)
        trainer.train_dataset = [{"text": "train"}] * 2

        await trainer.train()

        self.assertEqual(self.client.optim_calls, 2)
        self.assertEqual(self.client.eval_calls, 0)
        with self.assertRaisesRegex(ValueError, "eval_dataset is required"):
            await trainer.evaluate()

    async def test_final_evaluation_runs_after_partial_interval(self):
        trainer = self.trainer(max_steps=3, eval_steps=2, eval_after_train=True)
        trainer.train_dataset = [{"text": "train"}] * 3
        trainer.eval_dataset = [{"text": "held-out"}]
        evaluated = []
        publish = trainer._publish_evaluation

        def track_evaluation(metrics):
            evaluated.append(trainer.state.global_step)
            return publish(metrics)

        trainer._publish_evaluation = track_evaluation
        await trainer.train()

        self.assertEqual(evaluated, [2, 3])

    async def test_failed_periodic_evaluation_stops_before_next_training_batch(self):
        trainer = self.trainer(max_steps=3, eval_steps=1)
        trainer.train_dataset = [{"text": "train"}] * 3
        trainer.eval_dataset = [{"text": "held-out"}]
        with patch.object(self.client, "forward", side_effect=RuntimeError("eval failed")):
            with self.assertRaisesRegex(RuntimeError, "eval failed"):
                await trainer.train()

        self.assertEqual(trainer.state.global_step, 1)
        self.assertEqual(self.client.optim_calls, 1)
        self.assertIsNone(trainer._last_eval_step)

    async def test_pipeline_limits_outstanding_batches(self) -> None:
        with self.assertRaisesRegex(ValueError, "max_in_flight"):
            SFTConfig(max_in_flight=0)
        trainer = self.trainer(max_steps=4, max_in_flight=2)
        trainer.train_dataset = [{"text": "ab"}] * 4
        submitted, release = asyncio.Event(), asyncio.Event()
        count = 0

        class PendingFuture(_Future):
            async def _resolve(self) -> object:
                await release.wait()
                return self.value

        async def forward(datums: list[object], **kwargs: object) -> object:
            nonlocal count
            count += 1
            if count == 2:
                submitted.set()
            return PendingFuture(self.client.forward_backward(datums, **kwargs))

        with patch.object(self.client, "forward_backward_async", side_effect=forward):
            task = asyncio.create_task(trainer.train())
            try:
                await asyncio.wait_for(submitted.wait(), 1)
                await asyncio.sleep(0)
                self.assertEqual(count, 2)
                release.set()
                self.assertEqual((await asyncio.wait_for(task, 1)).global_step, 4)
            finally:
                release.set()
                if not task.done():
                    task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    async def test_remote_failure_reclaims_background_tasks(self) -> None:
        trainer = self.trainer(report_to="swanlab", max_steps=3)
        trainer.train_dataset = [{"text": "ab"}] * 3
        tasks = []
        create_task = asyncio.create_task

        class FailedFuture(_Future):
            async def _resolve(self) -> object:
                await asyncio.sleep(0)
                raise RuntimeError("remote forward failed")

        def tracked_task(coro):
            task = create_task(coro)
            tasks.append(task)
            return task

        with (
            patch.object(self.client, "forward_backward_async", return_value=FailedFuture(None)),
            patch("triotune.trainer.sft_trainer.asyncio.create_task", side_effect=tracked_task),
        ):
            with self.assertRaisesRegex(RuntimeError, "remote forward failed"):
                await trainer.train()
        self.assertTrue(tasks)
        self.assertTrue(all(task.done() for task in tasks))
        self.assertEqual(trainer.state.global_step, 0)
        self.assertEqual(self.client.saved, [])
        self.assertTrue(self.run.finished)

    async def test_swanlab_options_and_disabled_reporting(self) -> None:
        with patch("triotune.utils.metrics.swanlab.init") as init:
            self.trainer()
            init.assert_not_called()
            trainer = self.trainer(report_to="swanlab", output={"enabled": False})
            trainer._ensure_run_started()
            defaults = init.call_args.kwargs
            for key in ("workspace", "tags", "log_dir"):
                self.assertIsNone(defaults[key])
            self.assertEqual(defaults["name"], "test-model-sft")

            with tempfile.TemporaryDirectory() as folder:
                trainer = self.trainer(
                    report_to="swanlab",
                    workspace="team",
                    tags=["sft", "huanhuan"],
                    run_name="custom-run",
                    log_dir=folder,
                    output={"enabled": False},
                )
                trainer._ensure_run_started()
                custom = init.call_args.kwargs
                self.assertEqual(custom["workspace"], "team")
                self.assertEqual(custom["tags"], ["sft", "huanhuan"])
                self.assertEqual(custom["name"], "custom-run")
                self.assertEqual(custom["log_dir"], folder)

    async def test_resumed_tensorboard_run_passes_next_step_for_purge(self) -> None:
        trainer = self.trainer(output={"enabled": False})
        trainer.args.checkpoint.resume_from = "checkpoint.json"
        trainer.state.global_step = 10
        with patch.object(trainer._metrics_api, "start") as start:
            trainer._ensure_run_started()

        start.assert_called_once_with(purge_step=11)

    async def test_text_and_completion_labels_are_shifted(self) -> None:
        trainer = self.trainer()
        metrics = await trainer.step([{"text": "ab"}, {"prompt": "P", "completion": "A"}])
        self.assertEqual([datum.model_input.to_ints() for datum in self.client.datums],
                         [[97, 98], [80, 65]])
        self.assertEqual([datum.loss_fn_inputs["target_tokens"].data for datum in self.client.datums],
                         [[98, 255], [65, 255]])
        self.assertEqual(metrics["train/tokens"], 4)
        self.assertEqual(metrics["usage/train_tokens"], 4)
        self.assertEqual(metrics["usage/train_tokens_total"], 4)
        self.assertEqual(metrics["train/loss"], 0.5)
        self.assertAlmostEqual(metrics["train/perplexity"], math.exp(0.5))
        self.assertEqual(metrics["train/token_accuracy"], 0.75)
        self.assertEqual(self.client.optim_calls, 1)

    async def test_sft_contributes_local_histograms_only_when_enabled(self) -> None:
        trainer = self.trainer(
            report_to="tensorboard",
            logging_steps=2,
            record_histograms=True,
            output={"enabled": False},
        )
        with (
            patch.object(trainer._metrics_api, "start"),
            patch.object(trainer._metrics_api, "record") as record,
        ):
            await trainer.step([{"text": "abcd"}, {"text": "abc"}])

        self.assertEqual(
            record.call_args.kwargs["histograms"],
            {
                "train/input_tokens_per_example": [4, 3],
                "train/supervised_tokens_per_example": [4, 3],
            },
        )

        disabled = self.trainer(output={"enabled": False})
        with patch.object(disabled._metrics_api, "record") as record:
            await disabled.step([{"text": "ab"}])
        self.assertIsNone(record.call_args.kwargs["histograms"])

    async def test_assistant_mask_and_pretokenized_labels(self) -> None:
        trainer = self.trainer(assistant_only_loss=True)
        await trainer.step([{"messages": [
            {"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"},
        ]}])
        labels = self.client.datums[0].loss_fn_inputs["target_tokens"].data
        self.assertEqual(labels, [-100] * (len("user:Q;") - 1) + [ord(c) for c in "assistant:A;"])

        trainer = self.trainer()
        await trainer.step([{"input_ids": [10, 11, 12], "labels": [-100, -100, 12]}])
        self.assertEqual(self.client.datums[0].loss_fn_inputs["target_tokens"].data, [-100, 12])

    async def test_selected_conversation_template_reaches_sft_loss(self) -> None:
        template = SimpleNamespace(encode_with_mask=lambda *args, **kwargs: {
            "input_ids": [10, 11, 12, 13], "assistant_mask": [0, 0, 1, 1],
        })
        config = SFTConfig(assistant_only_loss=True, output={"enabled": False})
        with patch("triotune.trainer.sft_trainer.select_template", return_value=template) as select:
            trainer = SFTTrainer(
                "test-model", args=config,
                template_name="qwen4_moe",
            )
        select.assert_called_once_with(trainer.get_tokenizer(), "qwen4_moe")
        self.assertEqual(trainer.args.data.template_name, "qwen4_moe")
        self.assertIsNone(config.data.template_name)
        await trainer.step([{"messages": [
            {"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"},
        ]}])
        datum = self.client.datums[0]
        self.assertEqual(datum.model_input.to_ints(), [10, 11, 12])
        self.assertEqual(datum.loss_fn_inputs["target_tokens"].data, [-100, 12, 13])

    async def test_chat_completion_only_masks_prompt(self) -> None:
        trainer = self.trainer()
        await trainer.step([{
            "prompt": [{"role": "user", "content": "Q"}],
            "completion": [{"role": "assistant", "content": "A"}],
        }])
        labels = self.client.datums[0].loss_fn_inputs["target_tokens"].data
        self.assertEqual(labels[-2:], [ord("A"), ord(";")])
        self.assertTrue(all(token == -100 for token in labels[:-2]))

    async def test_invalid_masks_truncation_and_forward_failure(self) -> None:
        trainer = self.trainer(max_length=2)
        with self.assertRaisesRegex(ValueError, "no next-token labels"):
            await trainer.step([{"prompt": "PP", "completion": "A"}])
        with self.assertRaisesRegex(ValueError, "require labels"):
            await self.trainer(completion_only_loss=True).step([{"input_ids": [10, 11]}])
        with self.assertRaisesRegex(ValueError, "same length"):
            await self.trainer().step([{"input_ids": [10, 11], "labels": [10]}])
        self.client.get_tokenizer = lambda: _NoMaskTokenizer()
        with self.assertRaisesRegex(ValueError, "assistant token mask"):
            await self.trainer(assistant_only_loss=True).step([{"messages": [
                {"role": "assistant", "content": "A"},
            ]}])
        self.assertEqual(self.client.optim_calls, 0)

        self.client.fail_forward = True
        with self.assertRaisesRegex(RuntimeError, "forward failed"):
            await self.trainer().step([{"text": "ab"}])
        self.assertEqual(self.client.optim_calls, 0)

    async def test_train_saves_and_logs_checkpoint(self) -> None:
        trainer = self.trainer(report_to="swanlab", save_every=2, batch_size=1, max_steps=3)
        trainer.train_dataset = [{"text": "ab"}] * 3
        state = await trainer.train()
        self.assertEqual(state.global_step, 3)
        self.assertEqual(self.client.saved, ["sft-trainer-step-00000002", "sft-trainer-step-00000003"])
        self.assertEqual(
            self.run.text,
            ("checkpoint/sampler_path", state.sampler_checkpoint_path, 3),
        )
        self.assertEqual(len(self.run.logs), 4)
        self.assertGreater(state.metrics["time/train_runtime"], 0)
        self.assertGreater(state.metrics["time/train_tokens_per_second"], 0)
        self.assertTrue(self.run.finished)

        self.client.saved.clear()
        trainer = self.trainer(max_steps=1)
        trainer.train_dataset = [{"text": "ab"}]
        self.assertEqual((await trainer.train()).checkpoint_path, "checkpoint://sft-trainer-step-00000001")
        self.assertEqual(self.client.saved, ["sft-trainer-step-00000001"])
if __name__ == "__main__":
    unittest.main()
