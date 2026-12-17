"""Exercise the shared Agent scheduling path through the real training loop."""

import asyncio
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import test_checkpoint_resume as resume_support
from checkpoint_test_support import Service
from recipes.calculator_agent import calculator_workflow

from triotune import PPOTrainer
from triotune.agentrl import AgentConfig, AgentTrainingLoop


class AgentAsyncTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.service = Service(agent=True)
        self.helper = resume_support.ResumeTests()
        service_patch = patch("pytrio.ServiceClient", return_value=self.service)
        progress_patch = patch("triotune.agentrl.training.loop.tqdm")
        service_patch.start()
        self.addCleanup(service_patch.stop)
        progress_patch.start()
        self.addCleanup(progress_patch.stop)

    def make(
        self, *, resume=None, save_every=0, eval_steps=0, capacity=1, dynamic=False,
        on_system_failure="raise",
    ):
        config = self.helper.config(
            "agent", self.root, resume=resume, save_every=save_every
        )
        config.evaluation.steps = eval_steps
        config.evaluation.before_train = False
        config.evaluation.after_train = False
        config.output.enabled = False
        if capacity > 1:
            config.checkpoint.state_dir = None
        if dynamic:
            config.rollout.num_generations = 2
            config.actor.dynamic_sampling = True
        trainer = PPOTrainer(
            args=config,
            train_dataset=self.helper.rows("agent"),
            eval_dataset=self.helper.rows("agent")[:1],
        )
        loop = AgentTrainingLoop(
            trainer,
            calculator_workflow(),
            config=AgentConfig(
                async_rollouts=True,
                rollout_prefetch_capacity=capacity,
                max_policy_staleness=capacity,
                on_system_failure=on_system_failure,
            ),
        )
        return trainer, loop

    async def test_fifo_overlap_and_exact_eof(self):
        trainer, loop = self.make()
        status_stream = io.StringIO()
        loop._run_reporter.stream = status_stream
        original_collect = loop.workflow.collect
        original_step = trainer.step
        collected = asyncio.Event()
        release = asyncio.Event()
        launches = []

        async def collect(rows, snapshot, **kwargs):
            launches.append((rows[0]["task_id"], snapshot.policy_version))
            if len(launches) == 2:
                collected.set()
                await release.wait()
            return await original_collect(rows, snapshot, **kwargs)

        async def step(*args, **kwargs):
            if trainer.state.global_step == 0:
                await asyncio.wait_for(collected.wait(), timeout=2)
                release.set()
            return await original_step(*args, **kwargs)

        loop.workflow.collect = collect
        trainer.step = step
        with patch.object(
            trainer, "publish_metrics", wraps=trainer.publish_metrics
        ) as publish:
            state = await loop.train()
        self.assertIn("Preparing the first agent rollout and training update", status_stream.getvalue())
        self.assertEqual(launches, [("task-0", 0), ("task-1", 0), ("task-2", 1)])
        self.assertEqual(
            [item["end_cursor"] for item in loop.update_history], [1, 2, 3]
        )
        self.assertEqual(state.data_cursor, 3)
        updates = [
            call.args[0]
            for call in publish.call_args_list
            if "rollout/async_enabled" in call.args[0]
        ]
        self.assertEqual(
            [item["rollout/policy_staleness_max"] for item in updates], [0, 1, 1]
        )
        self.assertEqual([item["rollout/queue_depth"] for item in updates], [1, 1, 0])
        self.assertGreater(updates[0]["rollout/overlap_seconds"], 0)

    async def test_pause_and_eval_boundary_resume_from_committed_row(self):
        _, loop = self.make(eval_steps=2)
        state = await loop.train(stop_after_step=1)
        checkpoint = json.loads(Path(state.checkpoint_manifest_path).read_text())
        self.assertEqual(checkpoint["state"]["data_cursor"], 1)
        self.assertEqual(checkpoint["loop"]["state"]["seed_offset"], loop._seed_offset)
        self.assertEqual(
            checkpoint["loop"]["identity"]["rollout_schedule"]["mode"], "async"
        )
        _, resumed = self.make(resume=state.checkpoint_manifest_path, eval_steps=2)
        await resumed.train()
        self.assertEqual(
            [row["policy_versions"] for row in resumed.update_history],
            [["0"], ["1"], ["2"]],
        )
        self.assertEqual(
            [row["start_cursor"] for row in resumed.update_history], [0, 1, 2]
        )
        self.assertEqual(resumed._last_eval_step, 2)

    async def test_failed_update_drains_pending_and_keeps_checkpoint(self):
        _, head = self.make()
        step_one = await head.train(stop_after_step=1)
        manifest = Path(step_one.checkpoint_manifest_path)
        original = manifest.read_bytes()
        trainer, loop = self.make(resume=str(manifest))
        collect_original = loop.workflow.collect
        entered, drained = asyncio.Event(), asyncio.Event()

        async def collect(rows, snapshot, **kwargs):
            if rows[0]["task_id"] == "task-2":
                entered.set()
                try:
                    await asyncio.Future()
                finally:
                    drained.set()
            return await collect_original(rows, snapshot, **kwargs)

        async def fail(*args, **kwargs):
            await asyncio.wait_for(entered.wait(), timeout=2)
            raise RuntimeError("optimizer failure")

        loop.workflow.collect = collect
        trainer.step = fail
        with self.assertRaisesRegex(RuntimeError, "optimizer failure"):
            await loop.train()
        self.assertTrue(drained.is_set())
        self.assertEqual(trainer.state.data_cursor, 1)
        self.assertEqual(loop._seed_offset, head._seed_offset)
        self.assertEqual(
            trainer._sample_input_tokens, head.trainer._sample_input_tokens
        )
        self.assertEqual(manifest.read_bytes(), original)
        self.assertFalse((self.root / "ppo-step-00000002.json").exists())

    async def test_failed_evaluation_is_replayed_from_saved_update(self):
        _, loop = self.make(eval_steps=2, save_every=1)

        async def fail():
            raise RuntimeError("evaluation failure")

        loop.evaluate = fail
        with self.assertRaisesRegex(RuntimeError, "evaluation failure"):
            await loop.train()
        path = self.root / "ppo-step-00000002.json"
        checkpoint = json.loads(path.read_text())
        self.assertEqual(checkpoint["state"]["data_cursor"], 2)
        self.assertIsNone(checkpoint["loop"]["state"]["last_eval_step"])
        trainer, resumed = self.make(resume=str(path), eval_steps=2, save_every=1)
        await resumed.train()
        self.assertEqual(resumed._last_eval_step, 2)
        self.assertEqual(resumed.update_history[-1]["policy_versions"], ["2"])
        self.assertEqual(trainer.state.data_cursor, 3)

    async def test_multislot_keeps_fifo_and_explicit_budget(self):
        _, loop = self.make(capacity=2)
        await loop.train()
        self.assertEqual(
            [row["policy_versions"] for row in loop.update_history],
            [["0"], ["0"], ["0"]],
        )

    async def test_multislot_replays_after_filtering_at_one_epoch_step_target(self):
        _, loop = self.make(capacity=2, on_system_failure="drop_group")
        # Three theoretical batches, but dropping task-0 leaves two updates.
        original = loop.workflow.runner.run
        seen = []

        async def drop_first_task(row, *args, **kwargs):
            seen.append(row["task_id"])
            episode = await original(row, *args, **kwargs)
            if row["task_id"] == "task-0":
                episode.status, episode.score = "sampling_failure", None
            return episode

        loop.workflow.runner.run = drop_first_task
        state = await loop.train()

        self.assertEqual(state.global_step, 3)
        self.assertEqual(state.data_cursor, 5)
        self.assertEqual(seen[:5], ["task-0", "task-1", "task-2", "task-0", "task-1"])

    async def test_multislot_26_step_target_replays_103_rows_after_filtering(self):
        trainer, loop = self.make(capacity=2, on_system_failure="drop_group")
        trainer.args.batch_size, trainer.args.max_steps = 4, 26
        template = self.helper.rows("agent")[0]
        trainer.train_dataset = [dict(template, task_id=f"task-{i}") for i in range(103)]
        original = loop.workflow.runner.run
        batches = []
        collect = loop.workflow.collect

        async def record(rows, *args, **kwargs):
            batches.append([row["task_id"] for row in rows])
            return await collect(rows, *args, **kwargs)

        async def drop(row, *args, **kwargs):
            episode = await original(row, *args, **kwargs)
            if row["task_id"] in {"task-0", "task-1", "task-2", "task-3"}:
                episode.status, episode.score = "sampling_failure", None
            return episode

        loop.workflow.collect = record
        loop.workflow.runner.run = drop
        state = await loop.train()
        self.assertEqual((state.global_step, state.data_cursor), (26, 111))
        self.assertIn(["task-100", "task-101", "task-102"], batches)
        self.assertEqual(batches[27], ["task-4", "task-5", "task-6", "task-7"])

    async def test_async_replay_stops_after_a_whole_epoch_without_updates(self):
        for capacity in (1, 2):
            with self.subTest(capacity=capacity):
                trainer, loop = self.make(capacity=capacity, on_system_failure="drop_group")
                trainer.args.max_empty_batches = 100
                original = loop.workflow.runner.run

                async def drop(row, *args, _original=original, **kwargs):
                    episode = await _original(row, *args, **kwargs)
                    episode.status, episode.score = "sampling_failure", None
                    return episode

                loop.workflow.runner.run = drop
                with self.assertRaisesRegex(ValueError, "no trainable update in epoch 1"):
                    await loop.train()
                self.assertEqual(trainer.state.data_cursor, 3)
                self.assertEqual(trainer.state.global_step, 0)

    async def test_multislot_unknown_length_replay_reports_supported_modes(self):
        class Rows:
            def __iter__(self):
                return iter(self.rows)

        trainer, loop = self.make(capacity=2)
        source = Rows()
        source.rows = trainer.train_dataset
        trainer.train_dataset = source
        with self.assertRaisesRegex(ValueError, "unknown-length iterables supports synchronous or single-slot"):
            await loop.train()

    async def test_dynamic_refill_commits_discarded_rows_and_seed_ranges(self):
        trainer, loop = self.make(dynamic=True)
        from triotune.agentrl import EpisodeScore

        class Scorer:
            async def score(self, row, episode):
                if row["task_id"] == "task-0":
                    return EpisodeScore(0.0, False)
                return EpisodeScore(
                    float(episode.sample_index), bool(episode.sample_index)
                )

        loop.workflow.runner.scorer = Scorer()
        state = await loop.train()
        self.assertEqual(state.global_step, 3)
        self.assertEqual(state.data_cursor, 5)
        self.assertEqual(
            [item["end_cursor"] for item in loop.update_history], [2, 3, 5]
        )
        stride = trainer.args.num_generations * loop.workflow.runner.limits.max_turns
        self.assertEqual(
            [item["seed_end"] for item in loop.update_history],
            [2 * stride, 3 * stride, 5 * stride],
        )

    async def test_async_max_steps_replays_rows_without_crossing_batch_boundaries(self):
        trainer, loop = self.make()
        trainer.args.max_steps = 5
        trainer.train_dataset = self.helper.rows("agent")[:2]

        state = await loop.train()

        self.assertEqual(state.global_step, 5)
        self.assertEqual(state.data_cursor, 5)
        self.assertEqual(
            [row["end_cursor"] for row in loop.update_history], [1, 2, 3, 4, 5]
        )

    async def test_async_epoch_target_replays_tasks_and_takes_precedence(self):
        trainer, loop = self.make()
        trainer.args.epochs = 2
        trainer.args.max_steps = 1

        state = await loop.train()

        self.assertEqual(state.global_step, 6)
        self.assertEqual(state.data_cursor, 6)
        self.assertEqual(
            [row["end_cursor"] for row in loop.update_history],
            [1, 2, 3, 4, 5, 6],
        )
        self.assertEqual(
            [row["start_cursor"] for row in loop.update_history],
            [0, 1, 2, 3, 4, 5],
        )

    async def test_remote_save_and_local_publish_failures_keep_previous_manifest(self):
        original_root = self.root
        for fault in ("remote", "local"):
            with self.subTest(fault=fault):
                self.root = original_root / fault
                self.root.mkdir()
                _, head = self.make(save_every=1)
                state = await head.train(stop_after_step=1)
                path = Path(state.checkpoint_manifest_path)
                original = path.read_bytes()
                trainer, resumed = self.make(save_every=1, resume=str(path))
                if fault == "remote":
                    failure = patch.object(
                        trainer, "save_checkpoint", side_effect=OSError(fault)
                    )
                else:
                    failure = patch(
                        "triotune.utils.checkpoint.os.link",
                        side_effect=OSError(fault),
                    )
                with failure, self.assertRaisesRegex(OSError, fault):
                    await resumed.train()
                self.assertEqual(path.read_bytes(), original)
                self.assertFalse((self.root / "ppo-step-00000002.json").exists())
        self.root = original_root
