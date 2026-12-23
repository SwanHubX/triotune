"""Exercise the supported SwanLab APIs with the real SDK in offline mode."""

import tempfile
import unittest
from contextlib import ExitStack
from functools import partial
from unittest.mock import patch

import swanlab

from triotune.trainer import SFTConfig
from triotune.utils.metrics import MetricsAPI


class RecordingCallback(swanlab.Callback):
    """Observe SDK delivery through its public callback interface."""

    name = "triotune-compatibility"

    def __init__(self):
        self.scalars = []
        self.media = []
        self.finishes = []

    def on_scalar_flush(self, scalar_records, *args, **kwargs):
        self.scalars.extend(
            (record.key, record.step, record.value.number)
            for record in scalar_records
        )

    def on_media_flush(self, media_records, *args, **kwargs):
        self.media.extend(record.key for record in media_records)

    def on_run_finished(self, state, error=None, *args, **kwargs):
        self.finishes.append((state, error))


class SwanLabCompatibilityTests(unittest.TestCase):
    def test_metrics_text_and_pending_window_survive_success_and_failure(self):
        for state, error in (("success", None), ("crashed", "training failed")):
            with (
                self.subTest(state=state),
                tempfile.TemporaryDirectory() as folder,
                ExitStack() as cleanup,
            ):
                callback = RecordingCallback()
                init = partial(swanlab.init, mode="offline", callbacks=[callback])
                with patch("triotune.utils.metrics.swanlab.init", side_effect=init):
                    api = MetricsAPI.from_config(
                        SFTConfig(
                            report_to="swanlab",
                            project="triotune-compatibility",
                            run_name=state,
                            log_dir=folder,
                            logging_steps=3,
                        ),
                        default_name="fallback",
                        metadata={"model": "test/model"},
                    )
                cleanup.callback(api.finish, state="crashed", error="test cleanup")
                self.assertEqual(api._run.config["model"], "test/model")
                api.record({"train/loss": 1.0}, step=1)
                api.record({"train/loss": 3.0}, step=2)
                api.publish({"eval/loss": 0.5}, step=2)
                api.log_text(
                    key="sample/text",
                    data=["first", "second"],
                    caption=["Prompt 1", "Prompt 2"],
                    step=2,
                )
                api.finish(state=state, error=error)
                api.finish()

                self.assertIn(("train/loss", 2, 2.0), callback.scalars)
                self.assertIn(("eval/loss", 2, 0.5), callback.scalars)
                self.assertIn("sample/text", callback.media)
                self.assertEqual(callback.finishes, [(state, error)])
                self.assertFalse(api.enabled)

    def test_empty_run_finishes_without_metrics(self):
        callback = RecordingCallback()
        with tempfile.TemporaryDirectory() as folder, ExitStack() as cleanup:
            init = partial(swanlab.init, mode="offline", callbacks=[callback])
            with patch("triotune.utils.metrics.swanlab.init", side_effect=init):
                api = MetricsAPI.from_config(
                    SFTConfig(
                        report_to="swanlab",
                        project="triotune-compatibility",
                        log_dir=folder,
                    ),
                    default_name="empty",
                    metadata={},
                )
            cleanup.callback(api.finish, state="crashed", error="test cleanup")
            api.finish()
            self.assertEqual(callback.scalars, [])
            self.assertEqual(callback.media, [])
            self.assertEqual(callback.finishes, [("success", None)])
