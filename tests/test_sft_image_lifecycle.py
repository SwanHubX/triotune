"""Image SFT explicitly limits resume and releases decoder-owned resources."""

import base64
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pytrio.types import EncodedTextChunk, ImageChunk, ModelInput

from test_multimodal_prepare import ContractProcessor, ContractTokenizer, Image, png
from test_sft_trainer import _Client
from triotune.dataset import PreparedInput
from triotune.trainer import SFTConfig, SFTTrainer


class ImageCheckpointGuardTests(unittest.TestCase):
    def test_image_mode_rejects_manifests_and_train_uri_before_side_effects(self):
        settings = [
            {"state_dir": "/unused/checkpoints"},
            {"resume_from": "/unused/manifest.json"},
            {"resume_from": "trio://run-id/weights/sft-trainer-step-00000001"},
        ]
        with patch("triotune.trainer.sft_trainer.TrainingCheckpoint") as checkpoint, patch(
            "triotune.trainer.sft_trainer.trio.ServiceClient"
        ) as service, patch("triotune.dataset.load.load_rows") as load:
            for options in settings:
                with self.subTest(options=options), self.assertRaisesRegex(
                    ValueError, "Image SFT checkpoint recovery is not supported"
                ):
                    SFTTrainer(
                        "test-model", args=SFTConfig(
                            data={"media": {"enabled": True}}, checkpoint=options,
                        ),
                        train_dataset=[{"messages": []}],
                    )
            checkpoint.assert_not_called()
            service.assert_not_called()
            load.assert_not_called()

    def test_guard_does_not_inspect_or_serialize_runtime_input(self):
        full = PreparedInput(ModelInput(chunks=[
            ImageChunk(data=b"image", format="png", expected_tokens=1),
            EncodedTextChunk(tokens=[11]),
        ]))
        for source in (b"image", full, full.model_input):
            with self.subTest(source=type(source)), patch(
                "triotune.trainer.sft_trainer.trio.ServiceClient"
            ) as service:
                with self.assertRaisesRegex(ValueError, "content is not verified"):
                    SFTTrainer(
                        "test-model", args=SFTConfig(
                            data={"media": {"enabled": True}},
                            checkpoint={"state_dir": "/unused/checkpoints"},
                        ), train_dataset=[{"model_input": source}],
                    )
                service.assert_not_called()


@unittest.skipIf(Image is None, "Install triotune[vision].")
class ImageSFTLifecycleTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.client = _Client()
        self.tokenizer = ContractTokenizer()
        self.client.get_tokenizer = lambda: self.tokenizer
        self.processor = ContractProcessor(self.tokenizer, (3,))
        self.seen = []
        native = self.processor.apply_chat_template

        def capture(messages, **kwargs):
            self.seen.extend(
                block["image"]
                for message in messages if isinstance(message["content"], list)
                for block in message["content"] if block["type"] == "image"
            )
            return native(messages, **kwargs)

        self.processor.apply_chat_template = capture
        service = patch("triotune.trainer.sft_trainer.trio.ServiceClient")
        self.service = service.start()
        self.addCleanup(service.stop)
        self.service.return_value.create_lora_training_client.return_value = self.client
        self.service.return_value.create_training_client_from_state.return_value = self.client

    def row(self, source):
        return {"messages": [
            {"role": "user", "content": [
                {"type": "image", "image": source}, {"type": "text", "text": "Q"},
            ]},
            {"role": "assistant", "content": "A"},
        ]}

    def trainer(self, rows, output, **kwargs):
        return SFTTrainer(
            "test-model",
            args=SFTConfig(
                data={"media": {"enabled": True}}, output={"output_dir": str(output)},
                max_steps=1, **kwargs,
            ),
            train_dataset=rows, processor=self.processor,
        )

    def assert_decoders_closed(self):
        self.assertTrue(self.seen)
        for image in self.seen:
            with self.assertRaises(ValueError):
                image.getpixel((0, 0))

    def assert_safe_json(self, root, data):
        files = list(Path(root).rglob("*.json")) + list(Path(root).rglob("*.jsonl"))
        self.assertTrue(files)
        for path in files:
            text = path.read_text()
            for line in ([text] if path.suffix == ".json" else text.splitlines()):
                json.loads(line)
            self.assertNotIn(base64.b64encode(data).decode(), text)
            self.assertNotIn(repr(data), text)
            self.assertNotIn("PIL.", text)
            self.assertNotIn("pixel_values", text)

    async def test_bytes_train_keeps_remote_save_order_and_records_resume_limit(self):
        data = png("red")
        with tempfile.TemporaryDirectory() as directory:
            trainer = self.trainer([self.row(data)], directory, save_every=1)
            try:
                await trainer.train()
                self.assertEqual(self.client.events, ["forward", "optim", "sft-trainer-step-00000001"])
                self.assertEqual(trainer.state.checkpoint_path, "checkpoint://sft-trainer-step-00000001")
                run = json.loads(trainer._artifacts.paths.run.read_text())
                self.assertEqual(run["metadata"]["image_checkpoint_resume"]["status"], "unsupported")
                self.assertIsNone(trainer.state.checkpoint_manifest_path)
                self.assert_decoders_closed()
            finally:
                await trainer.close()
            self.assert_safe_json(directory, data)

    async def test_weights_initialization_starts_new_run_and_keeps_image_training(self):
        with tempfile.TemporaryDirectory() as directory:
            trainer = self.trainer(
                [self.row(png("red"))], directory,
                checkpoint={"weights_from": "trio://previous/sampler-weights/export"},
            )
            try:
                self.service.return_value.create_training_client_from_state.assert_called_once()
                self.service.return_value.create_lora_training_client.assert_not_called()
                self.assertEqual(trainer.state.global_step, 0)
                self.assertEqual(trainer.state.optimizer_steps, 0)
                await trainer.train()
                self.assertEqual(trainer.state.global_step, 1)
                self.assertTrue(self.client.datums[0].model_input.has_images)
            finally:
                await trainer.close()

    async def test_caller_pil_survives_training_and_is_never_written_to_json(self):
        with Image.new("RGB", (24, 24), "blue") as original, tempfile.TemporaryDirectory() as directory:
            trainer = self.trainer([self.row(original)], directory)
            try:
                await trainer.train()
                self.assert_decoders_closed()
                self.assertEqual(original.getpixel((0, 0)), (0, 0, 255))
            finally:
                await trainer.close()
            self.assert_safe_json(directory, png("blue"))

    async def test_processor_failure_releases_images_and_records_failed_run(self):
        native = self.processor.apply_chat_template

        def fail(messages, **kwargs):
            native(messages, **kwargs)
            raise RuntimeError("processor failed")

        self.processor.apply_chat_template = fail
        with tempfile.TemporaryDirectory() as directory:
            data = png("red")
            trainer = self.trainer([self.row(data)], directory)
            try:
                with self.assertRaisesRegex(ValueError, "native processor failed"):
                    await trainer.train()
                self.assert_decoders_closed()
                self.assertEqual(self.client.events, [])
                self.assertFalse(trainer._checkpoint.in_train_loop)
                result = json.loads(trainer._artifacts.paths.result.read_text())
                self.assertEqual(result["status"], "failed")
            finally:
                await trainer.close()
            self.assert_safe_json(directory, data)

    async def test_forward_failure_releases_images_without_optim_or_save(self):
        self.client.fail_forward = True
        with tempfile.TemporaryDirectory() as directory:
            data = png("red")
            trainer = self.trainer([self.row(data)], directory)
            try:
                with self.assertRaisesRegex(RuntimeError, "forward failed"):
                    await trainer.train()
                self.assert_decoders_closed()
                self.assertEqual(self.client.events, ["forward"])
                self.assertFalse(trainer._checkpoint.in_train_loop)
                result = json.loads(trainer._artifacts.paths.result.read_text())
                self.assertEqual(result["status"], "failed")
            finally:
                await trainer.close()
            self.assert_safe_json(directory, data)


if __name__ == "__main__":
    unittest.main()
