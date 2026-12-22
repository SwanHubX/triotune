"""Offline checks of the actual image example entry points and submitted datums."""

import asyncio
import contextlib
import importlib.util
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import yaml

from test_multimodal_prepare import ContractProcessor, ContractTokenizer, Image
from test_sft_trainer import _Client
from triotune.cli.main import main
from triotune.trainer import SFTTrainer

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "vision"


def load_example(name):
    spec = importlib.util.spec_from_file_location(f"vision_example_{name}", EXAMPLE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


generator = load_example("generate_data")
with patch.dict("sys.modules", {"generate_data": generator}):
    python_example = load_example("train")


class VisionExamplePreviewTests(unittest.TestCase):
    def test_recipe_preview_never_loads_datasets_images_or_service(self):
        with (
            patch("triotune.cli.sft.load_dataset_bundle") as datasets,
            patch("triotune.cli.sft.SFTTrainer") as trainer,
            patch("pytrio.ServiceClient") as service,
            patch("triotune.dataset.images.resolve_image") as image,
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            self.assertEqual(main(["sft", "--config", str(EXAMPLE / "sft.yaml"), "--print-config"]), 0)
        settings = yaml.safe_load(output.getvalue())
        self.assertIsNone(settings["data"]["media"]["enabled"])
        self.assertFalse(settings["data"]["media"]["allow_remote"])
        self.assertEqual(settings["data"]["media"]["base_dir"], str(EXAMPLE / "generated"))
        self.assertEqual(settings["training"]["batch_size"], 1)
        self.assertEqual(settings["training"]["max_steps"], 1)
        self.assertEqual(settings["checkpoint"]["save_every"], 0)
        self.assertTrue(settings["checkpoint"]["sampler"]["enabled"])
        self.assertEqual(settings["checkpoint"]["sampler"]["save_every"], 0)
        for dependency in (datasets, trainer, service, image):
            dependency.assert_not_called()


@unittest.skipIf(Image is None, "Install triotune[vision].")
class VisionExampleTrainingTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.data_dir = self.root / "generated"
        generator.generate_data(self.data_dir)
        settings = yaml.safe_load((EXAMPLE / "sft.yaml").read_text(encoding="utf-8"))
        settings["output"] = {"enabled": False}
        self.recipe = self.root / "sft.yaml"
        self.recipe.write_text(yaml.safe_dump(settings), encoding="utf-8")
        self.trainers = []
        self.submissions = []
        self.evaluations = []
        service = patch("triotune.trainer.sft_trainer.trio.ServiceClient")
        self.service = service.start()
        self.addCleanup(service.stop)

    def trainer(self, **kwargs):
        client = _Client()
        tokenizer = ContractTokenizer()
        client.get_tokenizer = lambda trust_remote_code=None: tokenizer
        forward = client.forward_backward
        datums_seen = []

        def capture(datums, **options):
            datums_seen.extend(datums)
            return forward(datums, **options)

        client.forward_backward = capture
        evaluate = client.forward
        evaluation_seen = []

        def capture_evaluation(datums, **options):
            evaluation_seen.extend(datums)
            return evaluate(datums, **options)

        client.forward = capture_evaluation
        self.service.return_value.create_lora_training_client.return_value = client
        trainer = SFTTrainer(**kwargs, processor=ContractProcessor(tokenizer, self.image_lengths))
        trainer.close = AsyncMock(wraps=trainer.close)
        self.trainers.append(trainer)
        self.submissions.append(datums_seen)
        self.evaluations.append(evaluation_seen)
        return trainer

    def test_generated_image_and_image_url_paths_reach_both_entry_points(self):
        rows = generator.make_rows()
        content = rows[0]["prompt"][0]["content"]
        self.assertEqual(content[0], {"type": "image", "image": "./images/red.png"})
        self.assertEqual(
            content[2],
            {"type": "image_url", "image_url": {"url": "./images/blue.png"}},
        )
        self.assert_entry_point_parity(rows, (3, 5), ["red", "blue"])

    def test_image_url_string_shorthand_reaches_both_entry_points(self):
        rows = generator.make_rows()
        rows[0]["prompt"][0]["content"][2]["image_url"] = "./images/blue.png"
        self.assert_entry_point_parity(rows[:1], (3, 5), ["red", "blue"])

    def assert_entry_point_parity(self, rows, image_lengths, colors):
        self.image_lengths = image_lengths
        (self.data_dir / "train.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8",
        )
        # Evaluation uses the same image count expected by the test processor.
        (self.data_dir / "valid.jsonl").write_text(
            json.dumps(rows[0], ensure_ascii=False) + "\n", encoding="utf-8",
        )
        cli_output = io.StringIO()
        python_output = io.StringIO()
        with (
            patch("triotune.cli.sft.SFTTrainer", side_effect=self.trainer),
            patch.object(python_example, "SFTTrainer", side_effect=self.trainer),
            patch.object(python_example, "make_rows", return_value=rows),
        ):
            with contextlib.redirect_stdout(cli_output), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(
                    main([
                        "sft", "--config", str(self.recipe),
                        "--output-format", "json",
                    ]),
                    0,
                )
            with contextlib.redirect_stdout(python_output), contextlib.redirect_stderr(io.StringIO()):
                asyncio.run(python_example.train(python_example.load_config(self.recipe)))

        expected_images = [(self.data_dir / "images" / f"{color}.png").read_bytes()
                           for color in colors]
        self.assertEqual(len(self.submissions), 2)
        self.assertTrue(all(len(datums) == 1 for datums in self.submissions + self.evaluations))
        cli, python = [datums[0] for datums in self.submissions]
        for datum in (cli, python):
            chunks = [chunk for chunk in datum.model_input.chunks if chunk.type == "image"]
            self.assertEqual([chunk.data for chunk in chunks], expected_images)
            self.assertEqual([chunk.expected_tokens for chunk in chunks], list(image_lengths))
            targets = datum.loss_fn_inputs["target_tokens"].data
            self.assertEqual([token for token in targets if token != -100],
                             ContractTokenizer().encode("第一张红色，第二张蓝色。") + [2])
            self.assertEqual(len(datum.model_input), len(targets))
        self.assertEqual(cli.model_dump(), python.model_dump())
        self.assertEqual(self.evaluations[0][0].model_dump(), self.evaluations[1][0].model_dump())
        self.assertEqual(self.trainers[0].args.optimizer, self.trainers[1].args.optimizer)
        self.assertTrue(all(t.state.global_step == 1 for t in self.trainers))
        self.assertTrue(all(t.state.checkpoint_path for t in self.trainers))
        self.assertTrue(all(t.state.sampler_checkpoint_path for t in self.trainers))
        result = json.loads(cli_output.getvalue())
        self.assertEqual(result["checkpoint_path"], self.trainers[0].state.checkpoint_path)
        self.assertEqual(
            result["sampler_checkpoint_path"],
            self.trainers[0].state.sampler_checkpoint_path,
        )
        self.assertIn("Train checkpoint:", python_output.getvalue())
        self.assertIn("Sampler weights:", python_output.getvalue())
        self.trainers[1].close.assert_awaited_once()

    def test_python_resolves_yaml_base_dir_from_another_working_directory(self):
        self.image_lengths = (3, 5)
        recipe_dir = self.root / "config"
        recipe_dir.mkdir()
        settings = yaml.safe_load(self.recipe.read_text(encoding="utf-8"))
        settings["data"]["media"]["base_dir"] = "../generated"
        recipe = recipe_dir / "sft.yaml"
        recipe.write_text(yaml.safe_dump(settings), encoding="utf-8")
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(recipe_dir)
        with (
            patch.object(python_example, "SFTTrainer", side_effect=self.trainer),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            asyncio.run(python_example.train(python_example.load_config(recipe)))
        self.assertEqual(self.trainers[0].args.data.media.base_dir, str(self.data_dir))
        self.assertEqual(self.trainers[0].state.global_step, 1)
        self.trainers[0].close.assert_awaited_once()

    def test_explicit_data_dir_overrides_yaml_base_dir(self):
        self.image_lengths = (3, 5)
        config = python_example.load_config(self.recipe)
        config.data.media.base_dir = str(self.root / "missing")
        with (
            patch.object(python_example, "SFTTrainer", side_effect=self.trainer),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            asyncio.run(python_example.train(config, self.data_dir))
        self.assertEqual(self.trainers[0].state.global_step, 1)
        self.trainers[0].close.assert_awaited_once()

    def test_generator_rows_match_files_and_images_decode(self):
        rows = [json.loads(line) for line in (self.data_dir / "train.jsonl").read_text().splitlines()]
        self.assertEqual(rows, generator.make_rows())
        valid = [json.loads(line) for line in (self.data_dir / "valid.jsonl").read_text().splitlines()]
        self.assertEqual(valid, rows[:1])
        for color, rgb in (("red", (255, 0, 0)), ("blue", (0, 0, 255))):
            with Image.open(self.data_dir / "images" / f"{color}.png") as image:
                self.assertEqual(image.size, (56, 56))
                self.assertEqual(image.getpixel((0, 0)), rgb)

    def test_python_missing_image_fails_and_closes_trainer(self):
        self.image_lengths = (3, 5)
        (self.data_dir / "images" / "red.png").unlink()
        with (
            patch.object(python_example, "SFTTrainer", side_effect=self.trainer),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
            self.assertRaisesRegex(ValueError, r"Dataset row 0.*image is unreadable"),
        ):
            asyncio.run(python_example.train(python_example.load_config(self.recipe), self.data_dir))
        self.trainers[0].close.assert_awaited_once()
        self.assertEqual(self.submissions[0], [])


if __name__ == "__main__":
    unittest.main()
