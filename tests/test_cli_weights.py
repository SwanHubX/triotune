"""Exercise the weights CLI through the public entry point with mocked APIs."""

from __future__ import annotations

import io
import json
import logging
import os
import subprocess
import sys
import tarfile
import tempfile
import traceback
import unittest
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tests.test_policy_cli import invoke
from triotune.cli.main import main
from triotune.weights import ModelCardConfig, ReleaseResult, WeightsPublishError
from triotune.weights.compat import CheckpointRestClient


_DOWNLOAD = ("download", "--checkpoint-id", "ckpt_example", "--output-dir", "checkpoints")
_BUILD = ("--base-model", "./base", "--adapter-path", "./adapter", "--output-path", "./output")
_PUBLISH = ("publish", "--model-path", "./output", "--repo-id", "namespace/model", "--hub")
_RELEASE_OPTIONS = {
    "--checkpoint-id": "ckpt_example", "--base-model": "./base",
    "--artifact": "merged", "--hub": "huggingface",
    "--repo-id": "namespace/model", "--output-dir": "./release",
}


def _release_args(**overrides):
    """Build release arguments with an option removed when its value is None."""

    return ("weights", "release", *(
        part for option, value in {**_RELEASE_OPTIONS, **overrides}.items()
        if value is not None for part in (option, value)
    ))


class WeightsCliTests(unittest.TestCase):
    def test_help_registers_five_actions_without_loading_weights_dependencies(self):
        # Start in a separate interpreter so prior tests cannot mask an eager
        # weights import. The existing root import can already load PyTRIO.
        result = subprocess.run(
            [sys.executable, "-c", """
import sys
from triotune.cli.main import main

def operation_modules():
    return {
        name for name in sys.modules
        if name.split('.')[0] in {'pytrio', 'torch', 'transformers', 'huggingface_hub', 'modelscope_hub'}
        or name == 'triotune.weights' or name.startswith('triotune.weights.')
    }

before = operation_modules()
assert 'triotune.weights' not in before
for action in [[], ['download'], ['merge'], ['adapter'], ['publish'], ['release']]:
    assert main(['weights', *action, '--help']) == 0
assert not operation_modules() - before
"""],
            capture_output=True, text=True, check=True,
        )
        self.assertIn("{download,merge,adapter,publish,release}", result.stdout)
        for option in ("--archive-only", "--merge-strategy", "--adapter-path", "--model-card"):
            self.assertIn(option, result.stdout)
        self.assertIn("HF_TOKEN", result.stdout)
        self.assertIn("MODELSCOPE_API_TOKEN", result.stdout)

    def test_existing_root_routes_and_version(self):
        for args, expected in (
            (("sft",), "triotune sft"),
            (("rl", "train"), "triotune rl train"),
            (("agent", "train"), "triotune agent train"),
            (("infer",), "triotune infer"),
            (("eval",), "triotune eval"),
        ):
            with self.subTest(args=args):
                status, output, error = invoke(*args, "--help")
                self.assertEqual(status, 0, error)
                self.assertIn(expected, output)
        status, output, error = invoke("--version")
        self.assertEqual(status, 0, error)
        self.assertTrue(output.startswith("triotune "))

    def test_parser_rejects_missing_arguments_empty_values_and_invalid_flags(self):
        for args, expected in (
            ((), "action"),
            (("download",), "--checkpoint-id"),
            (("merge",), "--base-model"),
            (("adapter",), "--adapter-path"),
            (("publish",), "--hub"),
            (("download", "--checkpoint-id", " ", "--output-dir", "out"), "must not be empty"),
            (("download", "--checkpoint-id", "id", "--output-dir", ""), "must not be empty"),
            (("merge", *_BUILD, "--base-source", "invalid"), "invalid choice"),
            (("merge", *_BUILD, "--dtype", "invalid"), "invalid choice"),
            (("merge", *_BUILD, "--merge-strategy", "invalid"), "invalid choice"),
            (("adapter", *_BUILD, "--base-source", "modelscope"), "unrecognized arguments"),
            ((*_PUBLISH, "invalid"), "invalid choice"),
            (("publish", "--model-path", "out", "--repo-id", " ", "--hub", "huggingface"), "must not be empty"),
            ((*_PUBLISH, "huggingface", "--private", "--public"), "not allowed with argument"),
            (("release",), "--artifact"),
        ):
            with self.subTest(args=args):
                status, output, error = invoke("weights", *args)
                self.assertEqual(status, 2, error)
                self.assertEqual(output, "")
                self.assertIn(expected, error)

    def test_download_prints_actual_path_and_explicitly_disables_resume_by_default(self):
        with patch("triotune.weights.download", return_value=Path("checkpoints/nested")) as download:
            status, output, error = invoke("weights", *_DOWNLOAD)
            self.assertEqual((status, output, error), (0, "checkpoints/nested\n", ""))
            download.assert_called_once_with(
                checkpoint_id="ckpt_example", output_dir=Path("checkpoints"),
                extract=True, resume=False, overwrite=False, api_key=None, show_progress=True,
                reuse_existing=True,
            )

        for flag, resume in (("--resume", True), ("--no-resume", False)):
            with self.subTest(flag=flag), patch(
                "triotune.weights.download", return_value=Path("checkpoints/ckpt_example.tar")
            ) as download:
                status, output, error = invoke(
                    "weights", *_DOWNLOAD, "--archive-only", flag, "--overwrite", "--api-key", "fake-download-key",
                )
                self.assertEqual((status, output, error), (0, "checkpoints/ckpt_example.tar\n", ""))
                download.assert_called_once_with(
                    checkpoint_id="ckpt_example", output_dir=Path("checkpoints"),
                    extract=False, resume=resume, overwrite=True, api_key="fake-download-key",
                    show_progress=True, reuse_existing=True,
                )

    def test_download_renders_progress_on_stderr_and_only_the_path_on_stdout(self):
        def transfer(checkpoint_id, destination, *, resume, on_progress):
            self.assertEqual(checkpoint_id, "ckpt_example")
            self.assertFalse(resume)
            on_progress(0, 4)
            destination.write_bytes(b"data")
            on_progress(4, 4)
            return SimpleNamespace(result=lambda: None)

        with tempfile.TemporaryDirectory() as directory:
            status, output, error = self._download_with_fixture(directory, transfer)
            archive = Path(directory).resolve() / "ckpt_example.tar"
            self.assertEqual(status, 0)
            self.assertEqual(output, f"{archive}\n")
            self.assertIn("Downloading checkpoint", error)
            self.assertIn("100%", error)
            self.assertEqual(archive.read_bytes(), b"data")

    def test_download_keeps_legacy_resume_available_without_progress_callbacks(self):
        def transfer(checkpoint_id, destination, *, resume):
            self.assertEqual(checkpoint_id, "ckpt_example")
            self.assertTrue(resume)
            self.assertEqual(destination.read_bytes(), b"par")
            destination.write_bytes(b"partial")
            return SimpleNamespace(result=lambda: None)

        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory).resolve() / "ckpt_example.tar"
            archive.write_bytes(b"par")
            status, output, error = self._download_with_fixture(directory, transfer, "--resume")
            self.assertEqual((status, output), (0, f"{archive}\n"))
            self.assertEqual(error, f"INFO: Checkpoint archive downloaded: {archive}\n")
            self.assertEqual(archive.read_bytes(), b"partial")

    def test_download_reuses_a_valid_local_checkpoint_and_reports_it_at_info(self):
        module = import_module("triotune.weights.download")
        with tempfile.TemporaryDirectory() as directory, patch.object(
            module, "create_checkpoint_rest_client"
        ) as create_client:
            root = Path(directory).resolve()
            archive = root / "ckpt_example.tar"
            with tarfile.open(archive, "w") as fixture:
                for name, content in (("adapter_config.json", b"{}"), ("adapter_model.safetensors", b"fixture")):
                    member = tarfile.TarInfo(f"nested/{name}")
                    member.size = len(content)
                    fixture.addfile(member, io.BytesIO(content))
            args = ("weights", "download", "--checkpoint-id", "ckpt_example", "--output-dir", directory)
            adapter = root / "ckpt_example" / "nested"
            for message in ("Extracted local archive to", "Reusing"):
                status, output, error = invoke(*args)
                self.assertEqual((status, output), (0, f"{adapter}\n"))
                self.assertEqual(error, f"INFO: Checkpoint already downloaded. {message} {adapter}\n")

            archive.write_bytes(b"invalid tar")
            status, output, error = invoke(*args)
            self.assertEqual((status, output), (1, ""))
            self.assertIn("Cached checkpoint archive is invalid", error)
            create_client.assert_not_called()

    def _download_with_fixture(self, directory, transfer, *args):
        """Replace only the SDK client so the CLI uses the real progress renderer."""

        module = import_module("triotune.weights.download")
        client = CheckpointRestClient(SimpleNamespace(download_checkpoint=transfer))
        with patch.object(module, "create_checkpoint_rest_client", return_value=client):
            return invoke("weights", "download", "--checkpoint-id", "ckpt_example",
                          "--output-dir", directory, "--archive-only", *args)

    def test_argparse_masks_credentials_on_unrecognized_arguments(self):
        for flag in (("--token", "misplaced-secret"), ("--api-key=misplaced-secret",)):
            with self.subTest(flag=flag):
                status, output, error = invoke("weights", "merge", *_BUILD, *flag)
                self.assertEqual((status, output), (2, ""))
                self.assertIn("unrecognized arguments:", error)
                self.assertIn("[redacted]", error)
                self.assertNotIn("misplaced-secret", error)

    def test_merge_preserves_defaults_and_maps_explicit_options_to_either_builder(self):
        with (
            patch("triotune.weights.build_hf_model", return_value=Path("merged-hf")) as hf,
            patch("triotune.weights.build_ms_model", return_value=Path("merged-ms")) as ms,
        ):
            status, output, error = invoke("weights", "merge", *_BUILD)
            self.assertEqual((status, output, error), (0, "merged-hf\n", ""))
            common = dict(base_model="./base", adapter_path=Path("adapter"), output_path=Path("output"))
            hf.assert_called_once_with(**common, trust_remote_code=False)
            ms.assert_not_called()

            status, output, error = invoke(
                "weights", "merge", *_BUILD, "--base-source", "modelscope",
                "--dtype", "float32", "--merge-strategy", "full", "--trust-remote-code",
            )
            self.assertEqual((status, output, error), (0, "merged-ms\n", ""))
            ms.assert_called_once_with(**common, dtype="float32", merge_strategy="full", trust_remote_code=True)
            self.assertEqual(hf.call_count, 1)

    def test_adapter_uses_the_public_peft_builder(self):
        with patch("triotune.weights.build_lora_adapter", return_value=Path("peft")) as build:
            status, output, error = invoke("weights", "adapter", *_BUILD, "--trust-remote-code")
        self.assertEqual((status, output, error), (0, "peft\n", ""))
        build.assert_called_once_with(
            base_model="./base", adapter_path=Path("adapter"),
            output_path=Path("output"), trust_remote_code=True,
        )

    def test_publish_routes_visibility_token_and_card_by_hub(self):
        card = ModelCardConfig(base_model="namespace/base", tags=["lora"])
        for hub, method, flag, visibility, filename, data, url in (
            ("huggingface", "publish_to_hf_hub", (), {"private": True},
             "card.json", json.dumps({"base_model": card.base_model, "tags": card.tags}),
             "https://huggingface.co/namespace/model"),
            ("modelscope", "publish_to_ms_hub", ("--public",), {"visibility": "public"},
             "card.yaml", "base_model: namespace/base\ntags: [lora]\n",
             "https://www.modelscope.cn/models/namespace/model"),
        ):
            with (
                self.subTest(hub=hub),
                tempfile.TemporaryDirectory() as directory,
                patch(f"triotune.weights.{method}", return_value=url) as publish,
            ):
                path = Path(directory, filename)
                path.write_text(data, encoding="utf-8")
                status, output, error = invoke(
                    "weights", *_PUBLISH, hub, *flag, "--model-card", str(path), "--token", "fake-hub-token",
                )
                self.assertEqual((status, output, error), (0, f"{url}\n", ""))
                publish.assert_called_once_with(
                    model_path=Path("output"), repo_id="namespace/model",
                    token="fake-hub-token", model_card=card, **visibility,
                )

    def test_invalid_model_cards_fail_before_uploading(self):
        cases = (
            ("bad.yaml", "base_model: model\nunknown: private-card-value\n", "'unknown'"),
            ("list.json", '["not a mapping"]', "must be a mapping"),
            ("invalid.json", "{ do not echo this }", "Could not read"),
            ("missing-base.yaml", "tags: [lora]", "'base_model'"),
            ("missing.yaml", None, "Could not read"),
        )
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("triotune.weights.publish_to_hf_hub") as publish,
        ):
            for name, content, expected in cases:
                with self.subTest(name=name):
                    path = Path(directory, name)
                    if content is not None:
                        path.write_text(content, encoding="utf-8")
                    status, output, error = invoke("weights", *_PUBLISH, "huggingface", "--model-card", str(path))
                    self.assertEqual((status, output), (1, ""))
                    self.assertIn(str(path), error)
                    self.assertIn(expected, error)
                    self.assertNotIn("private-card-value", error)
                    self.assertNotIn("do not echo this", error)
            publish.assert_not_called()

    def test_api_errors_are_safe_and_debug_keeps_a_traceback(self):
        token = "fake-hub-token"
        key = "fake-pytrio-key"
        signed_url = "https://example.invalid/weights?signature=secret"

        def fail(**kwargs):
            try:
                raise OSError(signed_url)
            except OSError as cause:
                error = RuntimeError(f"upload failed with {token} or {key}")
                error.__notes__ = [f"details from {signed_url}"]
                raise error from cause

        args = ("weights", *_PUBLISH, "huggingface", "--token", token)
        with (
            patch.dict(os.environ, {"PYTRIO_API_KEY": key}),
            patch("triotune.weights.publish_to_hf_hub", side_effect=fail),
        ):
            status, output, error = invoke(*args)
            self.assertEqual((status, output), (1, ""))
            self.assertIn("upload failed", error)
            self.assertIn("details from [redacted URL]", error)
            try:
                main(["--debug", *args])
            except RuntimeError:
                debug = traceback.format_exc()
            else:
                self.fail("--debug must propagate the failure")
        self.assertIn("Traceback", debug)
        self.assertIn("in fail", debug)
        for secret in (token, key, signed_url):
            self.assertNotIn(secret, error)
            self.assertNotIn(secret, debug)


class ReleaseCliTests(unittest.TestCase):
    def test_release_help_required_options_and_choices(self):
        status, output, error = invoke("weights", "release", "--help")
        self.assertEqual(status, 0, error)
        for option in (*_RELEASE_OPTIONS, "--base-source", "--dtype", "--merge-strategy",
                       "--public", "--private", "--token", "--api-key", "--trust-remote-code", "--model-card"):
            self.assertIn(option, output)

        for option in _RELEASE_OPTIONS:
            with self.subTest(missing=option):
                status, output, error = invoke(*_release_args(**{option: None}))
                self.assertEqual((status, output), (2, ""))
                self.assertIn(option, error)
        for option in ("--artifact", "--base-source", "--hub", "--dtype", "--merge-strategy"):
            with self.subTest(invalid=option):
                status, output, error = invoke(*_release_args(**{option: "invalid"}))
                self.assertEqual((status, output), (2, ""))
                self.assertIn("invalid choice", error)
        status, output, error = invoke(*_release_args(), "--private", "--public")
        self.assertEqual((status, output), (2, ""))
        self.assertIn("not allowed with argument", error)

    def test_adapter_rejects_explicit_merge_flags_even_if_they_equal_defaults(self):
        with patch("triotune.weights.release") as release:
            for flag, value in (
                ("--base-source", "huggingface"), ("--dtype", "bfloat16"), ("--merge-strategy", "auto"),
            ):
                with self.subTest(flag=flag):
                    status, output, error = invoke(*_release_args(**{"--artifact": "adapter", flag: value}))
                    self.assertEqual((status, output), (1, ""))
                    self.assertIn(f"{flag} require --artifact merged", error)
            release.assert_not_called()

    def test_release_calls_api_once_with_card_credentials_and_explicit_merge_flags(self):
        card = ModelCardConfig(base_model="namespace/base")
        result = ReleaseResult(
            "ckpt_example", "merged", Path("release/artifact"), "modelscope", "namespace/model",
            "https://www.modelscope.cn/models/namespace/model",
        )

        def finish(**options):
            logging.getLogger("triotune.weights.release").info("Publishing release artifact.")
            return result

        with tempfile.TemporaryDirectory() as directory, patch(
            "triotune.weights.release", side_effect=finish,
        ) as release:
            path = Path(directory) / "card.yaml"
            path.write_text("base_model: namespace/base\n", encoding="utf-8")
            status, output, error = invoke(
                *_release_args(**{"--hub": "modelscope"}), "--base-source", "modelscope",
                "--dtype", "float16", "--merge-strategy", "full", "--trust-remote-code", "--public",
                "--model-card", str(path), "--token", "fake-hub-token", "--api-key", "fake-pytrio-key",
            )
        release.assert_called_once_with(
            checkpoint_id="ckpt_example", base_model="./base", artifact="merged", hub="modelscope",
            repo_id="namespace/model", output_dir=Path("release"), private=False, model_card=card,
            token="fake-hub-token", api_key="fake-pytrio-key", base_source="modelscope",
            dtype="float16", merge_strategy="full", trust_remote_code=True, show_progress=True,
        )
        self.assertEqual(status, 0)
        self.assertEqual(error, "INFO: Publishing release artifact.\n")
        self.assertEqual(output.splitlines(), [
            "Checkpoint: ckpt_example", "Artifact: release/artifact", "Hub: modelscope",
            "Repository: namespace/model", "URL: https://www.modelscope.cn/models/namespace/model",
        ])

    def test_release_preserves_api_defaults_when_merge_flags_and_card_are_omitted(self):
        for artifact in ("adapter", "merged"):
            with self.subTest(artifact=artifact), patch("triotune.weights.release") as release:
                release.return_value = ReleaseResult(
                    "ckpt_example", artifact, Path("release/artifact"), "huggingface", "namespace/model",
                    "https://huggingface.co/namespace/model",
                )
                status, _, error = invoke(*_release_args(**{"--artifact": artifact}))
                self.assertEqual((status, error), (0, ""))
                release.assert_called_once_with(
                    checkpoint_id="ckpt_example", base_model="./base", artifact=artifact, hub="huggingface",
                    repo_id="namespace/model", output_dir=Path("release"), private=True,
                    model_card=None, token=None, api_key=None, trust_remote_code=False, show_progress=True,
                )

    def test_invalid_card_stops_before_release(self):
        token = "fake-card-token"
        with tempfile.TemporaryDirectory() as directory, patch("triotune.weights.release") as release:
            path = Path(directory) / "card.yaml"
            path.write_text(f"base_model: base\n{token}: invalid\n", encoding="utf-8")
            status, output, error = invoke(*_release_args(), "--model-card", str(path), "--token", token)
        self.assertEqual((status, output), (1, ""))
        self.assertIn(f"Unknown model-card fields in {path}", error)
        self.assertNotIn(token, error)
        release.assert_not_called()

    def test_failed_release_lists_retained_artifact_and_redacts_credentials(self):
        token, key = "fake-hub-token", "fake-pytrio-key"
        signed_url = "https://example.invalid/weights?signature=secret"
        failure = WeightsPublishError(f"Upload failed with {token} and {key} at {signed_url}",
                                      local_path=Path("/tmp/release/artifact"))
        args = (*_release_args(), "--token", token, "--api-key", key)
        with patch("triotune.weights.release", side_effect=failure) as release:
            status, output, error = invoke(*args)
            self.assertEqual(release.call_count, 1)
            try:
                main(["--debug", *args])
            except RuntimeError:
                debug = traceback.format_exc()
            else:
                self.fail("--debug must propagate the release failure")
        self.assertEqual((status, output), (1, ""))
        self.assertIn("Traceback", debug)
        for diagnostic in (error, debug):
            self.assertIn("Artifact retained at /tmp/release/artifact.", diagnostic)
            for secret in (token, key, signed_url):
                self.assertNotIn(secret, diagnostic)
