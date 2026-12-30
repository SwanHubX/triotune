"""Exercise the release state machine with offline SDK and Hub operations."""

from __future__ import annotations

import json
import tarfile
import tempfile
import traceback
import unittest
from contextlib import ExitStack
from dataclasses import FrozenInstanceError
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
from unittest.mock import Mock, patch

from triotune import weights
from triotune.weights import (
    WeightsArtifactError,
    WeightsBuildError,
    WeightsDownloadError,
    WeightsPublishError,
)

BASE_MODEL = "Qwen/Qwen3.5-4B"
REPO_ID = "org/model"
HF_URL = f"https://huggingface.co/{REPO_ID}"
MS_URL = f"https://www.modelscope.cn/models/{REPO_ID}"


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve() / "release"
        self.manifest = self.root / "release-manifest.json"
        self.artifact = self.root / "artifact"
        self.archive = self.root / "checkpoint" / "ckpt_sample.tar"
        self.adapter = self.root / "checkpoint" / "ckpt_sample" / "nested"
        self.calls = Mock()
        stages = {
            "download": self._download_fixture,
            "build_hf_model": self._build_model_fixture,
            "build_ms_model": self._build_model_fixture,
            "build_lora_adapter": self._build_adapter_fixture,
            "publish_to_hf_hub": self._publish_hf,
            "publish_to_ms_hub": self._publish_ms,
        }
        # Resolve the submodule directly. The public package attribute
        # weights.release is the function the tests call.
        module = import_module("triotune.weights.release")
        for name, side_effect in stages.items():
            stage = stack.enter_context(patch.object(module, name, side_effect=side_effect))
            self.calls.attach_mock(stage, name)

    # These fixtures satisfy the same file contracts used for resume checks.
    # Tensor payloads are unnecessary because the builders are mocked here.
    @staticmethod
    def _build_adapter_fixture(*, output_path, **kwargs):
        output_path.mkdir(parents=True)
        (output_path / "adapter_config.json").write_text("{}", encoding="utf-8")
        (output_path / "adapter_model.safetensors").touch()
        return output_path

    def _download_fixture(self, *, checkpoint_id, output_dir, api_key, show_progress):
        self.assertFalse(self.manifest.exists())
        adapter = self._build_adapter_fixture(output_path=output_dir / checkpoint_id / "nested")
        with tarfile.open(output_dir / f"{checkpoint_id}.tar", "w") as archive:
            archive.add(adapter.parent, arcname=checkpoint_id)
        return adapter

    def _build_model_fixture(self, *, output_path, **kwargs):
        self.assertEqual(self._state()["completed_stage"], "downloaded")
        output_path.mkdir()
        (output_path / "config.json").write_text("{}", encoding="utf-8")
        (output_path / "model.safetensors").touch()
        return output_path

    def _publish_hf(self, **kwargs):
        self.assertEqual(self._state()["completed_stage"], "built")
        return HF_URL

    def _publish_ms(self, **kwargs):
        self.assertEqual(self._state()["completed_stage"], "built")
        return MS_URL

    def _release(self, **overrides):
        return weights.release(**{
            "checkpoint_id": "ckpt_sample",
            "base_model": BASE_MODEL,
            "artifact": "merged",
            "base_source": "huggingface",
            "hub": "huggingface",
            "repo_id": REPO_ID,
            "output_dir": self.root,
            **overrides,
        })

    def _state(self):
        return json.loads(self.manifest.read_text(encoding="utf-8"))

    def _called_stages(self):
        return [name for name, _, _ in self.calls.mock_calls]

    def _fail_publication(self):
        self.calls.publish_to_hf_hub.side_effect = RuntimeError("upload failed")
        with self.assertRaises(WeightsPublishError):
            self._release()
        self.calls.reset_mock()

    # ------------------------------------------------------------------
    # Routing and the public result
    # ------------------------------------------------------------------

    def _assert_merged_route(self, source, hub, builder, publisher, url):
        card = weights.ModelCardConfig(base_model=BASE_MODEL)
        result = self._release(
            base_source=source, hub=hub, private=False,
            token="hub-secret", api_key="sdk-secret", model_card=card,
        )
        self.assertEqual(result, weights.ReleaseResult(
            checkpoint_id="ckpt_sample", artifact="merged",
            local_path=self.artifact, hub=hub, repo_id=REPO_ID, url=url,
        ))
        with self.assertRaises(FrozenInstanceError):
            result.url = "different"
        self.assertEqual(self._called_stages(), ["download", builder, publisher])
        self.assertEqual(self.calls.download.call_args.kwargs["api_key"], "sdk-secret")
        getattr(self.calls, builder).assert_called_once_with(
            base_model=BASE_MODEL, adapter_path=self.adapter, output_path=self.artifact,
        )
        visibility = {"private": False} if hub == "huggingface" else {"visibility": "public"}
        getattr(self.calls, publisher).assert_called_once_with(
            model_path=self.artifact, repo_id=REPO_ID, token="hub-secret",
            model_card=card, **visibility,
        )
        self.assertTrue(self.archive.is_file())
        self.assertTrue(self.adapter.is_dir())
        state = self._state()
        self.assertEqual(state["completed_stage"], "published")
        self.assertEqual(state["versions"], {
            "triotune": version("triotune"), "pytrio": version("pytrio"),
        })
        self.assertEqual(state["identity"]["base_source"], source)
        self.assertNotIn("secret", self.manifest.read_text(encoding="utf-8"))


    def test_hf_base_can_publish_to_modelscope(self):
        self._assert_merged_route(
            "huggingface", "modelscope", "build_hf_model", "publish_to_ms_hub", MS_URL
        )

    def test_modelscope_base_can_publish_to_huggingface(self):
        self._assert_merged_route(
            "modelscope", "huggingface", "build_ms_model", "publish_to_hf_hub", HF_URL
        )

    def test_build_options_are_forwarded_and_checked_when_retrying(self):
        options = {"dtype": "float32", "merge_strategy": "full", "trust_remote_code": True}
        self.calls.publish_to_hf_hub.side_effect = RuntimeError("upload failed")
        with self.assertLogs("triotune.weights.release", level="INFO") as messages:
            with self.assertRaises(WeightsPublishError):
                self._release(**options)
        self.assertEqual(messages.output, [
            "INFO:triotune.weights.release:Downloading checkpoint.",
            "INFO:triotune.weights.release:Building release artifact.",
            "INFO:triotune.weights.release:Publishing release artifact.",
        ])
        self.calls.build_hf_model.assert_called_once_with(
            base_model=BASE_MODEL, adapter_path=self.adapter, output_path=self.artifact, **options,
        )
        for key, value in options.items():
            self.assertEqual(self._state()["identity"][key], value)

        self.calls.reset_mock()
        with self.assertRaisesRegex(WeightsArtifactError, "do not match"):
            self._release()
        self.assertEqual(self.calls.mock_calls, [])
        self.calls.publish_to_hf_hub.side_effect = self._publish_hf
        with self.assertLogs("triotune.weights.release", level="INFO") as messages:
            self.assertEqual(self._release(**options).url, HF_URL)
        self.assertEqual(messages.output, [
            "INFO:triotune.weights.release:Reusing downloaded checkpoint.",
            "INFO:triotune.weights.release:Reusing built release artifact.",
            "INFO:triotune.weights.release:Publishing release artifact.",
        ])
        self.assertEqual(self._called_stages(), ["publish_to_hf_hub"])

    def test_explicit_defaults_can_resume_a_manifest_without_build_options(self):
        self._fail_publication()
        self.calls.publish_to_hf_hub.side_effect = self._publish_hf
        self.assertEqual(self._release(dtype="bfloat16", merge_strategy="auto").url, HF_URL)
        self.assertEqual(self._called_stages(), ["publish_to_hf_hub"])

    def test_download_progress_is_enabled_only_for_native_callbacks(self):
        module = import_module("triotune.weights.release")
        output_root = self.root
        for supports_progress in (True, False):
            with self.subTest(supports_progress=supports_progress), patch.object(
                module, "supports_download_progress", return_value=supports_progress,
            ):
                self.root = output_root.parent / str(supports_progress)
                self.manifest = self.root / "release-manifest.json"
                self._release(show_progress=True)
                self.assertIs(self.calls.download.call_args.kwargs["show_progress"], supports_progress)

    def test_adapter_uses_hf_base_even_when_modelscope_is_selected(self):
        result = self._release(artifact="adapter", base_source="modelscope", hub="modelscope")
        self.assertEqual(result.url, MS_URL)
        self.assertEqual(result.artifact, "adapter")
        self.assertEqual(
            self._called_stages(), ["download", "build_lora_adapter", "publish_to_ms_hub"]
        )
        self.calls.build_lora_adapter.assert_called_once_with(
            base_model=BASE_MODEL, adapter_path=self.adapter, output_path=self.artifact,
        )
        self.assertEqual(self._state()["identity"]["base_source"], "huggingface")
        self.calls.reset_mock()
        self.assertEqual(self._release(artifact="adapter", hub="modelscope"), result)
        self.assertEqual(self.calls.mock_calls, [])

    def test_adapter_retry_refuses_a_legacy_expert_export(self):
        def build_legacy(**kwargs):
            path = self._build_adapter_fixture(**kwargs)
            (path / "adapter_config.json").write_text('{"trio_moe_format":"vllm_shared_outer_v1"}')
            return path

        self.calls.build_lora_adapter.side_effect = build_legacy
        self.calls.publish_to_hf_hub.side_effect = RuntimeError("upload failed")
        with self.assertRaises(WeightsPublishError):
            self._release(artifact="adapter")

        self.calls.reset_mock()
        with self.assertRaisesRegex(WeightsBuildError, "older PyTRIO expert adapter"):
            self._release(artifact="adapter")
        self.assertEqual(self.calls.mock_calls, [])

    def test_accepts_a_local_base_directory(self):
        base = self.root.parent / "base"
        base.mkdir()
        self._release(base_model=str(base))
        self.assertEqual(self._state()["identity"]["base_model"], str(base))

    # ------------------------------------------------------------------
    # Failures, restart boundaries, and manifest validation
    # ------------------------------------------------------------------

    def test_download_failure_cleans_partial_output_and_stops(self):
        def fail_download(*, output_dir, **kwargs):
            (output_dir / "partial").touch()
            raise RuntimeError("download failed")

        self.calls.download.side_effect = fail_download
        with self.assertRaises(WeightsDownloadError):
            self._release()
        self.assertEqual(self._called_stages(), ["download"])
        self.assertEqual(list(self.root.iterdir()), [])
        self.calls.download.side_effect = self._download_fixture
        self.assertEqual(self._release().url, HF_URL)

    def test_build_failure_stops_publish_and_retry_uses_checkpoint(self):
        self.calls.build_hf_model.side_effect = RuntimeError("build failed")
        with self.assertRaises(WeightsBuildError):
            self._release()
        self.assertEqual(self._called_stages(), ["download", "build_hf_model"])
        self.assertEqual(self._state()["completed_stage"], "downloaded")
        self.assertTrue(self.adapter.is_dir())
        self.assertFalse(self.artifact.exists())

        self.calls.reset_mock()
        self.calls.build_hf_model.side_effect = self._build_model_fixture
        self.assertEqual(self._release().url, HF_URL)
        self.assertEqual(self._called_stages(), ["build_hf_model", "publish_to_hf_hub"])

    def test_upload_failure_exposes_local_path_and_retry_only_uploads(self):
        secret = "hub-token-should-not-appear"
        signed_url = "https://example.invalid/download?signature=private"
        card = weights.ModelCardConfig(base_model=BASE_MODEL, description=signed_url)
        self.calls.publish_to_hf_hub.side_effect = RuntimeError(f"{secret}: {signed_url}")
        with self.assertRaises(WeightsPublishError) as caught:
            self._release(token=secret, api_key="private-api-key", model_card=card)
        self.assertEqual(caught.exception.local_path, self.artifact)
        self.assertIn(str(self.artifact), str(caught.exception))
        self.assertEqual(self._state()["completed_stage"], "built")
        self.assertTrue(self.archive.is_file())
        self.assertTrue(self.artifact.is_dir())
        rendered = "".join(traceback.format_exception(caught.exception))
        manifest = self.manifest.read_text(encoding="utf-8")
        for value in (secret, signed_url, "private-api-key"):
            self.assertNotIn(value, rendered)
            self.assertNotIn(value, manifest)

        self.calls.reset_mock()
        self.calls.publish_to_hf_hub.side_effect = self._publish_hf
        result = self._release(token="replacement-token", model_card=card)
        self.assertEqual(result.local_path, self.artifact)
        self.assertEqual(self._called_stages(), ["publish_to_hf_hub"])
        self.calls.reset_mock()
        self.assertEqual(self._release(model_card=card), result)
        self.assertEqual(self.calls.mock_calls, [])

    def test_resume_refuses_a_different_release_identity(self):
        self._fail_publication()
        manifest = self.manifest.read_bytes()
        for overrides in (
            {"checkpoint_id": "ckpt_other"},
            {"base_model": "Qwen/Qwen3.8-27B"},
            {"base_source": "modelscope"},
            {"artifact": "adapter"},
            {"hub": "modelscope"},
            {"repo_id": "org/replacement"},
            {"private": False},
            {"model_card": weights.ModelCardConfig(base_model=BASE_MODEL)},
        ):
            with self.subTest(overrides=overrides):
                with self.assertRaisesRegex(WeightsArtifactError, "do not match"):
                    self._release(**overrides)
                self.assertEqual(self.calls.mock_calls, [])
                self.assertEqual(self.manifest.read_bytes(), manifest)

    def test_resume_refuses_malformed_manifest_or_invalid_checkpoint_path(self):
        self._fail_publication()
        state = self._state()
        for payload in (
            "{malformed",
            json.dumps({**state, "completed_stage": "unexpected"}),
            json.dumps({**state, "checkpoint_adapter": "ckpt_sample/../../artifact"}),
        ):
            with self.subTest(payload=payload):
                self.manifest.write_text(payload, encoding="utf-8")
                with self.assertRaises(WeightsArtifactError):
                    self._release()
                self.assertEqual(self.calls.mock_calls, [])

    def test_resume_revalidates_both_checkpoint_and_built_artifact(self):
        self._fail_publication()
        for path in (self.artifact / "model.safetensors", self.adapter / "adapter_config.json", self.archive):
            with self.subTest(path=path):
                content = path.read_bytes()
                path.unlink()
                with self.assertRaises(WeightsArtifactError):
                    self._release()
                self.assertEqual(self.calls.mock_calls, [])
                path.write_bytes(content)

    def test_invalid_inputs_stop_before_io(self):
        for values in (
            {"artifact": "unknown"}, {"hub": "unknown"}, {"base_source": "unknown"},
            {"base_model": "invalid"}, {"checkpoint_id": "../other"},
            {"repo_id": "https://example.invalid?token=private-token"},
            {"repo_id": "org/bad--name"}, {"private": "false"}, {"output_dir": ""},
            {"dtype": "invalid"}, {"merge_strategy": "invalid"}, {"trust_remote_code": "true"},
            {"artifact": "adapter", "dtype": "bfloat16"},
            {"artifact": "adapter", "merge_strategy": "auto"},
        ):
            with self.subTest(values=values):
                with self.assertRaises(ValueError) as caught:
                    self._release(**values)
                self.assertNotIn("private-token", str(caught.exception))
        self.assertEqual(self.calls.mock_calls, [])
        self.assertFalse(self.root.exists())

    def test_existing_unowned_output_and_concurrent_release_are_refused(self):
        self.artifact.mkdir(parents=True)
        lock = self.root / ".release.lock"
        lock.mkdir()
        with self.assertRaisesRegex(WeightsArtifactError, "already reserved"):
            self._release()
        self.assertTrue(lock.is_dir())
        lock.rmdir()
        with self.assertRaisesRegex(WeightsArtifactError, "without a manifest"):
            self._release()
        self.assertTrue(self.artifact.is_dir())
        self.assertEqual(self.calls.mock_calls, [])
