"""Public API and PyTRIO compatibility tests for the first weights steps."""

from __future__ import annotations

import sys
import subprocess
import tempfile
import unittest
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from triotune.weights import (
    WeightsArtifactError,
    WeightsBuildError,
    WeightsDownloadError,
    WeightsError,
    WeightsPublishError,
)
from triotune.weights import _compat


class WeightsPackageTests(unittest.TestCase):
    """Check lightweight package discovery and the common error hierarchy."""

    def test_planned_public_symbols_are_discoverable_without_loading_models(self):
        # A subprocess makes this check independent of import order in the
        # surrounding test suite, where another test may already load torch.
        script = """
import sys
import triotune.weights as weights
expected = {
    'download', 'build_hf_model', 'build_ms_model', 'build_lora_adapter',
    'publish_to_hf_hub', 'publish_to_ms_hub', 'ModelCardConfig',
    'generate_model_card',
}
assert expected.issubset(set(weights.__all__))
assert expected.issubset(set(dir(weights)))
assert 'torch' not in sys.modules
assert 'transformers' not in sys.modules
"""
        subprocess.run([sys.executable, "-c", script], check=True)

    def test_weight_errors_share_a_runtime_error_base(self):
        for error_type in (
            WeightsDownloadError,
            WeightsArtifactError,
            WeightsBuildError,
            WeightsPublishError,
        ):
            with self.subTest(error_type=error_type.__name__):
                self.assertTrue(issubclass(error_type, WeightsError))
                self.assertTrue(issubclass(error_type, RuntimeError))


class PyTrioClientConstructionTests(unittest.TestCase):
    """Exercise both public RestClient construction shapes without a service."""

    def test_new_sdk_uses_independent_rest_client_and_closes_it(self):
        client = Mock()

        class NewRestClient:
            def __init__(self, runtime=None, downloader=None, *, api_key=None):
                self.api_key = api_key

            def close(self):
                client.close()

        with patch.object(_compat.trio, "RestClient", NewRestClient):
            lease = _compat.create_checkpoint_rest_client("test-key")

        self.assertIsNone(lease.owner)
        self.assertEqual(lease.client.api_key, "test-key")
        lease.close()
        client.close.assert_called_once_with()

    def test_old_sdk_uses_service_client_factory_and_keeps_owner_alive(self):
        rest_client = Mock()
        owner = SimpleNamespace(create_rest_client=Mock(return_value=rest_client))
        service_type = Mock(return_value=owner)

        class OldRestClient:
            def __init__(self, runtime, downloader=None):
                pass

        with (
            patch.object(_compat.trio, "RestClient", OldRestClient),
            patch.object(_compat.trio, "ServiceClient", service_type),
        ):
            lease = _compat.create_checkpoint_rest_client("old-key")

        service_type.assert_called_once_with(api_key="old-key")
        owner.create_rest_client.assert_called_once_with()
        self.assertIs(lease.client, rest_client)
        self.assertIs(lease.owner, owner)

    def test_missing_factory_reports_minimum_version(self):
        class OldRestClient:
            def __init__(self, runtime, downloader=None):
                pass

        with (
            patch.object(_compat.trio, "RestClient", OldRestClient),
            patch.object(_compat.trio, "ServiceClient", None),
            patch.object(_compat, "version", return_value="0.2.10"),
            self.assertRaisesRegex(WeightsDownloadError, "requires PyTRIO >= 0.2.11"),
        ):
            _compat.create_checkpoint_rest_client()


class PyTrioDownloadCompatibilityTests(unittest.TestCase):
    """Verify stable transfer options and the public signed-URL fallback."""

    def test_sdk_download_receives_explicit_resume_and_returns_sdk_path(self):
        result = Future()
        result.set_result(SimpleNamespace(path="actual/checkpoint.tar"))
        rest_client = Mock()
        rest_client.download_checkpoint.return_value = result

        with patch.object(
            _compat, "_accepts_keyword", side_effect=lambda function, name: name in {
                "resume", "on_progress"
            }
        ):
            downloaded = _compat.download_checkpoint_archive(
                rest_client,
                "checkpoint-id",
                "requested/checkpoint.tar",
                resume=False,
            )

        rest_client.download_checkpoint.assert_called_once_with(
            "checkpoint-id", Path("requested/checkpoint.tar"), resume=False
        )
        self.assertEqual(downloaded, Path("actual/checkpoint.tar"))

    def test_sdk_download_passes_progress_only_when_supported(self):
        result = Future()
        result.set_result(SimpleNamespace(path="checkpoint.tar"))
        rest_client = Mock()
        rest_client.download_checkpoint.return_value = result
        progress = Mock()

        with patch.object(
            _compat, "_accepts_keyword", side_effect=lambda function, name: name == "resume"
        ):
            with self.assertRaisesRegex(WeightsDownloadError, ">= 0.2.11"):
                _compat.download_checkpoint_archive(
                    rest_client,
                    "checkpoint-id",
                    "checkpoint.tar",
                    resume=False,
                    on_progress=progress,
                )

    def test_sdk_transfer_error_keeps_the_original_cause(self):
        rest_client = Mock()
        rest_client.download_checkpoint.return_value.result.side_effect = OSError(
            "transport failed"
        )

        with self.assertRaises(WeightsDownloadError) as caught:
            _compat.download_checkpoint_archive(
                rest_client,
                "checkpoint-id",
                "checkpoint.tar",
                resume=False,
            )

        self.assertIsInstance(caught.exception.__cause__, OSError)
        self.assertIn("checkpoint-id", str(caught.exception))

    def test_archive_url_fallback_rejects_resume_without_sdk_support(self):
        rest_client = Mock()
        rest_client.download_checkpoint = None

        with self.assertRaisesRegex(WeightsDownloadError, "requires PyTRIO's download_checkpoint"):
            _compat.download_checkpoint_archive(
                rest_client,
                "checkpoint-id",
                "checkpoint.tar",
                resume=True,
            )

        rest_client.get_checkpoint_archive_url.assert_not_called()

    def test_archive_url_fallback_downloads_atomically(self):
        rest_client = Mock()
        rest_client.download_checkpoint = None
        rest_client.get_checkpoint_archive_url.return_value = Future()
        rest_client.get_checkpoint_archive_url.return_value.set_result(
            SimpleNamespace(url="https://example.invalid/signed")
        )

        with patch.object(_compat.urllib.request, "urlopen") as open_url:
            response = Mock()
            response.read.side_effect = [b"archive bytes", b""]
            open_url.return_value.__enter__.return_value = response
            with tempfile.TemporaryDirectory() as directory:
                destination = Path(directory) / "checkpoint.tar"
                actual = _compat.download_checkpoint_archive(
                    rest_client,
                    "checkpoint-id",
                    destination,
                    resume=False,
                )
                self.assertEqual(actual, destination)
                self.assertEqual(destination.read_bytes(), b"archive bytes")
                self.assertEqual(list(Path(directory).iterdir()), [destination])

        rest_client.get_checkpoint_archive_url.assert_called_once_with("checkpoint-id")


if __name__ == "__main__":
    unittest.main()
