"""Public API and PyTRIO compatibility tests for the first weights steps."""

from __future__ import annotations

import inspect
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import Future
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, create_autospec, patch

from packaging.version import Version

from triotune.weights import (
    WeightsArtifactError,
    WeightsBuildError,
    WeightsDownloadError,
    WeightsError,
    WeightsPublishError,
)
from triotune.weights import compat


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
    'generate_model_card', 'release', 'ReleaseResult',
}
from triotune.weights.download import download
from triotune.weights.release import ReleaseResult, release
assert expected.issubset(set(weights.__all__))
assert expected.issubset(set(dir(weights)))
assert all(callable(getattr(weights, name)) for name in expected)
assert weights.download is download
assert weights.release is release
assert weights.ReleaseResult is ReleaseResult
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

        with patch.object(compat.trio, "RestClient", NewRestClient):
            lease = compat.create_checkpoint_rest_client("test-key")

        self.assertIsNone(lease.owner)
        self.assertEqual(lease.client.api_key, "test-key")
        lease.close()
        client.close.assert_called_once_with()

    def test_old_sdk_uses_service_client_factory_and_keeps_owner_alive(self):
        rest_client = SimpleNamespace()
        owner = SimpleNamespace(create_rest_client=Mock(return_value=rest_client))
        service_type = Mock(return_value=owner)

        class OldRestClient:
            def __init__(self, runtime, downloader=None):
                pass

        with (
            patch.object(compat.trio, "RestClient", OldRestClient),
            patch.object(compat.trio, "ServiceClient", service_type),
        ):
            # Older clients expose neither checkpoint metadata nor a close
            # hook, so the lease must work with just the factory result.
            with compat.create_checkpoint_rest_client("old-key") as lease:
                self.assertFalse(hasattr(lease.client, "get_checkpoint"))

        service_type.assert_called_once_with(api_key="old-key")
        owner.create_rest_client.assert_called_once_with()
        self.assertIs(lease.client, rest_client)
        self.assertIs(lease.owner, owner)

    def test_missing_factory_reports_minimum_version(self):
        class OldRestClient:
            def __init__(self, runtime, downloader=None):
                pass

        with (
            patch.object(compat.trio, "RestClient", OldRestClient),
            patch.object(compat.trio, "ServiceClient", None),
            patch.object(compat, "version", return_value="0.2.10"),
            self.assertRaisesRegex(WeightsDownloadError, "requires PyTRIO >= 0.2.11"),
        ):
            compat.create_checkpoint_rest_client()


class PyTrioDownloadCompatibilityTests(unittest.TestCase):
    """Verify stable transfer options and the public signed-URL fallback."""

    def test_installed_sdk_checkpoint_surface(self):
        # Each CI cell inspects its actual wheel. No SDK client is created.
        rest_client = compat.trio.RestClient
        standalone_client = Version(version("pytrio")) >= Version("0.2.11")
        self.assertEqual("api_key" in inspect.signature(rest_client).parameters, standalone_client)
        self.assertEqual(callable(getattr(rest_client, "close", None)), standalone_client)
        self.assertEqual(callable(getattr(rest_client, "get_checkpoint", None)), standalone_client)
        self.assertTrue(callable(compat.trio.ServiceClient.create_rest_client))
        self.assertTrue(callable(rest_client.get_checkpoint_archive_url))

    def test_sdk_download_receives_explicit_resume_and_returns_sdk_path(self):
        # Autospeccing the unbound SDK method checks the installed signature
        # while the bound mock returns a normal Future without making a request.
        class RestClient:
            download_checkpoint = create_autospec(compat.trio.RestClient.download_checkpoint)

        rest_client = RestClient()
        expected_path = Path("actual/checkpoint.tar")
        progress = Mock()
        supports_progress = Version(version("pytrio")) >= Version("0.2.11")
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "checkpoint.tar"
            for resume in (False, True):
                with self.subTest(resume=resume):
                    mock_download = RestClient.download_checkpoint
                    mock_download.reset_mock()
                    future = Future()
                    future.set_result(SimpleNamespace(path=expected_path))
                    mock_download.return_value = future
                    kwargs = {"on_progress": progress} if supports_progress else {}
                    actual = compat.download_checkpoint_archive(
                        rest_client, "checkpoint-id", destination, resume=resume, **kwargs
                    )
                    mock_download.assert_called_once_with(
                        rest_client, "checkpoint-id", destination, resume=resume, **kwargs
                    )
                    self.assertEqual(actual, expected_path)

    def test_sdk_download_passes_progress_only_when_supported(self):
        result = Future()
        result.set_result(SimpleNamespace(path="checkpoint.tar"))
        rest_client = Mock()
        rest_client.download_checkpoint.return_value = result
        rest_client.get_checkpoint_archive_url = None
        progress = Mock()

        with patch.object(
            compat, "_accepts_keyword", side_effect=lambda function, name: name == "resume"
        ):
            with self.assertRaisesRegex(WeightsDownloadError, ">= 0.2.11"):
                compat.download_checkpoint_archive(
                    rest_client,
                    "checkpoint-id",
                    "checkpoint.tar",
                    resume=False,
                    on_progress=progress,
                )

    def test_older_sdk_streams_progress_through_the_archive_url(self):
        class LegacyClient:
            def download_checkpoint(self, checkpoint_id, destination, *, resume=True):
                raise AssertionError("The legacy downloader cannot report progress.")

            def get_checkpoint_archive_url(self, checkpoint_id):
                future = Future()
                future.set_result(SimpleNamespace(url="https://example.invalid/signed"))
                return future

        client = LegacyClient()
        for header, total in (({"Content-Length": "6"}, 6), ({}, None)):
            with (
                self.subTest(header=header),
                tempfile.TemporaryDirectory() as directory,
                patch.object(compat.urllib.request, "urlopen") as open_url,
            ):
                response = open_url.return_value.__enter__.return_value
                response.headers = header
                response.read.side_effect = [b"abc", b"def", b""]
                offsets = []
                destination = Path(directory) / "checkpoint.tar"
                result = compat.download_checkpoint_archive(
                    client, "checkpoint-id", destination, resume=False,
                    on_progress=lambda offset, size: offsets.append((offset, size)),
                )
                self.assertEqual(offsets, [(0, total), (3, total), (6, total)])
                self.assertEqual(result.read_bytes(), b"abcdef")
                self.assertEqual(list(Path(directory).iterdir()), [destination])
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(WeightsDownloadError, ">= 0.2.11"):
                compat.download_checkpoint_archive(
                    client, "checkpoint-id", Path(directory) / "checkpoint.tar",
                    resume=True, on_progress=Mock(),
                )

    def test_sdk_transfer_error_keeps_the_original_cause(self):
        rest_client = Mock()
        secret_url = "https://example.invalid/checkpoint?signature=fake-private-signature"
        failure = OSError(f"Transport failed at {secret_url}")
        rest_client.download_checkpoint.return_value.result.side_effect = failure

        with self.assertRaises(WeightsDownloadError) as caught:
            compat.download_checkpoint_archive(
                rest_client,
                "checkpoint-id",
                "checkpoint.tar",
                resume=False,
            )

        self.assertIs(caught.exception.__cause__, failure)
        self.assertIn("checkpoint-id", str(caught.exception))
        self.assertNotIn(secret_url, str(caught.exception))

    def test_missing_download_apis_raise_a_feature_local_error(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "checkpoint.tar"
            for installed, diagnostic in (
                ("0.2.8", "requires PyTRIO >= 0.2.9"),
                ("0.2.13", "public checkpoint archive download API"),
            ):
                with self.subTest(installed=installed):
                    with (
                        patch.object(compat, "version", return_value=installed),
                        self.assertRaisesRegex(WeightsDownloadError, diagnostic),
                    ):
                        compat.download_checkpoint_archive(
                            SimpleNamespace(), "checkpoint-id", destination, resume=False
                        )
            self.assertFalse(destination.exists())

    def test_archive_url_fallback_rejects_resume_without_sdk_support(self):
        rest_client = Mock()
        rest_client.download_checkpoint = None

        with self.assertRaisesRegex(WeightsDownloadError, "requires PyTRIO's download_checkpoint"):
            compat.download_checkpoint_archive(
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

        with patch.object(compat.urllib.request, "urlopen") as open_url:
            response = Mock()
            response.read.side_effect = [b"archive bytes", b""]
            open_url.return_value.__enter__.return_value = response
            with tempfile.TemporaryDirectory() as directory:
                destination = Path(directory) / "checkpoint.tar"
                actual = compat.download_checkpoint_archive(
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
