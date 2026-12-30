"""Checkpoint transfers and safe extraction through the public download API."""

from __future__ import annotations

import io
import shutil
import tarfile
import unittest
from contextlib import ExitStack, redirect_stderr
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from tqdm import tqdm

from triotune.weights import WeightsArtifactError, WeightsDownloadError
from triotune.weights.compat import CheckpointRestClient
from triotune.weights.download import download


class DownloadTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(TemporaryDirectory()))
        self.output = self.root / "downloads"
        self.source = self.root / "fixture.tar"
        self.archive = self.output / "ckpt_example.tar"
        self.extracted = self.output / "ckpt_example"
        self.client = Mock()
        # The package also exports a function named download. Resolve the
        # implementation module explicitly for Python 3.10's mock resolver.
        module = import_module("triotune.weights.download")
        self.create_client = stack.enter_context(patch.object(
            module, "create_checkpoint_rest_client",
            return_value=CheckpointRestClient(self.client),
        ))
        self.transfer = stack.enter_context(patch.object(
            module, "download_checkpoint_archive",
            side_effect=self._copy_fixture,
        ))

    def _copy_fixture(self, client, checkpoint_id, destination, *, resume):
        return Path(shutil.copyfile(self.source, destination))

    def _write_tar(self, files, *, extra_member=None):
        """Write fake archive members without touching their named paths."""
        with tarfile.open(self.source, "w") as archive:
            for name, payload in files.items():
                member = tarfile.TarInfo(name)
                member.size = len(payload)
                archive.addfile(member, io.BytesIO(payload))
            if extra_member is not None:
                archive.addfile(extra_member)

    def _download(self, **kwargs):
        return download(checkpoint_id="ckpt_example", output_dir=self.output, **kwargs)

    def test_archive_only_uses_canonical_path_and_explicit_resume(self):
        self._write_tar({})
        self.assertEqual(self._download(extract=False, api_key="fake-key"), self.archive)
        self.create_client.assert_called_once_with("fake-key")
        _, _, destination = self.transfer.call_args.args
        self.transfer.assert_called_once_with(self.client, "ckpt_example", destination, resume=False)
        self.assertEqual(self.archive.read_bytes(), self.source.read_bytes())
        self.assertEqual(list(self.output.iterdir()), [self.archive])
        self.client.close.assert_called_once_with()

        self.assertEqual(self._download(extract=False, resume=True, reuse_existing=True), self.archive)
        self.transfer.assert_called_with(self.client, "ckpt_example", self.archive, resume=True)

    def test_download_displays_bytes_after_an_sdk_restart(self):
        self._write_tar({})
        size = self.source.stat().st_size

        def download_fixture(client, checkpoint_id, destination, *, resume, on_progress):
            # Resumed transfers may restart from byte zero if the source changes.
            on_progress(size // 2, size)
            on_progress(0, size)
            shutil.copyfile(self.source, destination)
            on_progress(size, size)
            return destination

        self.transfer.side_effect = download_fixture
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            self.assertEqual(self._download(extract=False, resume=True, show_progress=True), self.archive)
        progress = stderr.getvalue()
        self.assertIn("Downloading checkpoint", progress)
        self.assertIn("100%", progress)
        scaled_size = tqdm.format_sizeof(size, divisor=1024)
        self.assertIn(f"{scaled_size}/{scaled_size}", progress)

    def test_sampler_and_train_checkpoints_return_the_unique_adapter(self):
        for prefix, extra in (("", {}), ("run/adapter/", {"run/optimizer.bin": b"unused"})):
            with self.subTest(prefix=prefix):
                self._write_tar({
                    f"{prefix}adapter_config.json": b"{}",
                    f"{prefix}adapter_model.safetensors": b"adapter",
                    **extra,
                })
                result = self._download(overwrite=True)
                self.assertEqual(result, self.extracted / prefix)
                self.assertEqual((result / "adapter_model.safetensors").read_bytes(), b"adapter")
                self.assertEqual(set(self.output.iterdir()), {self.archive, self.extracted})

    def test_existing_archive_or_directory_requires_opt_in(self):
        self.output.mkdir()
        self.archive.write_bytes(b"previous archive")
        with self.assertRaisesRegex(WeightsDownloadError, "already exists"):
            self._download(extract=False)
        self.assertEqual(self.archive.read_bytes(), b"previous archive")

        self.archive.unlink()
        self.extracted.mkdir()
        with self.assertRaisesRegex(WeightsArtifactError, "already exists"):
            self._download()
        self.create_client.assert_not_called()
        self.transfer.assert_not_called()

    def test_reuses_archive_and_adapter_without_invoking_the_sdk(self):
        self._write_tar({
            "nested/adapter_config.json": b"{}",
            "nested/adapter_model.safetensors": b"adapter",
        })
        self.output.mkdir()
        shutil.copyfile(self.source, self.archive)
        with self.assertLogs("triotune.weights.download", level="INFO") as messages:
            self.assertEqual(self._download(extract=False, reuse_existing=True), self.archive)
            expected = self.extracted / "nested"
            self.assertEqual(self._download(reuse_existing=True), expected)
            self.assertEqual(self._download(reuse_existing=True), expected)
        self.assertEqual(len(messages.output), 3)
        self.assertTrue(all("Checkpoint already downloaded" in line for line in messages.output))
        self.assertEqual((expected / "adapter_model.safetensors").read_bytes(), b"adapter")
        self.assertEqual(self.archive.read_bytes(), self.source.read_bytes())
        self.create_client.assert_not_called()
        self.transfer.assert_not_called()

    def test_reuse_rejects_invalid_archive_or_incomplete_extraction(self):
        self.output.mkdir()
        self.archive.write_bytes(b"invalid tar")
        with self.assertRaisesRegex(WeightsArtifactError, "Cached checkpoint archive is invalid"):
            self._download(extract=False, reuse_existing=True)
        self.assertEqual(self.archive.read_bytes(), b"invalid tar")

        self._write_tar({"adapter_config.json": b"{}", "adapter_model.safetensors": b"adapter"})
        shutil.copyfile(self.source, self.archive)
        self.extracted.mkdir()
        with self.assertRaisesRegex(WeightsArtifactError, "found 0 valid adapters"):
            self._download(reuse_existing=True)
        self.assertEqual(list(self.extracted.iterdir()), [])
        self.create_client.assert_not_called()
        self.transfer.assert_not_called()

    def test_failed_overwrite_preserves_existing_archive_and_removes_partial(self):
        self.output.mkdir()
        self.archive.write_bytes(b"previous archive")
        failure = WeightsDownloadError("transfer failed")

        def write_partial(client, checkpoint_id, destination, *, resume):
            destination.write_bytes(b"partial")
            raise failure

        self.transfer.side_effect = write_partial
        with self.assertRaises(WeightsDownloadError) as caught:
            self._download(overwrite=True, reuse_existing=True)
        self.assertIs(caught.exception, failure)
        self.assertEqual(self.archive.read_bytes(), b"previous archive")
        self.assertEqual(list(self.output.iterdir()), [self.archive])
        self.client.close.assert_called_once_with()

    def test_overwrite_publishes_valid_replacement_and_preserves_old_output_on_bad_tar(self):
        self.extracted.mkdir(parents=True)
        old_file = self.extracted / "previous"
        old_file.write_bytes(b"old output")
        self.source.write_bytes(b"invalid tar")
        with self.assertRaisesRegex(WeightsArtifactError, "Could not extract"):
            self._download(overwrite=True)
        self.assertEqual(old_file.read_bytes(), b"old output")
        self.assertEqual(set(self.output.iterdir()), {self.archive, self.extracted})

        self._write_tar({"adapter_config.json": b"{}", "adapter_model.safetensors": b"new"})
        self.assertEqual(self._download(overwrite=True), self.extracted)
        self.assertFalse(old_file.exists())
        self.assertEqual((self.extracted / "adapter_model.safetensors").read_bytes(), b"new")
        self.assertEqual(set(self.output.iterdir()), {self.archive, self.extracted})

    def test_rejects_unsafe_paths_and_non_regular_members_before_publish(self):
        for name, kind in (
            ("../escaped", tarfile.REGTYPE),
            (str(self.root / "escaped"), tarfile.REGTYPE),
            ("symbolic-link", tarfile.SYMTYPE),
            ("hard-link", tarfile.LNKTYPE),
            ("device", tarfile.CHRTYPE),
        ):
            with self.subTest(name=name, kind=kind):
                member = tarfile.TarInfo(name)
                member.type = kind
                member.linkname = "adapter_config.json"
                self._write_tar({"adapter_config.json": b"{}"}, extra_member=member)
                with self.assertRaises(WeightsArtifactError):
                    self._download(overwrite=True)
                self.assertFalse((self.root / "escaped").exists())
                self.assertEqual(list(self.output.iterdir()), [self.archive])

    def test_rejects_incomplete_ambiguous_and_invalid_adapters(self):
        complete = {"adapter_config.json": b"{}", "adapter_model.safetensors": b"adapter"}
        for files, message in (
            ({"adapter_config.json": b"{}"}, "found 0 valid adapters"),
            ({**complete, **{f"other/{name}": data for name, data in complete.items()}},
             "found 2 valid adapters"),
            ({**complete, "adapter_config.json": b"[]"}, "JSON object"),
        ):
            with self.subTest(message=message):
                self._write_tar(files)
                with self.assertRaisesRegex(WeightsArtifactError, message):
                    self._download(overwrite=True)
                self.assertEqual(list(self.output.iterdir()), [self.archive])

    def test_invalid_checkpoint_id_fails_before_io(self):
        with self.assertRaises(ValueError):
            download(checkpoint_id="../example", output_dir=self.output)
        self.create_client.assert_not_called()
        self.assertFalse(self.output.exists())
