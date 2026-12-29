"""Checkpoint download and safe archive materialization."""

from __future__ import annotations

import json
import logging
import os
import shutil
import tarfile
import tempfile
from contextlib import ExitStack
from pathlib import Path, PurePosixPath

from tqdm import tqdm

from .compat import _accepts_keyword, create_checkpoint_rest_client, download_checkpoint_archive
from .errors import WeightsArtifactError, WeightsDownloadError

logger = logging.getLogger(__name__)


def _validate_checkpoint_id(checkpoint_id: str) -> str:
    """Reject values that could escape the caller-selected output directory."""

    if not isinstance(checkpoint_id, str) or not checkpoint_id.strip():
        raise ValueError("checkpoint_id must be a non-empty string.")
    if checkpoint_id in {".", ".."} or Path(checkpoint_id).name != checkpoint_id:
        raise ValueError("checkpoint_id must be a single safe path component.")
    if any(character in checkpoint_id for character in ("/", "\\", "\0")):
        raise ValueError("checkpoint_id must not contain path separators.")
    return checkpoint_id


def _safe_member_path(root: Path, member_name: str) -> Path:
    """Resolve a tar member beneath root without accepting traversal paths."""

    member = PurePosixPath(member_name)
    if (
        member.is_absolute()
        or not member.parts
        or ".." in member.parts
        or any("\\" in part or ":" in part for part in member.parts)
    ):
        raise WeightsArtifactError("Checkpoint archive contains an unsafe path.")
    destination = root.joinpath(*member.parts)
    if not destination.resolve(strict=False).is_relative_to(root.resolve()):
        raise WeightsArtifactError("Checkpoint archive contains an unsafe path.")
    return destination


def _extract_archive(archive_path: Path, destination: Path) -> Path:
    """Extract regular files only, then return the sole valid PEFT adapter."""

    try:
        with tarfile.open(archive_path, mode="r:*") as archive:
            for member in archive.getmembers():
                target = _safe_member_path(destination, member.name)
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                if not member.isfile():
                    raise WeightsArtifactError(
                        "Checkpoint archive may contain only regular files and directories."
                    )
                target.parent.mkdir(parents=True, exist_ok=True)
                source = archive.extractfile(member)
                if source is None:
                    raise WeightsArtifactError("Checkpoint archive contains an unreadable file.")
                with source, target.open("xb") as output:
                    shutil.copyfileobj(source, output)
    except WeightsArtifactError:
        raise
    except (OSError, tarfile.TarError) as error:
        raise WeightsArtifactError(f"Could not extract checkpoint archive {archive_path}.") from error

    return _find_adapter(destination)


def _find_adapter(destination: Path) -> Path:
    """Find the same unique adapter in fresh and cached checkpoint outputs."""

    candidates = []
    for config_path in destination.rglob("adapter_config.json"):
        weight_path = config_path.parent / "adapter_model.safetensors"
        if config_path.is_file() and weight_path.is_file():
            candidates.append(config_path.parent)
    if len(candidates) != 1:
        raise WeightsArtifactError(
            "Checkpoint must contain exactly one adapter_config.json with a matching "
            f"adapter_model.safetensors; found {len(candidates)} valid adapters."
        )
    adapter = candidates[0]
    config_path = adapter / "adapter_config.json"
    weight_path = adapter / "adapter_model.safetensors"
    if adapter.resolve() != adapter or config_path.is_symlink() or weight_path.is_symlink():
        raise WeightsArtifactError(f"Checkpoint adapter must use local files: {adapter}")
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise WeightsArtifactError("Checkpoint adapter_config.json is invalid.") from error
    if not isinstance(config, dict):
        raise WeightsArtifactError("Checkpoint adapter_config.json must contain a JSON object.")
    return adapter


def _publish_directory(staging: Path, destination: Path, overwrite: bool) -> None:
    """Atomically publish a completed directory and retain old data on failure."""

    backup = destination.with_name(f".{destination.name}.backup")
    if destination.exists():
        if not overwrite:
            raise FileExistsError(f"Output directory already exists: {destination}")
        if backup.exists():
            raise WeightsArtifactError(
                f"Cannot safely replace output while recovery path exists: {backup}"
            )
        destination.replace(backup)
    try:
        staging.replace(destination)
    except Exception:
        if backup.exists() and not destination.exists():
            backup.replace(destination)
        raise
    if backup.exists():
        shutil.rmtree(backup)


def _download_with_progress(rest_client, checkpoint_id: str, path: Path, *, resume: bool) -> Path:
    """Render SDK byte offsets, including resets when a transfer restarts."""

    # Older clients can resume through the SDK but cannot report byte offsets.
    # Keep their native resume path when the progress bar cannot be rendered.
    if resume and not _accepts_keyword(getattr(rest_client, "download_checkpoint", None), "on_progress"):
        return download_checkpoint_archive(rest_client, checkpoint_id, path, resume=resume)

    with ExitStack() as stack:
        bar = None

        def update(offset: int, total: int | None) -> None:
            nonlocal bar
            # Wait for the first offset so metadata lookups and validation
            # don't leave a misleading zero-byte progress bar.
            if bar is None:
                bar = stack.enter_context(tqdm(
                    total=total, initial=offset, desc="Downloading checkpoint", unit="B",
                    unit_scale=True, unit_divisor=1024,
                ))
            bar.total = total
            if offset < bar.n:
                bar.reset()
            bar.update(offset - bar.n)

        downloaded = download_checkpoint_archive(
            rest_client, checkpoint_id, path, resume=resume, on_progress=update
        )
        if bar is not None and bar.total is None:
            # An HTTP server can omit the total until EOF. Only a successful
            # transfer confirms that the final reported offset is complete.
            bar.total = bar.n
        return downloaded


def _transfer_archive(
    checkpoint_id: str, archive_path: Path, *, api_key: str | None, resume: bool, show_progress: bool
) -> Path:
    """Keep a fresh transfer separate from the stable archive used for resume."""

    transfer_path = archive_path
    if not resume:
        transfer_path = archive_path.with_name(f".{checkpoint_id}.download.partial")
        transfer_path.unlink(missing_ok=True)

    try:
        with create_checkpoint_rest_client(api_key) as lease:
            transfer = _download_with_progress if show_progress else download_checkpoint_archive
            downloaded_path = transfer(lease.client, checkpoint_id, transfer_path, resume=resume)
        if not resume:
            return downloaded_path.replace(archive_path)
        return downloaded_path
    except Exception:
        if not resume:
            transfer_path.unlink(missing_ok=True)
        raise


def download(
    *,
    checkpoint_id: str,
    output_dir: str | os.PathLike[str],
    extract: bool = True,
    resume: bool = False,
    overwrite: bool = False,
    api_key: str | None = None,
    show_progress: bool = False,
    reuse_existing: bool = False,
) -> Path:
    """Download a PyTRIO checkpoint and optionally return its adapter folder.

    Archive bytes are saved as ``<output_dir>/<checkpoint_id>.tar``. Extracted
    files are first written to a sibling temporary directory and only become
    visible at ``<output_dir>/<checkpoint_id>`` after validation succeeds.
    Set ``show_progress`` to display archive transfer bytes on stderr when
    available. Resumed transfers need a client with native progress callbacks.
    Set ``reuse_existing`` to use a local archive and validate any extracted
    adapter. Explicit overwrite and resume options take precedence.
    """

    checkpoint_id = _validate_checkpoint_id(checkpoint_id)
    output_root = Path(output_dir).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    archive_path = output_root / f"{checkpoint_id}.tar"
    extracted_path = output_root / checkpoint_id

    archive_exists = archive_path.exists() or archive_path.is_symlink()
    extracted_exists = extracted_path.exists() or extracted_path.is_symlink()
    use_cached_archive = archive_exists and reuse_existing and not overwrite and not resume
    if archive_exists and not (use_cached_archive or overwrite or resume):
        raise WeightsDownloadError(f"Checkpoint archive already exists: {archive_path}")
    if extract and extracted_exists and not (use_cached_archive or overwrite):
        raise WeightsArtifactError(f"Checkpoint output directory already exists: {extracted_path}")

    if use_cached_archive:
        # Validate the tar before treating an existing path as a completed
        # download. A cached tar can be extracted locally on its first use.
        if archive_path.is_symlink() or not archive_path.is_file():
            raise WeightsArtifactError(f"Cached checkpoint archive must be a regular file: {archive_path}")
        if not extract or extracted_exists:
            try:
                with tarfile.open(archive_path, mode="r:*") as archive:
                    archive.getmembers()
            except (OSError, tarfile.TarError) as error:
                raise WeightsArtifactError(f"Cached checkpoint archive is invalid: {archive_path}") from error
            result = _find_adapter(extracted_path) if extract else archive_path
            logger.info("Checkpoint already downloaded. Reusing %s", result)
            return result
        downloaded_path = archive_path
    else:
        downloaded_path = _transfer_archive(
            checkpoint_id, archive_path, api_key=api_key, resume=resume, show_progress=show_progress
        )

    if not extract:
        logger.info("Checkpoint archive downloaded: %s", downloaded_path)
        return downloaded_path

    staging = Path(tempfile.mkdtemp(prefix=f".{checkpoint_id}.", dir=output_root))
    try:
        adapter_path = _extract_archive(downloaded_path, staging)
        _publish_directory(staging, extracted_path, overwrite)
        # Return the adapter's nested location when the checkpoint has a
        # top-level wrapper directory, otherwise return the checkpoint root.
        relative_adapter = adapter_path.relative_to(staging)
        result = extracted_path / relative_adapter
        if use_cached_archive:
            logger.info("Checkpoint already downloaded. Extracted local archive to %s", result)
        else:
            logger.info("Checkpoint downloaded and extracted: %s", result)
        return result
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise
