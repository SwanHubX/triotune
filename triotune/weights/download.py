"""Checkpoint download and safe archive materialization."""

from __future__ import annotations

import json
import os
import shutil
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

from .compat import create_checkpoint_rest_client, download_checkpoint_archive
from .errors import WeightsArtifactError, WeightsDownloadError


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

    candidates = []
    for config_path in destination.rglob("adapter_config.json"):
        weight_path = config_path.parent / "adapter_model.safetensors"
        if weight_path.is_file():
            candidates.append(config_path.parent)
    if len(candidates) != 1:
        raise WeightsArtifactError(
            "Checkpoint must contain exactly one adapter_config.json with a matching "
            f"adapter_model.safetensors; found {len(candidates)} valid adapters."
        )
    try:
        config = json.loads((candidates[0] / "adapter_config.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise WeightsArtifactError("Checkpoint adapter_config.json is invalid.") from error
    if not isinstance(config, dict):
        raise WeightsArtifactError("Checkpoint adapter_config.json must contain a JSON object.")
    return candidates[0]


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


def download(
    *,
    checkpoint_id: str,
    output_dir: str | os.PathLike[str],
    extract: bool = True,
    resume: bool = False,
    overwrite: bool = False,
    api_key: str | None = None,
) -> Path:
    """Download a PyTRIO checkpoint and optionally return its adapter folder.

    Archive bytes are saved as ``<output_dir>/<checkpoint_id>.tar``. Extracted
    files are first written to a sibling temporary directory and only become
    visible at ``<output_dir>/<checkpoint_id>`` after validation succeeds.
    """

    checkpoint_id = _validate_checkpoint_id(checkpoint_id)
    output_root = Path(output_dir).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    archive_path = output_root / f"{checkpoint_id}.tar"
    extracted_path = output_root / checkpoint_id

    if archive_path.exists() and not overwrite and not resume:
        raise WeightsDownloadError(f"Checkpoint archive already exists: {archive_path}")
    if extract and extracted_path.exists() and not overwrite:
        raise WeightsArtifactError(f"Checkpoint output directory already exists: {extracted_path}")

    # A fresh transfer lands in a sibling file first. This prevents a failed
    # request from truncating a previously downloaded archive when overwrite
    # was explicitly requested. Resume must keep using the stable archive path.
    transfer_path = archive_path
    if not resume:
        transfer_path = output_root / f".{checkpoint_id}.download.partial"
        transfer_path.unlink(missing_ok=True)

    try:
        with create_checkpoint_rest_client(api_key) as lease:
            downloaded_path = download_checkpoint_archive(
                lease.client, checkpoint_id, transfer_path, resume=resume
            )
    except Exception:
        if not resume:
            transfer_path.unlink(missing_ok=True)
        raise

    if not resume:
        Path(downloaded_path).replace(archive_path)
        downloaded_path = archive_path

    if not extract:
        return downloaded_path

    staging = Path(tempfile.mkdtemp(prefix=f".{checkpoint_id}.", dir=output_root))
    try:
        adapter_path = _extract_archive(downloaded_path, staging)
        _publish_directory(staging, extracted_path, overwrite)
        # Return the adapter's nested location when the checkpoint has a
        # top-level wrapper directory, otherwise return the checkpoint root.
        relative_adapter = adapter_path.relative_to(staging)
        return extracted_path / relative_adapter
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise
