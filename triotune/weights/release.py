"""Download, build, and publish a weights artifact with resumable local state."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import tarfile
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Iterator, Literal

from ..utils.artifacts import write_json_atomic
from .adapter import build_lora_adapter
from .artifacts import commit_output, validate_adapter_directory, validate_model_directory
from .compat import supports_download_progress
from .download import _validate_checkpoint_id, download
from .errors import (
    WeightsArtifactError, WeightsBuildError, WeightsDownloadError, WeightsPublishError, _UnsupportedAdapterLayout,
)
from .merge import MergeStrategy, _DTYPES, build_hf_model, build_ms_model
from .model_card import ModelCardConfig
from .models import _base_model_reference
from .publish import _repo_url, publish_to_hf_hub, publish_to_ms_hub

_Artifact = Literal["merged", "adapter"]
_Hub = Literal["huggingface", "modelscope"]
_HUBS = ("huggingface", "modelscope")
_MANIFEST_VERSION = 1
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ReleaseResult:
    """Local artifact and Hub location for a completed release."""

    checkpoint_id: str
    artifact: _Artifact
    local_path: Path
    hub: _Hub
    repo_id: str
    url: str


# ------------------------------------------------------------------
# Input validation and release ownership
# ------------------------------------------------------------------

def _validate_repo_id(repo_id: str, hub: _Hub) -> None:
    """Require a Hub repository identifier before a checkpoint is downloaded."""
    if (
        not isinstance(repo_id, str)
        or not re.fullmatch(r"[\w.-]+/[\w.-]+", repo_id)
        or any(part in {".", ".."} for part in repo_id.split("/"))
    ):
        raise ValueError("repo_id must be a valid 'namespace/name' identifier.")

    if hub == "huggingface":
        from huggingface_hub.utils import HFValidationError, validate_repo_id

        try:
            validate_repo_id(repo_id)
        except HFValidationError:
            raise ValueError("repo_id is invalid for Hugging Face.") from None


@contextmanager
def _reserve_output(root: Path) -> Iterator[None]:
    """Give one release invocation exclusive ownership of its output paths."""
    root.mkdir(parents=True, exist_ok=True)
    lock = root / ".release.lock"
    try:
        lock.mkdir()
    except FileExistsError:
        raise WeightsArtifactError(f"Release output is already reserved: {root}") from None
    try:
        yield
    finally:
        lock.rmdir()


# ------------------------------------------------------------------
# Manifest persistence and validation of reusable artifacts
# ------------------------------------------------------------------

def _installed_version(package: str) -> str | None:
    """Allow source-tree execution when distribution metadata is unavailable."""
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def _runtime_versions() -> dict[str, str | None]:
    """Record the SDK and Triotune versions that write each stage."""
    return {package: _installed_version(package) for package in ("triotune", "pytrio")}


def _read_manifest(path: Path, identity: dict[str, Any]) -> dict[str, Any] | None:
    """Load only a recognized manifest for this exact release request."""
    if path.is_symlink():
        raise WeightsArtifactError(f"Release manifest must be a regular file: {path}")
    if not path.exists():
        return None
    if not path.is_file():
        raise WeightsArtifactError(f"Release manifest must be a regular file: {path}")
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        # A malformed file may contain arbitrary text, including credentials.
        raise WeightsArtifactError(f"Invalid release manifest: {path}") from None
    if (
        not isinstance(state, dict)
        or state.get("schema_version") != _MANIFEST_VERSION
        or state.get("completed_stage") not in ("downloaded", "built", "published")
        or not isinstance(state.get("checkpoint_adapter"), str)
        or not isinstance(versions := state.get("versions"), dict)
        or set(versions) != {"triotune", "pytrio"}
        or any(value is not None and not isinstance(value, str) for value in versions.values())
    ):
        raise WeightsArtifactError(f"Invalid release manifest: {path}")
    if state.get("identity") != identity:
        raise WeightsArtifactError(f"Release inputs do not match the manifest: {path}")
    # Rebuild the known fields when writing a checkpoint again. This prevents
    # unrelated fields from a hand-edited manifest from propagating.
    return {
        "schema_version": _MANIFEST_VERSION,
        "identity": identity,
        "versions": _runtime_versions(),
        "completed_stage": state["completed_stage"],
        "checkpoint_adapter": state["checkpoint_adapter"],
    }


def _validate_checkpoint(root: Path, checkpoint_id: str, adapter_relative: str) -> Path:
    """Recheck the saved archive and nested adapter within the checkpoint area."""
    relative = Path(adapter_relative)
    if (
        relative.is_absolute()
        or not relative.parts
        or relative.parts[0] != checkpoint_id
        or ".." in relative.parts
    ):
        raise WeightsArtifactError("The release manifest has an invalid checkpoint adapter path.")
    archive = root / f"{checkpoint_id}.tar"
    adapter = root / relative
    if root.is_symlink() or archive.is_symlink() or adapter.resolve() != adapter:
        raise WeightsArtifactError(f"Release checkpoint paths must stay inside {root}.")
    if not archive.is_file() or not tarfile.is_tarfile(archive):
        raise WeightsArtifactError(f"Release checkpoint archive is missing or invalid: {archive}")
    _validate_artifact(adapter, "adapter")
    return adapter


def _validate_artifact(path: Path, artifact: _Artifact) -> None:
    """Check the expected output format before reusing or uploading the folder."""
    if path.is_symlink() or any(item.is_symlink() for item in path.rglob("*")):
        raise WeightsArtifactError(f"Release artifact contains a symbolic link: {path}")
    if artifact == "adapter":
        validate_adapter_directory(path)
    else:
        if (path / "adapter_config.json").exists():
            raise WeightsArtifactError(f"Expected a merged model at {path}, found an adapter config.")
        validate_model_directory(path)


# ------------------------------------------------------------------
# Checkpoint, build, and publication stages
# ------------------------------------------------------------------

def _download_checkpoint(
    checkpoint_root: Path, checkpoint_id: str, api_key: str | None, *, show_progress: bool,
) -> str:
    """Stage both checkpoint outputs and expose the adapter's relative path."""
    # An extraction error can leave a complete tar behind. A private staging
    # directory keeps that tar out of the next release attempt's way.
    with TemporaryDirectory(prefix=".checkpoint-", dir=checkpoint_root.parent) as directory:
        staging = Path(directory)
        try:
            downloaded = download(
                checkpoint_id=checkpoint_id, output_dir=staging, api_key=api_key, show_progress=show_progress,
            )
        except Exception:
            raise WeightsDownloadError(f"Could not download checkpoint {checkpoint_id!r}.") from None
        try:
            adapter_relative = downloaded.relative_to(staging).as_posix()
        except ValueError:
            raise WeightsArtifactError("The downloaded adapter is outside the release staging directory.") from None
        _validate_checkpoint(staging, checkpoint_id, adapter_relative)
        commit_output(staging, checkpoint_root)
    return adapter_relative


def _publish_artifact(
    *,
    hub: _Hub,
    repo_id: str,
    local_path: Path,
    private: bool,
    token: str | None,
    model_card: ModelCardConfig | None,
) -> str:
    """Dispatch the upload and report its retryable local artifact on failure."""
    try:
        if hub == "huggingface":
            return publish_to_hf_hub(
                model_path=local_path, repo_id=repo_id, private=private,
                token=token, model_card=model_card,
            )
        return publish_to_ms_hub(
            model_path=local_path, repo_id=repo_id,
            visibility="private" if private else "public", token=token, model_card=model_card,
        )
    except Exception:
        # SDK tracebacks can contain credentials or signed URLs. Include the
        # local artifact and destination without rendering the remote response.
        raise WeightsPublishError(
            f"Could not publish to {hub} repo {repo_id!r}. Artifact retained at {local_path}.",
            local_path=local_path,
        ) from None


def release(
    *,
    checkpoint_id: str,
    base_model: str,
    artifact: _Artifact,
    hub: _Hub,
    repo_id: str,
    output_dir: str | os.PathLike[str],
    base_source: _Hub = "huggingface",
    private: bool = True,
    token: str | None = None,
    model_card: ModelCardConfig | None = None,
    api_key: str | None = None,
    dtype: str | None = None,
    merge_strategy: MergeStrategy | None = None,
    trust_remote_code: bool = False,
    show_progress: bool = False,
) -> ReleaseResult:
    """Publish an adapter or merged model, resuming a matching local release.

    The output directory holds ``checkpoint/``, ``artifact/``, and
    ``release-manifest.json``. Each completed stage is recorded atomically.
    A publication error exposes the built directory through ``local_path``.
    Build overrides are part of the manifest identity so a retry can only
    reuse artifacts produced with the same effective settings.
    ``show_progress`` enables the download byte counter when the SDK provides
    callbacks. Stage status is available through this module's INFO logger.
    """
    _validate_checkpoint_id(checkpoint_id)
    if artifact not in ("merged", "adapter"):
        raise ValueError("artifact must be 'merged' or 'adapter'.")
    if base_source not in _HUBS or hub not in _HUBS:
        raise ValueError("base_source and hub must be 'huggingface' or 'modelscope'.")
    _validate_repo_id(repo_id, hub)
    if not isinstance(private, bool):
        raise ValueError("private must be a boolean.")
    if not isinstance(trust_remote_code, bool):
        raise ValueError("trust_remote_code must be a boolean.")
    if artifact == "adapter" and (dtype is not None or merge_strategy is not None):
        raise ValueError("dtype and merge_strategy are only supported for merged artifacts.")
    if dtype is not None and dtype not in _DTYPES:
        raise ValueError("dtype must be bfloat16, float16, or float32.")
    if merge_strategy is not None and merge_strategy not in ("auto", "shard", "full"):
        raise ValueError("merge_strategy must be 'auto', 'shard', or 'full'.")
    if model_card is not None and not isinstance(model_card, ModelCardConfig):
        raise ValueError("model_card must be a ModelCardConfig.")
    if not isinstance(base_model, str) or not base_model.strip():
        raise ValueError("base_model must be a supported deployment ID or a local directory.")
    try:
        model_ref, is_local = _base_model_reference(base_model)
    except WeightsBuildError:
        raise ValueError("base_model must be a supported deployment ID or a local directory.") from None
    if not os.fspath(output_dir):
        raise ValueError("output_dir must be a non-empty directory path.")
    root = Path(output_dir).expanduser().resolve()
    if root.exists() and not root.is_dir():
        raise WeightsArtifactError(f"Release output must be a directory: {root}")

    # Only the merge selects a base source. Bind the effective source and
    # publication options to the release without persisting free-form card text.
    if artifact == "adapter":
        base_source = "huggingface"
    # Omit builder defaults from the identity to resume manifests written
    # before these flags were introduced. Explicit defaults are equivalent.
    build_options: dict[str, Any] = {}
    if dtype is not None and dtype != "bfloat16":
        build_options["dtype"] = dtype
    if merge_strategy is not None and merge_strategy != "auto":
        build_options["merge_strategy"] = merge_strategy
    if trust_remote_code:
        build_options["trust_remote_code"] = True
    identity = {
        "checkpoint_id": checkpoint_id,
        "base_model": model_ref if is_local else base_model,
        "artifact": artifact,
        "base_source": base_source,
        "hub": hub,
        "repo_id": repo_id,
        "private": private,
        "model_card_sha256": None if model_card is None else hashlib.sha256(
            json.dumps(asdict(model_card), sort_keys=True).encode("utf-8")
        ).hexdigest(),
        **build_options,
    }
    checkpoint_root = root / "checkpoint"
    local_path = root / "artifact"
    manifest_path = root / "release-manifest.json"

    with _reserve_output(root):
        state = _read_manifest(manifest_path, identity)
        if state is None:
            if any(path.exists() or path.is_symlink() for path in (checkpoint_root, local_path)):
                raise WeightsArtifactError(f"Release output already exists without a manifest: {root}")
            logger.info("Downloading checkpoint.")
            # Older SDKs still emit the stage message and keep their native
            # downloader. Only a native callback can drive the byte counter.
            adapter_relative = _download_checkpoint(
                checkpoint_root, checkpoint_id, api_key,
                show_progress=show_progress and supports_download_progress(),
            )
            state = {
                "schema_version": _MANIFEST_VERSION,
                "identity": identity,
                "versions": _runtime_versions(),
                "completed_stage": "downloaded",
                "checkpoint_adapter": adapter_relative,
            }
            write_json_atomic(manifest_path, state)

            adapter_path = checkpoint_root / adapter_relative
        else:
            adapter_path = _validate_checkpoint(checkpoint_root, checkpoint_id, state["checkpoint_adapter"])
            logger.info("Reusing downloaded checkpoint.")
        if state["completed_stage"] == "downloaded":
            if local_path.exists() or local_path.is_symlink():
                raise WeightsArtifactError(f"Unrecorded release artifact already exists: {local_path}")
            build = build_hf_model if base_source == "huggingface" else build_ms_model
            if artifact == "adapter":
                build = build_lora_adapter
            logger.info("Building release artifact.")
            try:
                build(base_model=base_model, adapter_path=adapter_path, output_path=local_path, **build_options)
            except _UnsupportedAdapterLayout:
                raise
            except Exception:
                raise WeightsBuildError(f"Could not build the release artifact at {local_path}.") from None
            _validate_artifact(local_path, artifact)
            state["completed_stage"] = "built"
            write_json_atomic(manifest_path, state)
        else:
            _validate_artifact(local_path, artifact)
            if artifact == "adapter":
                _, config, _ = validate_adapter_directory(local_path)
                # Older releases copied the original expert layout. An
                # existing receipt must not publish those incomplete adapters.
                if config.get("trio_moe_format"):
                    raise _UnsupportedAdapterLayout(
                        "This release contains an older PyTRIO expert adapter. "
                        "Use a new release output directory to rebuild it for PEFT."
                    )
            logger.info("Reusing built release artifact.")

        # A completed manifest is a local receipt. The canonical URL can be
        # reconstructed without persisting URLs from any service response.
        if state["completed_stage"] == "published":
            url = _repo_url(hub, repo_id)
            logger.info("Release already published.")
        else:
            logger.info("Publishing release artifact.")
            url = _publish_artifact(
                hub=hub, repo_id=repo_id, local_path=local_path, private=private,
                token=token, model_card=model_card,
            )
            state["completed_stage"] = "published"
            write_json_atomic(manifest_path, state)

        return ReleaseResult(checkpoint_id, artifact, local_path, hub, repo_id, url)
