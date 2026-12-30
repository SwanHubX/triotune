"""Compatibility helpers for PyTRIO checkpoint clients and transfers.

The supported PyTRIO range spans two public client-construction APIs. Older
releases require a ``ServiceClient`` factory, while newer releases allow an
independent ``RestClient``. Keep that difference here so the weight API can
operate against either form without depending on SDK internals.
"""

from __future__ import annotations

import inspect
import os
import tempfile
import urllib.request
from dataclasses import dataclass
from http.client import HTTPException
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Callable

import pytrio as trio
from packaging.version import InvalidVersion, Version

from .errors import WeightsDownloadError


@dataclass
class CheckpointRestClient:
    """Own a RestClient and, for old SDKs, its ServiceClient parent.

    PyTRIO 0.2.9 and 0.2.10 create their RestClient through a root client and
    expose no public close method. Holding both references for the operation
    keeps the shared runtime alive. Newer SDK clients are closed explicitly.
    """

    client: Any
    owner: Any | None = None

    def close(self) -> None:
        """Release a newer standalone client when the SDK exposes close()."""

        close = getattr(self.client, "close", None)
        if callable(close):
            close()

    def __enter__(self) -> CheckpointRestClient:
        """Allow callers to use the lease with a with statement."""

        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        """Close the owned client without masking an active operation error."""

        try:
            self.close()
        except Exception:
            if exc_value is None:
                raise


def _sdk_version() -> Version | None:
    """Return the installed PyTRIO version when distribution metadata exists."""

    try:
        return Version(version("pytrio"))
    except PackageNotFoundError:
        return None
    except InvalidVersion as error:
        raise WeightsDownloadError("The installed PyTRIO version is not valid.") from error


def require_sdk_feature(name: str, minimum_version: str) -> None:
    """Require a feature only at the operation boundary that needs it.

    Feature checks do not run during module import. Callers should first look
    for a public equivalent API, then use this helper only when no equivalent
    is available in the installed SDK.
    """

    installed = _sdk_version()
    required = Version(minimum_version)
    if installed is None:
        raise WeightsDownloadError(
            f"PyTRIO feature {name!r} requires PyTRIO >= {required}, but the "
            "installed distribution version is unavailable."
        )
    if installed < required:
        raise WeightsDownloadError(
            f"PyTRIO feature {name!r} requires PyTRIO >= {required}; "
            f"installed version is {installed}."
        )


def _accepts_keyword(function: Callable[..., Any], name: str) -> bool:
    """Check a public callable signature before passing an optional keyword."""

    try:
        parameters = inspect.signature(function).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(
        parameter.name == name or parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters
    )


def supports_download_progress(rest_client: Any = None) -> bool:
    """Check for native byte callbacks on a client or the installed public API."""

    client = getattr(trio, "RestClient", None) if rest_client is None else rest_client
    download = getattr(client, "download_checkpoint", None)
    return callable(download) and _accepts_keyword(download, "on_progress")


def create_checkpoint_rest_client(api_key: str | None = None) -> CheckpointRestClient:
    """Create a checkpoint client using the installed SDK's public API.

    PyTRIO 0.2.11 added independent ``RestClient`` construction. Earlier
    versions accept a runtime only, so create the root client and call its
    documented ``create_rest_client`` factory instead.
    """

    rest_client_type = getattr(trio, "RestClient", None)
    if callable(rest_client_type) and _accepts_keyword(rest_client_type, "api_key"):
        client = rest_client_type(api_key=api_key)
        return CheckpointRestClient(client=client)

    service_client_type = getattr(trio, "ServiceClient", None)
    if not callable(service_client_type):
        require_sdk_feature("checkpoint RestClient construction", "0.2.11")

    try:
        owner = service_client_type(api_key=api_key)
        factory = getattr(owner, "create_rest_client", None)
        if not callable(factory):
            require_sdk_feature("ServiceClient.create_rest_client", "0.2.9")
        client = factory()
    except WeightsDownloadError:
        raise
    except Exception as error:
        raise WeightsDownloadError("Could not initialize the PyTRIO checkpoint client.") from error

    return CheckpointRestClient(client=client, owner=owner)


def _download_with_sdk(
    rest_client: Any,
    checkpoint_id: str,
    destination_path: Path,
    *,
    resume: bool,
    on_progress: Callable[[int, int | None], None] | None,
) -> Path:
    """Use PyTRIO's public downloader with explicit, version-stable options."""

    download = getattr(rest_client, "download_checkpoint", None)
    if not callable(download):
        raise AttributeError("download_checkpoint")

    kwargs: dict[str, Any] = {}
    if _accepts_keyword(download, "resume"):
        # SDK defaults changed between 0.2.10 and 0.2.11. Always supply our
        # explicit value so the high-level API has one stable default.
        kwargs["resume"] = resume
    elif resume:
        raise WeightsDownloadError(
            "This PyTRIO version cannot control checkpoint download resume behavior."
        )

    if on_progress is not None:
        if not _accepts_keyword(download, "on_progress"):
            # PyTRIO 0.2.9/0.2.10 expose a signed URL but do not report
            # offsets from their downloader. Stream fresh transfers ourselves
            # when a caller requests progress, and leave SDK resume semantics intact.
            if not resume and callable(getattr(rest_client, "get_checkpoint_archive_url", None)):
                return _download_from_archive_url(
                    rest_client, checkpoint_id, destination_path, resume=False, on_progress=on_progress
                )
            raise WeightsDownloadError(
                "Checkpoint download progress callbacks require PyTRIO >= 0.2.11."
            )
        kwargs["on_progress"] = on_progress

    try:
        result = download(checkpoint_id, destination_path, **kwargs).result()
    except WeightsDownloadError:
        raise
    except Exception as error:
        # SDK/transport exceptions may include signed URLs. Keep the public
        # message actionable without copying those secrets into the exception.
        raise WeightsDownloadError(
            f"PyTRIO failed to download checkpoint {checkpoint_id!r}."
        ) from error

    result_path = getattr(result, "path", destination_path)
    return Path(result_path)


def _download_from_archive_url(
    rest_client: Any,
    checkpoint_id: str,
    destination_path: Path,
    *,
    resume: bool,
    on_progress: Callable[[int, int | None], None] | None = None,
    chunk_size: int = 1024 * 1024,
) -> Path:
    """Stream a fresh archive through the SDK's public signed-URL API.

    Use this path when a native downloader or its byte-offset callback is
    unavailable. Read the total from HTTP when the server reports it.
    """

    if resume:
        raise WeightsDownloadError(
            "Resuming a checkpoint download requires PyTRIO's download_checkpoint API."
        )

    get_url = getattr(rest_client, "get_checkpoint_archive_url", None)
    if not callable(get_url):
        require_sdk_feature("checkpoint archive download", "0.2.9")
        # An installed version can satisfy the minimum while the supplied
        # client still lacks both public download methods.
        raise WeightsDownloadError(
            "The PyTRIO client does not expose a public checkpoint archive download API."
        )

    try:
        response = get_url(checkpoint_id).result()
        download_url = response.url
    except Exception as error:
        raise WeightsDownloadError(
            f"Could not get a download URL for checkpoint {checkpoint_id!r}."
        ) from error

    destination_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=destination_path.parent, prefix=f".{destination_path.name}.",
            suffix=".partial", delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            with urllib.request.urlopen(download_url) as response_stream:
                try:
                    total = int(response_stream.headers.get("Content-Length"))
                except (TypeError, ValueError):
                    total = None
                offset = 0
                if on_progress is not None:
                    on_progress(offset, total)
                while chunk := response_stream.read(chunk_size):
                    temporary_file.write(chunk)
                    offset += len(chunk)
                    if on_progress is not None:
                        on_progress(offset, total)
                if total is not None and offset != total:
                    raise OSError("Checkpoint archive transfer did not match Content-Length.")
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        temporary_path.replace(destination_path)
    except (OSError, HTTPException) as error:
        # Do not expose the signed URL embedded in a transport exception.
        raise WeightsDownloadError(
            f"Could not download checkpoint {checkpoint_id!r} from its signed URL."
        ) from error
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    return destination_path


def download_checkpoint_archive(
    rest_client: Any,
    checkpoint_id: str,
    destination_path: str | os.PathLike[str],
    *,
    resume: bool,
    on_progress: Callable[[int, int | None], None] | None = None,
) -> Path:
    """Download one PyTRIO checkpoint archive and return its local path.

    The SDK downloader is preferred because it owns signed URL refresh and
    transfer recovery. A fresh transfer can use the public archive URL when
    the SDK lacks the downloader or a requested progress callback.
    """

    destination = Path(destination_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    if callable(getattr(rest_client, "download_checkpoint", None)):
        return _download_with_sdk(
            rest_client,
            checkpoint_id,
            destination,
            resume=resume,
            on_progress=on_progress,
        )

    return _download_from_archive_url(
        rest_client,
        checkpoint_id,
        destination,
        resume=resume,
        on_progress=on_progress,
    )
