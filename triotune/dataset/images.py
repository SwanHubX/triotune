"""Shared image content, explicit path context, and bounded image decoding.

Importing this module does not require vision dependencies or open resources.
Normalization only copies structures; resolve_image performs the actual I/O.
"""

from __future__ import annotations

import base64
import binascii
import io
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit


@dataclass(frozen=True, slots=True)
class ImageLimits:
    """Per-image limits, applied to the exact compressed bytes sent downstream."""

    max_bytes: int = 20 * 1024 * 1024
    max_pixels: int = 40_000_000
    formats: tuple[str, ...] = ("PNG", "JPEG", "WEBP", "GIF")
    timeout: float = 10.0

    def __post_init__(self):
        import math

        for name in ("max_bytes", "max_pixels"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")
        if (
            isinstance(self.timeout, bool)
            or not isinstance(self.timeout, (int, float))
            or not math.isfinite(self.timeout)
            or self.timeout <= 0
        ):
            raise ValueError("timeout must be a positive finite number of seconds.")
        if not isinstance(self.formats, tuple) or not self.formats or any(
            not isinstance(item, str) or item not in {"PNG", "JPEG", "WEBP", "GIF"}
            for item in self.formats
        ):
            raise ValueError("formats must be a non-empty tuple of PNG/JPEG/WEBP/GIF names.")


@dataclass(frozen=True, slots=True)
class ResolvedImage:
    """Validated compressed content; callers decode these same bytes."""

    data: bytes = field(repr=False)
    format: str
    width: int
    height: int


def _image_source(source: Any, *, location: str) -> Any:
    if isinstance(source, str):
        if not source.strip():
            raise ValueError(f"{location} must not be empty.")
        return source
    if isinstance(source, Path):
        return source
    if isinstance(source, bytes):
        if not source:
            raise ValueError(f"{location} must not be empty.")
        return source
    if isinstance(source, Mapping):
        data, path = source.get("bytes"), source.get("path")
        if data is not None and not isinstance(data, bytes):
            raise TypeError(f"{location}.bytes must be bytes or null.")
        if path is not None and (not isinstance(path, (str, Path)) or not str(path).strip()):
            raise TypeError(f"{location}.path must be a non-empty local path or null.")
        if data is None and path is None:
            raise TypeError(f"{location} needs bytes or path in an HF image object.")
        return dict(source)
    # Only Python image objects require Pillow during normalization.
    try:
        from PIL.Image import Image
    except ImportError:
        Image = ()
    if isinstance(source, Image):
        return source
    raise TypeError(f"{location} must be a path, URL, bytes, PIL image or HF path/bytes object.")


def normalize_content(content: Any, *, location: str = "content") -> str | list[dict[str, Any]]:
    """Copy ordered text/image/image_url blocks into canonical image blocks.

    Source objects and metadata are retained without decoding or downloading.
    An image_url block reads only image_url.url (or its string shorthand).
    """

    if isinstance(content, str):
        return content
    if not isinstance(content, (list, tuple)):
        raise TypeError(f"{location} must be text or an ordered content block list.")
    result = []
    for index, block in enumerate(content):
        at = f"{location}[{index}]"
        if not isinstance(block, Mapping):
            raise TypeError(f"{at} must be a content block object.")
        kind = block.get("type")
        if not isinstance(kind, str):
            raise TypeError(f"{at}.type must be a string.")
        normalized = dict(block)
        if kind == "text":
            if not isinstance(block.get("text"), str):
                raise TypeError(f"{at}.text must be a string.")
            if block.get("image") is not None or block.get("image_url") is not None:
                raise ValueError(f"{at} text block must not contain image sources.")
        elif kind in {"image", "image_url"}:
            if any(block.get(key) is not None for key in {"image", "image_url", "url", "source"} - {kind}):
                raise ValueError(f"{at} contains conflicting image source fields.")
            source = block.get(kind)
            if kind == "image_url":
                if isinstance(source, Mapping):
                    if "detail" in source:
                        normalized.setdefault("detail", source["detail"])
                    source = source.get("url")
                if not isinstance(source, str):
                    raise TypeError(f"{at}.image_url must contain a URL/path string.")
            normalized.pop("image_url", None)
            normalized["type"] = "image"
            normalized["image"] = _image_source(source, location=f"{at}.{kind}")
        else:
            raise ValueError(f"{at}.type must be text, image or image_url.")
        result.append(normalized)
    return result


def normalize_messages(value: Any, *, location: str) -> list[dict[str, Any]]:
    """Copy messages, preserving identity fields and the established role aliases."""

    if not isinstance(value, (list, tuple)) or not value:
        raise TypeError(f"{location} must be a non-empty message list.")
    aliases = {"human": "user", "gpt": "assistant", "function_call": "assistant", "observation": "tool"}
    result = []
    for index, message in enumerate(value):
        at = f"{location}[{index}]"
        if not isinstance(message, Mapping):
            raise TypeError(f"{at} must be an object.")
        role = message.get("role", message.get("from"))
        if not isinstance(role, str) or not role.strip():
            raise TypeError(f"{at}.role must be a non-empty string.")
        normalized = dict(message)
        normalized["role"] = aliases.get(role, role)
        normalized["content"] = normalize_content(
            message.get("content", message.get("value")), location=f"{at}.content"
        )
        normalized.pop("from", None)
        normalized.pop("value", None)
        result.append(normalized)
    return result


def _http_image_url(source: Any, *, location: str) -> str:
    if not isinstance(source, str) or not source.startswith(("http://", "https://", "data:")):
        raise ValueError(f"{location} must be an HTTP(S) URL or data URL.")
    return source


def normalize_openai_chat_content(content: Any, *, location: str = "content"):
    """Convert Chat Completions content without permitting server-local files."""

    if isinstance(content, str):
        return content
    if not isinstance(content, (list, tuple)):
        raise TypeError(f"{location} must be text or a content block list.")
    for index, block in enumerate(content):
        if (
            not isinstance(block, Mapping)
            or not isinstance(block.get("type"), str)
            or block["type"] not in {"text", "image_url"}
        ):
            raise ValueError(f"{location}[{index}] must be a text or image_url block.")
    normalized = normalize_content(content, location=location)
    for index, block in enumerate(normalized):
        if block["type"] == "image":
            _http_image_url(block["image"], location=f"{location}[{index}].image_url")
    return normalized


def normalize_openai_responses_content(content: Any, *, location: str = "content"):
    """Convert Responses input_text/input_image blocks to the same internal form."""

    if isinstance(content, str):
        return content
    if not isinstance(content, (list, tuple)):
        raise TypeError(f"{location} must be text or a content block list.")
    converted = []
    for index, block in enumerate(content):
        at = f"{location}[{index}]"
        if not isinstance(block, Mapping):
            raise TypeError(f"{at} must be an object.")
        item = dict(block)
        if item.get("type") == "input_text":
            item["type"] = "text"
        elif item.get("type") == "input_image":
            _http_image_url(item.get("image_url"), location=f"{at}.image_url")
            if "file_id" in item:
                raise ValueError(f"{at} file_id image sources are unsupported.")
            item["type"] = "image_url"
        else:
            raise ValueError(f"{at}.type must be input_text or input_image.")
        converted.append(item)
    return normalize_content(converted, location=location)


def _resolve_path(source: Any, *, base_dir: str | Path | None, location: str) -> Any:
    if isinstance(source, Mapping):
        result = dict(source)
        # HF bytes take precedence over path, which can be an unused cache hint.
        if result.get("bytes") is None and result.get("path") is not None:
            result["path"] = _resolve_path(result["path"], base_dir=base_dir, location=location)
        return result
    if not isinstance(source, (str, Path)):
        return source
    if isinstance(source, str) and source.startswith(("http://", "https://", "data:")):
        return source
    if isinstance(source, str) and urlsplit(source).scheme:
        raise ValueError(f"{location} uses an unsupported image URL scheme.")
    path = Path(source).expanduser()
    if not path.is_absolute():
        if base_dir is None or not Path(base_dir).expanduser().is_absolute():
            raise ValueError(f"{location} relative image paths require an absolute base_dir.")
        path = Path(base_dir).expanduser() / path
    return str(path.resolve())


def resolve_image_paths(
    row: Mapping[str, Any], *, base_dir: str | Path | None = None, location: str = "Dataset row"
) -> dict[str, Any]:
    """Copy a row and resolve images only in its recognized conversational fields."""

    location = getattr(row, "location", location)
    base_dir = getattr(row, "base_dir", base_dir)
    result = dict(row)
    for key in ("messages", "prompt", "completion", "chosen", "rejected"):
        value = result.get(key)
        if not isinstance(value, (list, tuple)) or not value or not isinstance(value[0], Mapping):
            continue  # Preserve plain text and token input contracts.
        messages = normalize_messages(value, location=f"{location}.{key}")
        for mi, message in enumerate(messages):
            content = message["content"]
            if isinstance(content, str):
                continue
            for bi, block in enumerate(content):
                if block["type"] == "image":
                    block["image"] = _resolve_path(
                        block["image"], base_dir=base_dir,
                        location=f"{location}.{key}[{mi}].content[{bi}].image",
                    )
        result[key] = messages
    return _SourceRow(result, base_dir=base_dir, location=location)


class _SourceRow(dict):
    """File context carried outside user columns until normalization finishes."""

    def __init__(self, row, *, base_dir: str | Path | None, location: str):
        super().__init__(row)
        self.base_dir = base_dir
        self.location = location


_MIME_FORMATS = {"image/png": "PNG", "image/jpeg": "JPEG", "image/webp": "WEBP", "image/gif": "GIF"}
_SUFFIX_FORMATS = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG", ".webp": "WEBP", ".gif": "GIF"}


def _check_size(size: int, limits: ImageLimits):
    if size > limits.max_bytes:
        raise ValueError(f"image exceeds max_bytes={limits.max_bytes}.")


def _check_dimensions(width: int, height: int, limits: ImageLimits):
    if width <= 0 or height <= 0 or width * height > limits.max_pixels:
        raise ValueError(f"image dimensions {width}x{height} exceed max_pixels={limits.max_pixels}.")


def _download_image(url: str, limits: ImageLimits) -> tuple[bytes, str | None]:
    try:
        import httpx
    except ImportError:
        raise ImportError("Remote images require triotune[vision] (httpx).") from None
    # Both context managers run on error, timeout, and BaseException cancellation.
    try:
        with httpx.Client(timeout=limits.timeout, follow_redirects=True) as client:
            with client.stream("GET", url) as response:
                response.raise_for_status()
                length = response.headers.get("content-length")
                if length is not None:
                    try:
                        length = int(length)
                    except ValueError:
                        raise ValueError("invalid image Content-Length.") from None
                    if length < 0:
                        raise ValueError("invalid image Content-Length.")
                    _check_size(length, limits)
                media_type = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
                declared = _MIME_FORMATS.get(media_type)
                if media_type and declared is None and media_type != "application/octet-stream":
                    raise ValueError("unsupported image Content-Type.")
                data = bytearray()
                # Chunk size also stays bounded when the caller selects a small limit.
                for chunk in response.iter_bytes(chunk_size=min(64 * 1024, limits.max_bytes + 1)):
                    _check_size(len(data) + len(chunk), limits)
                    data.extend(chunk)
                return bytes(data), declared
    except httpx.TimeoutException:
        raise ValueError(f"image download timed out (timeout={limits.timeout}s).") from None
    except (httpx.HTTPError, httpx.InvalidURL):
        # Do not retain URLs, credentials or response bodies in displayed errors.
        raise ValueError("image download failed.") from None


def _data_url(source: str, limits: ImageLimits) -> tuple[bytes, str]:
    # Reject before splitting or decoding a potentially enormous Base64 payload.
    max_encoded = 4 * ((limits.max_bytes + 2) // 3)
    if len(source) > max_encoded + 64:
        raise ValueError(f"data URL exceeds encoded length limit for max_bytes={limits.max_bytes}.")
    header, separator, encoded = source.partition(",")
    mime = header[5:-7].lower() if header.endswith(";base64") else ""
    if not separator or mime not in _MIME_FORMATS:
        raise ValueError("image data URL must declare a supported image MIME type and base64.")
    if len(encoded) > max_encoded:
        raise ValueError(f"data URL exceeds encoded length limit for max_bytes={limits.max_bytes}.")
    try:
        data = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error):
        raise ValueError("image data URL contains invalid Base64.") from None
    _check_size(len(data), limits)
    return data, _MIME_FORMATS[mime]


def _decode_image(data: bytes, declared: str | None, limits: ImageLimits) -> ResolvedImage:
    from PIL import Image

    _check_size(len(data), limits)
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        # verify catches structural corruption (including PNG checksums); load
        # on a fresh decoder also rejects damaged/truncated compressed pixels.
        with io.BytesIO(data) as buffer, Image.open(buffer) as image:
            format_name = image.format
            if format_name not in limits.formats:
                raise ValueError(f"image format must be one of {limits.formats}.")
            if declared is not None and declared != format_name:
                raise ValueError(f"declared image format {declared} does not match actual {format_name}.")
            width, height = image.size
            _check_dimensions(width, height, limits)
            # Pillow can accept a missing final container marker. Require the
            # compressed payload to be complete as well as decodable.
            complete = {
                "PNG": data.endswith(b"\x00\x00\x00\x00IEND\xaeB`\x82"),
                "JPEG": data.endswith(b"\xff\xd9"),
                "GIF": data.endswith(b";"),
                "WEBP": len(data) >= 12 and int.from_bytes(data[4:8], "little") + 8 == len(data),
            }
            if not complete[format_name]:
                raise ValueError("image container is truncated or contains trailing data.")
            image.verify()
        with io.BytesIO(data) as buffer, Image.open(buffer) as image:
            frames = getattr(image, "n_frames", 1)
            decoded_pixels = 0
            for frame in range(frames):
                image.seek(frame)
                _check_dimensions(*image.size, limits)
                decoded_pixels += image.width * image.height
                if decoded_pixels > limits.max_pixels:
                    raise ValueError(f"image frames exceed max_pixels={limits.max_pixels} in total.")
                image.load()
                _check_dimensions(*image.size, limits)
                if image.size != (width, height) or image.format != format_name:
                    raise ValueError("image dimensions or format changed during decoding.")
    return ResolvedImage(data, format_name, width, height)


def resolve_image(
    source: Any, *, base_dir: str | Path | None = None, allow_remote: bool = False,
    limits: ImageLimits | None = None, location: str = "Image",
) -> ResolvedImage:
    """Read and validate one source without retaining handles or re-encoding bytes.

    Relative paths require an explicit absolute base. HTTP(S) is opt-in. Errors
    contain the supplied row/message/block location, never source contents.
    PIL inputs are copied and encoded as PNG because they lack compressed bytes.
    """

    limits = ImageLimits() if limits is None else limits
    if not isinstance(limits, ImageLimits):
        raise TypeError("limits must be ImageLimits or None.")
    if type(allow_remote) is not bool:
        raise TypeError("allow_remote must be boolean.")
    try:
        source = _image_source(source, location="image source")
        declared = None
        if isinstance(source, Mapping):
            hint = source.get("path")
            if hint:
                declared = _SUFFIX_FORMATS.get(Path(hint).suffix.lower())
            source = source["bytes"] if source.get("bytes") is not None else source["path"]
        if isinstance(source, bytes):
            data = source
        elif isinstance(source, str) and source.startswith("data:"):
            data, declared = _data_url(source, limits)
        elif isinstance(source, str) and source.startswith(("http://", "https://")):
            if not allow_remote:
                raise ValueError("remote images require allow_remote=True.")
            data, declared = _download_image(source, limits)
        elif isinstance(source, (str, Path)):
            path = Path(_resolve_path(source, base_dir=base_dir, location="image source"))
            declared = _SUFFIX_FORMATS.get(path.suffix.lower())
            with path.open("rb") as handle:
                data = handle.read(limits.max_bytes + 1)
            _check_size(len(data), limits)
        else:
            _check_dimensions(*source.size, limits)
            with source.copy() as image, io.BytesIO() as buffer:
                if image.mode not in {"1", "L", "LA", "P", "RGB", "RGBA", "I", "I;16"}:
                    with image.convert("RGB") as converted:
                        converted.save(buffer, format="PNG")
                else:
                    image.save(buffer, format="PNG")
                data = buffer.getvalue()
            _check_size(len(data), limits)
            declared = "PNG"
        from PIL import Image

        try:
            return _decode_image(data, declared, limits)
        except (Image.DecompressionBombError, Image.DecompressionBombWarning):
            raise ValueError(f"image exceeds Pillow safety limits (max_pixels={limits.max_pixels}).") from None
    except ImportError:
        raise ImportError(f"{location}: image resolution requires triotune[vision].") from None
    except (TypeError, ValueError) as error:
        raise type(error)(f"{location}: {error}") from None
    except (OSError, SyntaxError, EOFError, Warning):
        raise ValueError(
            f"{location}: image is unreadable, corrupt, truncated or unsafe "
            f"(max_bytes={limits.max_bytes}, max_pixels={limits.max_pixels})."
        ) from None


def validate_openai_image_sources(endpoint: str, payload: Mapping[str, Any]) -> None:
    """Validate protocol image sources without changing the provider wire format."""
    key = "messages" if endpoint == "/v1/chat/completions" else "input"
    items = payload.get(key)
    if not isinstance(items, (list, tuple)):
        return
    for index, item in enumerate(items):
        if not isinstance(item, Mapping):
            continue  # The backend retains its existing layout validation.
        content = item.get("content", item.get("output"))
        if not isinstance(content, (list, tuple)):
            continue
        has_image = any(isinstance(part, Mapping) and part.get("type") in {"image", "image_url", "input_image"}
                        for part in content)
        if not has_image:
            continue
        location = f"HTTP request.{key}[{index}].content"
        if key == "messages":
            normalize_openai_chat_content(content, location=location)
        else:
            normalize_openai_responses_content(content, location=location)


async def resolve_image_async(
    source: Any, *, base_dir: str | Path | None = None, allow_remote: bool = False,
    limits: ImageLimits | None = None, location: str = "Image",
) -> ResolvedImage:
    """Use cancellable HTTP streaming, then the same byte/format/pixel checks."""
    if not isinstance(source, str) or not source.startswith(("https://", "http://")):
        return resolve_image(source, base_dir=base_dir, allow_remote=allow_remote, limits=limits, location=location)
    limits = ImageLimits() if limits is None else limits
    if not isinstance(limits, ImageLimits):
        raise TypeError(f"{location}: limits must be ImageLimits or None.")
    if allow_remote is not True:
        raise ValueError(f"{location}: remote images require allow_remote=True.")
    import httpx

    try:
        async with httpx.AsyncClient(timeout=limits.timeout, follow_redirects=True) as client:
            async with client.stream("GET", source) as response:
                response.raise_for_status()
                length = response.headers.get("content-length")
                if length is not None:
                    try:
                        size = int(length)
                    except ValueError:
                        raise ValueError("invalid image Content-Length.") from None
                    if size < 0:
                        raise ValueError("invalid image Content-Length.")
                    _check_size(size, limits)
                mime = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
                declared = _MIME_FORMATS.get(mime)
                if mime and declared is None and mime != "application/octet-stream":
                    raise ValueError("unsupported image Content-Type.")
                data = bytearray()
                async for chunk in response.aiter_bytes(chunk_size=min(64 * 1024, limits.max_bytes + 1)):
                    _check_size(len(data) + len(chunk), limits)
                    data.extend(chunk)
        result = resolve_image(bytes(data), limits=limits, location=location)
        if declared is not None and declared != result.format:
            raise ValueError(f"declared image format {declared} does not match actual {result.format}.")
        return result
    except httpx.TimeoutException:
        raise ValueError(f"{location}: image download timed out (timeout={limits.timeout}s).") from None
    except (httpx.HTTPError, httpx.InvalidURL):
        raise ValueError(f"{location}: image download failed.") from None
    except ValueError as error:
        if str(error).startswith(f"{location}:"):
            raise
        raise ValueError(f"{location}: {error}") from None
