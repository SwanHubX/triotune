"""Image fixtures are generated in memory; no network or binary assets needed."""

import asyncio
import base64
import copy
import io
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import httpx
try:
    from PIL import Image
except ImportError:
    Image = None

from triotune.dataset.images import (
    ImageLimits,
    normalize_content,
    normalize_openai_chat_content,
    normalize_openai_responses_content,
    resolve_image,
    resolve_image_paths,
)


def image_bytes(format="PNG", size=(8, 6)):
    with Image.new("RGB", size, "red") as image, io.BytesIO() as buffer:
        image.save(buffer, format=format)
        return buffer.getvalue()


class ImageContentTests(unittest.TestCase):
    def test_order_sources_metadata_and_original_are_preserved(self):
        content = [
            {"type": "text", "text": "before"},
            {"type": "image", "image": b"original compressed bytes"},
            {"type": "image_url", "image_url": {"url": "https://example.org/a", "detail": "high"}},
            {"type": "text", "text": "after"},
        ]
        original = copy.deepcopy(content)
        result = normalize_content(content)
        self.assertEqual(content, original)
        self.assertEqual([b["type"] for b in result], ["text", "image", "image", "text"])
        self.assertEqual(result[1]["image"], content[1]["image"])
        self.assertEqual(result[2], {"type": "image", "image": "https://example.org/a", "detail": "high"})
        self.assertEqual(normalize_content("plain"), "plain")
        self.assertEqual(normalize_content([]), [])
        self.assertEqual(normalize_content([{"type": "image_url", "image_url": "./a.png"}]),
                         [{"type": "image", "image": "./a.png"}])
        result[0]["text"] = "changed"
        self.assertEqual(content, original)

    def test_strict_sources_and_location_without_payload(self):
        invalid = [
            [{"type": "image", "url": "secret"}],
            [{"type": "image", "image_url": "secret"}],
            [{"type": "image_url", "image": "secret"}],
            [{"type": "image_url", "image_url": {"url": b"secret"}}],
            [{"type": "image_url", "image_url": {"path": "secret"}}],
            [{"type": "image", "image": "a", "image_url": "secret"}],
            [{"type": "image", "image": {"bytes": "secret"}}],
            [{"type": "image", "image": {"path": 12}}],
            [{"type": "image", "image": ""}],
            [{"type": "image", "image": b""}],
            [{"type": "image", "image": 12}],
            [{"type": "text", "text": 12}],
            [{"type": "text", "text": "a", "image": "secret"}],
            [{"type": ["image"]}],
            ["secret"],
            [{"type": "audio", "data": "secret"}],
        ]
        for content in invalid:
            with self.subTest(content=content):
                with self.assertRaises((TypeError, ValueError)) as caught:
                    normalize_content(content, location="Dataset row 7.messages[2].content")
                self.assertIn("Dataset row 7.messages[2].content[0]", str(caught.exception))
                self.assertNotIn("secret", str(caught.exception))

    def test_openai_protocol_adapters_converge_and_reject_local_paths(self):
        url = "https://example.org/image.png"
        chat = [{"type": "text", "text": "Q"}, {"type": "image_url", "image_url": {"url": url}}]
        responses = [{"type": "input_text", "text": "Q"}, {"type": "input_image", "image_url": url}]
        self.assertEqual(normalize_openai_chat_content(chat), normalize_openai_responses_content(responses))
        for local in ("/etc/passwd", "./a.png", "file:///etc/passwd"):
            with self.subTest(local=local):
                with self.assertRaisesRegex(ValueError, "HTTP"):
                    normalize_openai_chat_content([{"type": "image_url", "image_url": local}])
                with self.assertRaisesRegex(ValueError, "HTTP"):
                    normalize_openai_responses_content([{"type": "input_image", "image_url": local}])
        for adapter in (normalize_openai_chat_content, normalize_openai_responses_content):
            with self.assertRaises(ValueError):
                adapter([{"type": "image", "image": url}])
        with self.assertRaisesRegex(ValueError, "file_id"):
            normalize_openai_responses_content([{"type": "input_image", "image_url": url, "file_id": "x"}])

    def test_paths_are_explicit_and_source_rows_are_unchanged(self):
        row = {"messages": [{"from": "observation", "tool_call_id": "call_1", "value": [
            {"type": "image", "image": {"path": "a.png", "bytes": None}},
            {"type": "text", "text": "Q"},
        ]}], "answer": {"value": "original"}}
        original = copy.deepcopy(row)
        with tempfile.TemporaryDirectory() as directory:
            resolved = resolve_image_paths(row, base_dir=directory)
            message = resolved["messages"][0]
            self.assertEqual(message["role"], "tool")
            self.assertEqual(message["tool_call_id"], "call_1")
            self.assertEqual(message["content"][0]["image"]["path"], str(Path(directory) / "a.png"))
        self.assertEqual(row, original)
        for base in (None, "relative"):
            with self.subTest(base=base), self.assertRaisesRegex(ValueError, "absolute base_dir"):
                resolve_image_paths(row, base_dir=base)
        with self.assertRaisesRegex(ValueError, "scheme"):
            resolve_image("file:///etc/passwd")


@unittest.skipIf(Image is None, "Install triotune[vision] for image decoding tests.")
class ImageResolutionTests(unittest.TestCase):
    def test_all_compressed_sources_reuse_bytes_and_release_files(self):
        for format in ("PNG", "JPEG", "WEBP", "GIF"):
            with self.subTest(format=format), tempfile.TemporaryDirectory() as directory:
                data = image_bytes(format)
                suffix = ".jpg" if format == "JPEG" else "." + format.lower()
                path = Path(directory) / ("image" + suffix)
                path.write_bytes(data)
                mime = "image/" + ("jpeg" if format == "JPEG" else format.lower())
                sources = [
                    data, path, str(path), path.name,
                    {"path": str(path), "bytes": None},
                    {"path": "unused" + suffix, "bytes": data},
                    {"bytes": data},
                    f"data:{mime};base64," + base64.b64encode(data).decode(),
                ]
                with patch("PIL.Image.Image.save", side_effect=AssertionError("must not re-encode")):
                    for source in sources:
                        resolved = resolve_image(source, base_dir=directory)
                        self.assertEqual((resolved.data, resolved.format, resolved.width, resolved.height),
                                         (data, format, 8, 6))
                        self.assertNotIn(repr(data), repr(resolved))
                path.unlink()  # Also verify all opened handles are closed below.

    def test_pil_encodes_exact_submitted_bytes_without_closing_original(self):
        for mode in ("RGB", "RGBA", "CMYK"):
            with self.subTest(mode=mode), Image.new(mode, (5, 7)) as image:
                resolved = resolve_image(image)
                self.assertEqual((resolved.format, resolved.width, resolved.height), ("PNG", 5, 7))
                image.getpixel((0, 0))
                self.assertEqual(image.mode, mode)
                with Image.open(io.BytesIO(resolved.data)) as submitted:
                    submitted.load()
                    self.assertEqual(submitted.size, image.size)
                with self.assertRaisesRegex(ValueError, "max_bytes=1"):
                    resolve_image(image, limits=ImageLimits(max_bytes=1))
        with io.BytesIO(image_bytes()) as buffer, Image.open(buffer) as image:
            resolve_image(image)
            self.assertFalse(buffer.closed)

    def test_formats_corruption_truncation_and_declarations(self):
        data = image_bytes()
        with tempfile.TemporaryDirectory() as directory:
            disguised = Path(directory) / "fake.jpg"
            disguised.write_bytes(data)
            for source in (disguised, {"bytes": data, "path": "fake.jpeg"},
                           "data:image/jpeg;base64," + base64.b64encode(data).decode()):
                with self.subTest(source_type=type(source).__name__), self.assertRaisesRegex(ValueError, "does not match"):
                    resolve_image(source)
        for source in (b"not an image", data[:30], data[:-20], image_bytes("JPEG")[:-20],
                       "data:image/png;base64,!!!!", "data:image/png;base64,AA==\n", "data:text/plain;base64,AA=="):
            with self.subTest(source_type=type(source).__name__), self.assertRaises(ValueError):
                resolve_image(source)
        with self.assertRaisesRegex(ValueError, "format.*JPEG"):
            resolve_image(data, limits=ImageLimits(formats=("JPEG",)))

    def test_complete_containers_and_all_animation_frames_are_checked(self):
        for format in ("PNG", "JPEG", "WEBP", "GIF"):
            data = image_bytes(format)
            with self.subTest(format=format), self.assertRaises(ValueError):
                resolve_image(data[:-1])
        with Image.new("RGB", (8, 6), "red") as first, Image.new("RGB", (8, 6), "blue") as second:
            with io.BytesIO() as buffer:
                first.save(buffer, format="GIF", save_all=True, append_images=[second])
                animation = buffer.getvalue()
        self.assertEqual(resolve_image(animation).data, animation)
        with self.assertRaisesRegex(ValueError, "frames exceed max_pixels=48"):
            resolve_image(animation, limits=ImageLimits(max_pixels=48))
        with self.assertRaises(ValueError):
            resolve_image(animation[:-15] + b";")

    def test_byte_pixel_limits_and_boundary(self):
        data = image_bytes()
        limits = ImageLimits(max_bytes=len(data), max_pixels=48)
        self.assertEqual(resolve_image(data, limits=limits).data, data)
        for source in (data, "data:image/png;base64," + base64.b64encode(data).decode()):
            with self.subTest(source_type=type(source).__name__):
                with self.assertRaisesRegex(ValueError, "max_bytes"):
                    resolve_image(source, limits=replace(limits, max_bytes=len(data) - 1))
                with patch("PIL.Image.Image.load", side_effect=AssertionError("must check dimensions first")):
                    with self.assertRaisesRegex(ValueError, "max_pixels=47"):
                        resolve_image(source, limits=replace(limits, max_pixels=47))
        with Image.new("RGB", (8, 6)) as image, patch.object(image, "copy", side_effect=AssertionError("pixel check first")):
            with self.assertRaisesRegex(ValueError, "max_pixels=47"):
                resolve_image(image, limits=replace(limits, max_pixels=47))
        huge = "data:image/png;base64," + "A" * 1000
        with patch("base64.b64decode", side_effect=AssertionError("length check first")):
            with self.assertRaisesRegex(ValueError, "encoded length.*max_bytes=1"):
                resolve_image(huge, limits=ImageLimits(max_bytes=1))
        with patch("PIL.Image.MAX_IMAGE_PIXELS", 10):
            with self.assertRaisesRegex(ValueError, "Pillow safety.*max_pixels"):
                resolve_image(data)

    def test_file_reads_only_limit_plus_one_and_closes_on_error(self):
        handle = io.BytesIO(image_bytes())
        with patch("pathlib.Path.open", return_value=handle), patch.object(handle, "read", wraps=handle.read) as read:
            with self.assertRaisesRegex(ValueError, "max_bytes=5"):
                resolve_image("/fake.png", limits=ImageLimits(max_bytes=5))
            read.assert_called_once_with(6)
        self.assertTrue(handle.closed)
        handle = io.BytesIO(b"corrupt")
        with patch("pathlib.Path.open", return_value=handle):
            with self.assertRaisesRegex(ValueError, "corrupt"):
                resolve_image("/fake.png")
        self.assertTrue(handle.closed)

    def test_errors_include_context_without_source_secrets(self):
        location = "Dataset row 3.messages[2].content[1]"
        sources = [b"secret", "data:image/png;base64,c2VjcmV0", "/secret/missing.png",
                   "https://user:secret@example.org/a?token=secret"]
        for source in sources:
            with self.subTest(source_type=type(source).__name__), self.assertRaises(ValueError) as caught:
                resolve_image(source, location=location)
            self.assertIn(location, str(caught.exception))
            self.assertNotIn("secret", str(caught.exception))

    def test_limit_validation(self):
        for kwargs in ({"max_bytes": 0}, {"max_bytes": True}, {"max_pixels": -1}, {"timeout": 0},
                       {"timeout": float("nan")}, {"formats": ()}, {"formats": ("SVG",)}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ImageLimits(**kwargs)


class _Stream(httpx.SyncByteStream):
    def __init__(self, chunks=(), error=None):
        self.chunks = chunks
        self.error = error
        self.closed = False
        self.visited = 0

    def __iter__(self):
        for chunk in self.chunks:
            self.visited += 1
            yield chunk
        if self.error:
            raise self.error

    def close(self):
        self.closed = True


@unittest.skipIf(Image is None, "Install triotune[vision] for image decoding tests.")
class ImageDownloadTests(unittest.TestCase):
    def download(self, stream, *, headers=None, limits=None, status=200):
        client = httpx.Client(transport=httpx.MockTransport(
            lambda request: httpx.Response(status, headers=headers, stream=stream)
        ))
        try:
            with patch("httpx.Client", return_value=client) as factory:
                result = resolve_image("https://user:secret@example.org/a?token=secret",
                                       allow_remote=True, limits=limits)
                factory.assert_called_once_with(timeout=(limits or ImageLimits()).timeout, follow_redirects=True)
                return result
        finally:
            self.assertTrue(stream.closed)
            self.assertTrue(client.is_closed)

    def test_remote_is_explicit_and_returns_original_bytes(self):
        with patch("httpx.Client", side_effect=AssertionError("remote access must be explicit")):
            with self.assertRaisesRegex(ValueError, "allow_remote=True"):
                resolve_image("https://example.org/a")
        data = image_bytes()
        for content_type in ("image/png", "application/octet-stream", ""):
            stream = _Stream([data[:10], data[10:]])
            result = self.download(stream, headers={"content-type": content_type})
            self.assertEqual(result.data, data)

    def test_stream_size_limit_stops_early_without_content_length(self):
        stream = _Stream([b"a" * 9, b"b" * 9, b"never read"])
        with self.assertRaisesRegex(ValueError, "max_bytes=8"):
            self.download(stream, limits=ImageLimits(max_bytes=8))
        self.assertEqual(stream.visited, 1)
        stream = _Stream([b"never read"])
        with self.assertRaisesRegex(ValueError, "max_bytes=8"):
            self.download(stream, limits=ImageLimits(max_bytes=8), headers={"content-length": "100"})
        self.assertEqual(stream.visited, 0)

    def test_bad_mime_corrupt_status_timeout_and_cancellation_close_responses(self):
        cases = [
            (_Stream([image_bytes()]), {"content-type": "image/jpeg"}, 200, ValueError, "does not match"),
            (_Stream([b"corrupt"]), {}, 200, ValueError, "corrupt"),
            (_Stream(), {"content-type": "text/html"}, 200, ValueError, "Content-Type"),
            (_Stream(), {"content-length": "invalid"}, 200, ValueError, "Content-Length"),
            (_Stream(), {}, 404, ValueError, "download failed"),
            (_Stream(error=httpx.ReadTimeout("secret")), {}, 200, ValueError, "timeout=0.2s"),
            (_Stream(error=asyncio.CancelledError()), {}, 200, asyncio.CancelledError, ""),
        ]
        for stream, headers, status, exception, message in cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex(exception, message) as caught:
                    self.download(stream, headers=headers, status=status, limits=ImageLimits(timeout=0.2))
                self.assertNotIn("secret", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
