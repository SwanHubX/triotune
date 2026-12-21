"""Exact mixed image/text inputs, independent of algorithm-specific labels."""

from __future__ import annotations

from dataclasses import dataclass, field
from numbers import Integral
from typing import Any


@dataclass(frozen=True, slots=True)
class PreparedInput:
    """Keep real SDK image chunks; expanded image positions are never token IDs."""

    model_input: Any = field(repr=False)
    text: str = ""

    def __post_init__(self):
        for chunk in self.model_input.chunks:
            if chunk.type == "image":
                if type(chunk.expected_tokens) is not int or chunk.expected_tokens <= 0:
                    raise ValueError("Image chunks require a positive processor-derived token count.")
            elif chunk.type != "encoded_text" or any(
                isinstance(token, bool) or not isinstance(token, Integral) or token < 0
                for token in chunk.tokens
            ):
                raise ValueError("Prepared input requires valid encoded text or image chunks.")

    @property
    def length(self) -> int:
        return sum(
            chunk.expected_tokens if chunk.type == "image" else len(chunk.tokens)
            for chunk in self.model_input.chunks
        )

    def __len__(self) -> int:
        return self.length

    @property
    def image_spans(self) -> tuple[tuple[int, int], ...]:
        offset, spans = 0, []
        for chunk in self.model_input.chunks:
            length = chunk.expected_tokens if chunk.type == "image" else len(chunk.tokens)
            if chunk.type == "image":
                spans.append((offset, offset + length))
            offset += length
        return tuple(spans)

    def text_tokens(self) -> list[int]:
        if self.image_spans:
            raise ValueError("Image inputs cannot be converted to text token IDs without losing images.")
        return self.model_input.to_ints()

    def append_text(self, tokens: list[int]) -> PreparedInput:
        from pytrio.types import EncodedTextChunk, ModelInput

        return PreparedInput(
            ModelInput(chunks=[*self.model_input.chunks, EncodedTextChunk(tokens=list(tokens))]),
            self.text,
        )

    @classmethod
    def from_tokens(cls, tokens: list[int], *, text: str = "") -> PreparedInput:
        """Wrap a text-only token sequence in the SDK input contract."""
        from pytrio.types import EncodedTextChunk, ModelInput

        return cls(ModelInput(chunks=[EncodedTextChunk(tokens=list(tokens))]), text)

    def prefix(self, length: int) -> PreparedInput:
        """Slice on token boundaries, refusing to split or partially drop an image."""
        from pytrio.types import EncodedTextChunk, ModelInput

        if type(length) is not int or not 0 <= length <= self.length:
            raise ValueError("Input prefix length is outside the prepared sequence.")
        chunks, remaining = [], length
        for chunk in self.model_input.chunks:
            if remaining == 0:
                break
            size = chunk.expected_tokens if chunk.type == "image" else len(chunk.tokens)
            if size <= remaining:
                chunks.append(chunk)
            elif chunk.type == "image":
                raise ValueError("Sequence truncation would split an image span; increase max_length.")
            else:
                chunks.append(EncodedTextChunk(tokens=chunk.tokens[:remaining]))
            remaining -= min(size, remaining)
        return PreparedInput(ModelInput(chunks=chunks), self.text)

    def labels(self) -> list[int]:
        """Full-sequence label candidates: image targets always use ignore_index."""
        result = []
        for chunk in self.model_input.chunks:
            result.extend([-100] * chunk.expected_tokens if chunk.type == "image" else chunk.tokens)
        return result

    def starts_with(self, other: PreparedInput) -> bool:
        if len(self) < len(other):
            return False
        try:
            prefix = self.prefix(len(other))
        except ValueError:
            return False
        # Adjacent text chunks can be merged by templates, so compare their
        # tokens independently of chunk boundaries while keeping images exact.
        def pieces(value):
            result, pending = [], []
            for chunk in value.model_input.chunks:
                if chunk.type == "encoded_text":
                    pending.extend(chunk.tokens)
                else:
                    result.extend((tuple(pending), chunk))
                    pending = []
            result.append(tuple(pending))
            return result
        return pieces(prefix) == pieces(other)

    def to_payload(self) -> dict:
        """Explicit persistence only; callers must not log this image payload."""
        return self.model_input.model_dump(mode="json")

    @classmethod
    def from_payload(cls, payload: dict) -> PreparedInput:
        from pytrio import ModelInput

        return cls(ModelInput.model_validate(payload))
