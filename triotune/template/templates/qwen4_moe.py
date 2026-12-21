"""Share native Qwen4 segment serialization across SFT and generation.

The tokenizer's Python encoder owns Qwen4 formatting, thinking controls and
tool-message serialization. This adapter consumes its structural segments;
it never searches rendered text or re-encodes a flattened conversation.
Tool-call parsing remains the agent runtime's responsibility.
"""

from __future__ import annotations

import copy
import inspect
from collections.abc import Mapping, Sequence
from numbers import Integral
from typing import Any


class Qwen4MoeTemplate:
    """Render text conversations and optionally return aligned assistant masks.

    Requires a native tokenizer exposing tokenize_segment() and an accompanying
    Qwen4ChatEncoder in its loaded module. No fallback to ordinary encode() is
    safe: literal control-looking text must remain data, and adjacent native
    segments must retain their original BPE boundaries.
    """

    name = "qwen4_moe"
    # The matching Qwen4 VL processor returns input_ids after expanding each
    # image pad from its native image grid. A one-pad image is therefore a
    # known final token count, not an unresolved placeholder.
    processor_expands_image_tokens = True

    def __init__(self, tokenizer: Any) -> None:
        module = inspect.getmodule(type(tokenizer))
        encoder_type = getattr(module, "Qwen4ChatEncoder", None)
        if not callable(getattr(tokenizer, "tokenize_segment", None)) or not callable(encoder_type):
            raise TypeError(
                "qwen4_moe requires the native Qwen4 tokenizer with "
                "tokenize_segment() and Qwen4ChatEncoder."
            )
        self.tokenizer = tokenizer
        self._encoder = encoder_type(tokenizer)

    # ------------------------------------------------------------------
    # Message normalization: validate text inputs without mutating history
    # ------------------------------------------------------------------

    @staticmethod
    def _messages(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        if not isinstance(messages, (list, tuple)) or not messages:
            raise ValueError("qwen4_moe requires a non-empty message sequence.")
        normalized = []
        for message in messages:
            if not isinstance(message, Mapping):
                raise TypeError("Qwen4 messages must be mappings.")
            if message.get("role") not in {"system", "developer", "user", "assistant", "tool"}:
                raise ValueError(f"Unsupported Qwen4 message role: {message.get('role')!r}.")
            content = message.get("content")
            if content is not None and not isinstance(content, str):
                if not isinstance(content, (list, tuple)) or any(
                    not isinstance(part, Mapping)
                    or part.get("type") not in {"text", "image", "image_url"}
                    or (part.get("type") == "text" and not isinstance(part.get("text"), str))
                    or (part.get("type") == "image" and not any(
                        key in part for key in ("image", "url", "path", "base64")
                    ))
                    or (part.get("type") == "image_url" and not any(
                        key in part for key in ("image_url", "url")
                    ))
                    for part in content
                ):
                    raise TypeError("qwen4_moe supports ordered text and image message content.")
            normalized.append(copy.deepcopy(dict(message)))
        return normalized

    # ------------------------------------------------------------------
    # Qwen4 formatting and generation prefixes: one native segment source
    # ------------------------------------------------------------------

    def _segments(self, messages, *, add_generation_prompt, **kwargs):
        # encode() rejects unsupported options rather than silently ignoring
        # masking, padding or truncation controls owned by the calling pipeline.
        return self._encoder.encode(
            self._messages(messages), add_generation_prompt=add_generation_prompt, **kwargs
        )

    def _tokens(self, segment) -> list[int]:
        tokens = list(self.tokenizer.tokenize_segment(
            segment.text, allow_special=segment.allow_special,
        )) if segment.text else []
        if any(isinstance(token, bool) or not isinstance(token, Integral) or token < 0 for token in tokens):
            raise ValueError("Qwen4 segment token IDs must be nonnegative integers.")
        return [int(token) for token in tokens]

    def render(
        self, messages, *, tokenize: bool = True, add_generation_prompt: bool = True, **kwargs,
    ) -> list[int] | str:
        """Render a prompt or full history without constructing supervision.

        The native encoder adds the assistant header and opening think token;
        thinking-off mode also prefills the closing think token. These exact
        pieces are shared with full-conversation SFT serialization.
        """
        segments = self._segments(messages, add_generation_prompt=add_generation_prompt, **kwargs)
        if not tokenize:
            return "".join(segment.text for segment in segments)
        return [token for segment in segments for token in self._tokens(segment)]

    # ------------------------------------------------------------------
    # Token/mask alignment: expand native supervision at segment boundaries
    # ------------------------------------------------------------------

    def encode_with_mask(
        self, messages, *, add_generation_prompt: bool = False, **kwargs,
    ) -> dict[str, list[int]]:
        """Return input_ids and an equally long assistant_mask, without labels.

        Native trainable segments cover assistant reasoning, answers, tool
        calls and the message terminator. System/user/tool replies, role
        headers, separators and prefilled think tags have zero mask. The
        closing think tag is supervised unless it was prefilled in off mode.
        A generation prefix is always masked, even after an assistant turn.
        """
        tokens: list[int] = []
        mask: list[int] = []
        for segment in self._segments(messages, add_generation_prompt=add_generation_prompt, **kwargs):
            piece = self._tokens(segment)
            if type(segment.trainable) is not bool:
                raise TypeError("Qwen4 encoder segments must declare boolean trainable flags.")
            tokens.extend(piece)
            mask.extend([int(segment.trainable)] * len(piece))
        return {"input_ids": tokens, "assistant_mask": mask}
