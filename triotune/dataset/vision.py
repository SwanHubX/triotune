"""Use the model's native processor to replace image token spans with real bytes."""

from __future__ import annotations

import io
from collections.abc import Mapping
from contextlib import ExitStack
from dataclasses import dataclass, field
from typing import Any

from ..api.cli_args import MediaConfig
from .images import ImageLimits, normalize_messages, resolve_image
from .model_input import PreparedInput


@dataclass(slots=True)
class MediaContext:
    """Per-trainer/prepare context; no global processors or decoded-image cache."""

    config: MediaConfig = field(default_factory=MediaConfig)
    processor: Any = field(default=None, repr=False)
    model_id: str | None = None
    trust_remote_code: bool | None = None
    limits: ImageLimits = field(default_factory=ImageLimits)
    processor_model_id: str | None = None

    def get_processor(self, tokenizer):
        if self.config.enabled is False:
            raise ValueError("Image content is disabled by media.enabled=False (CLI: data.media.enabled).")
        if self.processor is None:
            model_id = (
                self.config.processor_model_id
                or self.processor_model_id
                or getattr(tokenizer, "name_or_path", None)
            )
            if not isinstance(model_id, str) or not model_id.strip():
                deployment = f" for PyTRIO deployment {self.model_id!r}" if self.model_id else ""
                raise ValueError(
                    "Image preparation needs data.media.processor_model_id or a tokenizer "
                    f"with a native name_or_path{deployment}; deployment IDs are not assumed to be asset IDs."
                )
            options = {"local_files_only": True, "tokenizer": tokenizer}
            if self.trust_remote_code is not None:
                options["trust_remote_code"] = self.trust_remote_code
            from transformers import AutoProcessor

            try:
                self.processor = AutoProcessor.from_pretrained(model_id.strip(), **options)
            except Exception:
                raise ValueError(
                    f"No native processor for resource {model_id.strip()!r} in the local cache; "
                    "prepare a Transformers-compatible mapped asset or inject a processor "
                    "loaded by the model's native backend. Set data.media.processor_model_id "
                    "when a separate Transformers-compatible resource is available."
                ) from None
        if not callable(getattr(self.processor, "apply_chat_template", None)):
            raise TypeError("The image processor must implement native apply_chat_template().")
        return self.processor


def media_context(media=None, *, processor=None, tokenizer=None) -> MediaContext:
    if isinstance(media, MediaContext):
        if processor is not None and processor is not media.processor:
            raise ValueError("Supply the processor in MediaContext or as an argument, not both.")
        return media
    config = media if isinstance(media, MediaConfig) else MediaConfig(**dict(media or {}))
    # Explicitly supplied bases may be relative; resolve once when creating the
    # preparation context. Missing bases never fall back to the working directory.
    return MediaContext(config.resolved(), processor=processor)


def has_images(messages) -> bool:
    return isinstance(messages, (list, tuple)) and any(
        isinstance(message, Mapping) and isinstance(message.get("content", message.get("value")), (list, tuple))
        and any(isinstance(block, Mapping) and block.get("type") in {"image", "image_url"}
                for block in message.get("content", message.get("value")))
        for message in messages
    )


def row_has_images(row) -> bool:
    """Inspect supported row fields without opening sources or consuming rows."""
    if not isinstance(row, Mapping):
        return False
    if any(has_images(row.get(key)) for key in (
        "messages", "prompt", "completion", "chosen", "rejected",
    )):
        return True
    value = row.get("model_input")
    if isinstance(value, PreparedInput):
        value = value.model_input
    return any(getattr(chunk, "type", None) == "image"
               for chunk in getattr(value, "chunks", ()))


def _flat(value, name):
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)) and len(value) == 1 and isinstance(value[0], (list, tuple)):
        value = value[0]
    if not isinstance(value, (list, tuple)) or any(type(item) is not int or item < 0 for item in value):
        raise ValueError(f"Native processor must return a flat nonnegative {name} sequence.")
    return list(value)


def _image_spans(tokens, image_id, image_count, native_counts, *, location):
    """Map native image markers to source images, including adjacent images.

    A flattened token stream can merge adjacent images into one marker run.
    The native per-image estimator makes an expanded run splittable; a stream
    with one marker per image can also be split by the known image order.
    Without an estimator, only distinct marker runs can establish multi-image
    boundaries when the processor expands each image to multiple markers.
    """
    runs, index = [], 0
    while index < len(tokens):
        if tokens[index] != image_id:
            index += 1
            continue
        end = index + 1
        while end < len(tokens) and tokens[end] == image_id:
            end += 1
        runs.append((index, end))
        index = end

    marker_count = sum(end - start for start, end in runs)
    if native_counts is not None:
        if marker_count == image_count:
            lengths = [1] * image_count
        elif marker_count == sum(native_counts):
            lengths = native_counts
        else:
            raise ValueError(
                f"{location}: native image marker count {marker_count} does not match "
                f"{image_count} images or their estimated expanded length."
            )
        marker_positions = [index for start, end in runs for index in range(start, end)]
        spans, cursor = [], 0
        for length in lengths:
            positions = marker_positions[cursor:cursor + length]
            if len(positions) != length or any(
                right != left + 1 for left, right in zip(positions, positions[1:])
            ):
                raise ValueError(
                    f"{location}: expanded image span disagrees with native per-image token lengths."
                )
            spans.append((positions[0], positions[-1] + 1))
            cursor += length
        return spans

    if len(runs) == image_count:
        return runs
    if marker_count == image_count:
        return [(index, index + 1) for index in range(len(tokens)) if tokens[index] == image_id]
    raise ValueError(
        f"{location}: native image marker count {marker_count} does not match "
        f"{image_count} images; adjacent expanded markers need native per-image token counts."
    )


def render_images(
    messages, tokenizer, *, media, processor=None, location="Dataset row 0.messages",
    add_generation_prompt=True, assistant_mask=False, chat_template_kwargs=None,
    message_locations=None, segment_template=None,
) -> tuple[PreparedInput, list[int] | None]:
    """The native expanded token sequence determines image positions and lengths.

    Image placeholder runs must be unambiguous and correspond one-to-one with
    input images. Single-placeholder processors need native per-image token
    counts; these are never guessed from model names or supplied by users.
    """
    def flat(value, name):
        try:
            return _flat(value, name)
        except ValueError as error:
            raise ValueError(f"{location}: {error}") from None

    context = media_context(media, processor=processor, tokenizer=tokenizer)
    try:
        native = context.get_processor(tokenizer)
    except (ValueError, TypeError, ImportError) as error:
        # Custom exceptions may require more than a message in __init__.
        # Keep the original instance, diagnostic attributes and traceback.
        message = f"{location}: {error}"
        error.args = (message, *error.args[1:])
        if isinstance(error, ImportError):
            error.msg = message
        raise
    from PIL import Image
    from pytrio.types import EncodedTextChunk, ImageChunk, ModelInput

    if getattr(native, "tokenizer", tokenizer) is not tokenizer:
        raise ValueError(f"{location}: processor and prepare must use the same tokenizer instance.")
    if segment_template is not None and (
        getattr(segment_template, "tokenizer", None) is not tokenizer
        or not callable(getattr(segment_template, "encode_with_mask", None))
    ):
        raise ValueError(f"{location}: native segment template must share the processor tokenizer and provide encode_with_mask().")
    messages = normalize_messages(messages, location=location)
    options = dict(chat_template_kwargs or {})
    reserved = {"tokenize", "return_dict", "add_generation_prompt", "return_assistant_tokens_mask",
                "padding", "truncation", "max_length", "return_tensors"}.intersection(options)
    if reserved:
        raise ValueError(f"{location}: chat_template_kwargs cannot override {', '.join(sorted(reserved))}.")
    token_string = getattr(native, "image_token", None) or getattr(tokenizer, "image_token", None)
    if not isinstance(token_string, str) or not token_string:
        raise ValueError(f"{location}: native processor must expose its reserved image_token.")
    marker = flat(tokenizer.encode(token_string, add_special_tokens=False), "image token IDs")
    if len(marker) != 1 or marker[0] == getattr(tokenizer, "unk_token_id", None):
        raise ValueError(f"{location}: native image marker must map to one reserved token.")
    image_id = marker[0]
    native_mask_template = getattr(native, "chat_template", None)
    use_segment_mask = assistant_mask and segment_template is not None
    use_tokenizer_mask = assistant_mask and not use_segment_mask and native_mask_template is not None and callable(
        getattr(tokenizer, "apply_chat_template", None)
    )
    mask_output = None
    images, display, sizes = [], [], []
    # Every PIL image comes from the exact validated bytes used by ImageChunk.
    with ExitStack() as stack:
        for mi, message in enumerate(messages):
            message_at = message_locations[mi] if message_locations is not None else f"{location}[{mi}]"
            content = message["content"]
            if isinstance(content, str):
                if token_string in content:
                    raise ValueError(f"{message_at}.content: text contains the reserved image marker.")
                display.append(content)
                continue
            for bi, block in enumerate(content):
                at = f"{message_at}.content[{bi}]"
                if block["type"] == "text":
                    if token_string in block["text"]:
                        raise ValueError(f"{at}: text contains the reserved image marker.")
                    display.append(block["text"])
                    continue
                resolved = resolve_image(
                    block["image"], base_dir=context.config.base_dir,
                    allow_remote=context.config.allow_remote, limits=context.limits, location=at,
                )
                if resolved.format not in {"PNG", "JPEG"}:
                    raise ValueError(f"{at}: PyTRIO ImageChunk accepts PNG/JPEG; got {resolved.format}.")
                images.append(resolved)
                sizes.append((resolved.height, resolved.width))
                buffer = stack.enter_context(io.BytesIO(resolved.data))
                image = Image.open(buffer)
                stack.callback(image.close)
                image.load()
                block["image"] = image
        try:
            output = native.apply_chat_template(
                messages, tokenize=True, return_dict=True,
                add_generation_prompt=add_generation_prompt,
                **({"return_assistant_tokens_mask": True}
                   if assistant_mask and not use_segment_mask and not use_tokenizer_mask else {}), **options,
            )
            if use_segment_mask:
                mask_output = segment_template.encode_with_mask(
                    messages, add_generation_prompt=add_generation_prompt, **options,
                )
            elif use_tokenizer_mask:
                # Some processors expand image placeholders before assigning
                # character offsets, shifting the template's generation spans.
                # Get the native template mask before expansion, then align its
                # text pieces exactly with the processor result below.
                mask_output = tokenizer.apply_chat_template(
                    messages, chat_template=native_mask_template, tokenize=True,
                    return_dict=True, return_assistant_tokens_mask=True,
                    add_generation_prompt=add_generation_prompt, **options,
                )
        except Exception:
            raise ValueError(f"{location}: native processor failed to prepare image/text content.") from None
    if not isinstance(output, dict) and not hasattr(output, "keys"):
        raise TypeError(f"{location}: native processor must return input_ids and optional assistant_masks.")
    tokens = flat(output.get("input_ids"), "input_ids")
    mask = None
    if assistant_mask:
        source = mask_output if mask_output is not None else output
        mask_tokens = flat(source.get("input_ids"), "mask input_ids")
        mask = flat(source.get("assistant_masks", source.get("assistant_mask")), "assistant_masks")
        if len(mask) != len(mask_tokens) or any(bit not in (0, 1) for bit in mask) or not any(mask):
            raise ValueError(f"{location}: native template must return a nonempty aligned assistant mask.")
    estimator = getattr(native, "_get_num_multimodal_tokens", None)
    native_counts = None
    if callable(estimator):
        try:
            estimated = estimator(image_sizes=sizes)
            native_counts = estimated.get("num_image_tokens") if hasattr(estimated, "get") else estimated.num_image_tokens
            native_counts = flat(native_counts, "num_image_tokens")
        except Exception:
            raise ValueError(f"{location}: native processor failed to determine image token lengths.") from None
        if len(native_counts) != len(images) or any(count <= 0 for count in native_counts):
            raise ValueError(f"{location}: native processor returned invalid image token lengths.")
    runs = _image_spans(tokens, image_id, len(images), native_counts, location=location)
    counts = native_counts or [end - start for start, end in runs]
    processor_expanded = (
        segment_template is not None
        and getattr(segment_template, "processor_expands_image_tokens", False)
        and any(key.startswith("pixel_values") or key.endswith("_grid_thw") for key in output)
    )
    if any(count <= 1 for count in counts) and not callable(estimator) and not processor_expanded:
        raise ValueError(f"{location}: a single image placeholder needs native per-image token counts.")
    mask_runs = runs
    if mask_output is not None:
        try:
            mask_runs = _image_spans(
                mask_tokens, image_id, len(images), native_counts, location=location,
            )
        except ValueError:
            raise ValueError(f"{location}: native template mask has different image markers from the processor.") from None
        if len(mask_runs) != len(runs):
            raise ValueError(f"{location}: native template mask has different image markers from the processor.")
    chunks, expanded_mask, last, mask_last = [], ([] if mask is not None else None), 0, 0
    for image, (start, end), count, (mask_start, mask_end) in zip(images, runs, counts, mask_runs):
        chunks.append(EncodedTextChunk(tokens=tokens[last:start]))
        chunks.append(ImageChunk(data=image.data, format=image.format.lower(), expected_tokens=count))
        if mask is not None:
            if mask_output is not None and tokens[last:start] != mask_tokens[mask_last:mask_start]:
                raise ValueError(f"{location}: native template mask and processor text tokens disagree.")
            expanded_mask.extend(mask[mask_last:mask_start])
            expanded_mask.extend([0] * count)
        last, mask_last = end, mask_end
    chunks.append(EncodedTextChunk(tokens=tokens[last:]))
    if mask is not None:
        if mask_output is not None and tokens[last:] != mask_tokens[mask_last:]:
            raise ValueError(f"{location}: native template mask and processor text suffix disagree.")
        expanded_mask.extend(mask[mask_last:])
    return PreparedInput(ModelInput(chunks=chunks), "\n".join(display)), expanded_mask
