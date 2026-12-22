"""Convert raw rows into prompt, supervised, or preference example contracts.

Each prepare_* function processes one mapping. prompt.py supplies shared text
and chat rendering; examples.py validates the resulting token structures.
prepare_rows additionally loads a source through load.py and collects all
results. None of these functions schedules batches or creates SDK Datums.

Length policies are format-specific: prompts and preference pairs reject
overlong inputs; SFT truncates input_ids and labels together from the right.
"""

from __future__ import annotations

from collections.abc import Mapping
from numbers import Integral
from typing import Any

from .examples import (
    IGNORE_INDEX, PreferenceExample, PromptExample, SupervisedExample,
    ImagePromptExample, ImageSupervisedExample, ImagePreferenceExample,
    get_prepared_input, _labels,
)
from .images import resolve_image_paths
from .vision import has_images, media_context, render_images
from .load import load_rows
from .prompt import _token_list, render_prompt
from .model_input import PreparedInput
from .processor_resolver import ProcessorResolver

# ------------------------------------------------------------------
# Shared row, mask, sequence-length, and EOS validation
# ------------------------------------------------------------------


def _row(row: Any, *, index: int | None = None) -> Mapping[str, Any]:
    """Require a mapping and include the optional zero-based row index in errors."""

    if isinstance(row, Mapping):
        return row
    location = "Dataset row" if index is None else f"Dataset row {index}"
    raise TypeError(f"{location} must be a mapping.")


def _prepare_row(row, *, media=None, processor=None, row_index=None, resolver=None, tokenizer=None):
    location = getattr(row, "location", f"Dataset row {0 if row_index is None else row_index}")
    if resolver is not None:
        if media is not None or processor is not None:
            raise ValueError("Supply media/processor on ProcessorResolver, not again on prepare.")
        row, context = resolver.prepare_row(_row(row, index=row_index), tokenizer=tokenizer, location=location)
        return row, context, location
    context = media_context(media, processor=processor)
    row = resolve_image_paths(_row(row, index=row_index), base_dir=context.config.base_dir, location=location)
    return row, context, location



def _submitted_messages(messages, prepared):
    """Reuse validated bytes for another native render without fetching URLs again."""
    images = iter(chunk for chunk in prepared.model_input.chunks if chunk.type == "image")
    result = []
    for message in messages:
        message = dict(message)
        if isinstance(message["content"], list):
            content = []
            for block in message["content"]:
                block = dict(block)
                if block["type"] == "image":
                    block["image"] = next(images).data
                content.append(block)
            message["content"] = content
        result.append(message)
    return result

def _binary_mask(value: Any, *, length: int, field: str) -> list[int]:
    """Require exactly one 0/1 value per token, preserving positional alignment."""

    if hasattr(value, "tolist"):
        value = value.tolist()
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise ValueError(f"{field} must contain one 0/1 value per input token.")
    if any(not isinstance(bit, Integral) or int(bit) not in (0, 1) for bit in value):
        raise ValueError(f"{field} must contain only 0 and 1 values.")
    return [int(bit) for bit in value]


def _max_length(value: int | None) -> int | None:
    """Normalize an optional sequence limit, allowing at least one causal target."""

    if value is not None and (
        isinstance(value, bool) or not isinstance(value, Integral) or value < 2
    ):
        raise ValueError("max_length must be an integer of at least 2 or None.")
    return None if value is None else int(value)


def _length_summary(prepared) -> str:
    """Describe exact text and visual token contributions in a mixed input."""
    visual_tokens = sum(end - start for start, end in prepared.image_spans)
    text_tokens = len(prepared) - visual_tokens
    return (
        f"text tokens={text_tokens}, visual tokens={visual_tokens}, "
        f"total tokens={len(prepared)}"
    )


def _append_eos(tokens: list[int], tokenizer: Any, *, enabled: bool) -> None:
    """Append EOS in place when requested and not already present."""

    if not enabled:
        return
    eos = getattr(tokenizer, "eos_token_id", None)
    if not isinstance(eos, Integral) or isinstance(eos, bool) or eos < 0:
        raise ValueError("add_eos_token requires a nonnegative tokenizer.eos_token_id.")
    if tokens[-1] != eos:
        tokens.append(int(eos))


# ------------------------------------------------------------------
# Generation prompts: render the context and reserve completion space
# ------------------------------------------------------------------


def prepare_prompt(
    row: Mapping[str, Any],
    tokenizer: Any,
    *,
    prompt_key: str = "messages",
    add_generation_prompt: bool = True,
    chat_template_kwargs: Mapping[str, Any] | None = None,
    template: Any = None,
    max_length: int | None = None,
    min_completion_tokens: int = 0,
    row_index: int | None = None,
    media: Any = None,
    processor: Any = None,
    resolver: ProcessorResolver | None = None,
) -> PromptExample | ImagePromptExample:
    """Prepare a generation context as PromptExample(text, tokens).

    Args:
        row: Raw mapping with a prompt_key field; unrelated fields are untouched.
        tokenizer: Tokenizer used by render_prompt for this prompt's input form.
        prompt_key: Field containing text, token IDs, or ordered chat content.
        add_generation_prompt: Include the chat template's assistant prefix.
        chat_template_kwargs: Additional template-specific rendering options.
        template: Optional shared conversation template for generation rendering.
        max_length: Optional budget for prompt plus reserved completion tokens.
        min_completion_tokens: Space to reserve within that budget, commonly 1 for OPD.
        row_index: Source index for memory rows; file locations are carried automatically.
        media: MediaConfig/mapping or shared MediaContext for image inputs.
        processor: Native model processor sharing this tokenizer instance.
        resolver: Internal shared resolver, mutually exclusive with media/processor.

    The prompt is never truncated. Exceeding the budget raises an error so the
    trainer cannot silently change the context used for generation/scoring.
    """

    row, context, location = _prepare_row(
        row, media=media, processor=processor, row_index=row_index,
        resolver=resolver, tokenizer=tokenizer,
    )
    if not isinstance(prompt_key, str) or not prompt_key.strip():
        raise ValueError("prompt_key must be a non-empty string.")
    if prompt_key not in row:
        location = "Dataset row" if row_index is None else f"Dataset row {row_index}"
        raise KeyError(f"{location} needs {prompt_key!r}.")
    max_length = _max_length(max_length)
    if (
        isinstance(min_completion_tokens, bool)
        or not isinstance(min_completion_tokens, Integral)
        or min_completion_tokens < 0
    ):
        raise ValueError("min_completion_tokens must be a nonnegative integer.")

    rendered = render_prompt(
        row[prompt_key],
        tokenizer,
        add_generation_prompt=add_generation_prompt,
        chat_template_kwargs=chat_template_kwargs,
        template=template,
        media=context, location=f"{location}.{prompt_key}",
    )
    example = rendered
    prepared_input = example.input if isinstance(example, ImagePromptExample) else None
    prompt_length = len(prepared_input) if prepared_input is not None else len(example.input_ids)
    if max_length is not None and prompt_length + min_completion_tokens > max_length:
        suffix = (
            " and leaves no completion space"
            if min_completion_tokens
            else ""
        )
        detail = (
            f" ({_length_summary(prepared_input)})" if prepared_input is not None else ""
        )
        raise ValueError(
            f"{location}.{prompt_key} exceeds max_length={max_length}{suffix}{detail}."
        )
    return example


# ------------------------------------------------------------------
# Preference pairs: share one prompt and keep responses separate
# ------------------------------------------------------------------


def _completion_tokens(
    value: Any,
    prompt: Any,
    prompt_tokens: list[int],
    tokenizer: Any,
    chat_template_kwargs: Mapping[str, Any] | None,
) -> list[int]:
    """Return completion-only tokens from text, token IDs, or chat responses.

    For chat responses, render prompt + response together and remove the exact
    prompt-token prefix. Reject templates that rewrite the prefix, since a
    guessed boundary would associate loss with the wrong tokens.
    """

    if isinstance(value, str):
        tokens = _token_list(
            tokenizer.encode(value, add_special_tokens=False),
            source="tokenizer.encode()",
        )
    elif isinstance(value, (list, tuple)) and value and all(
        isinstance(item, Integral) and not isinstance(item, bool) for item in value
    ):
        tokens = [int(token) for token in value]
    elif (
        isinstance(prompt, (list, tuple))
        and isinstance(value, (list, tuple))
        and value
        and all(isinstance(item, Mapping) for item in prompt)
        and all(isinstance(item, Mapping) for item in value)
    ):
        full = render_prompt(
            list(prompt) + list(value),
            tokenizer,
            add_generation_prompt=False,
            chat_template_kwargs=chat_template_kwargs,
        )
        if full.tokens[: len(prompt_tokens)] != prompt_tokens:
            raise ValueError("Chat template does not preserve prompt tokens before the completion.")
        tokens = full.tokens[len(prompt_tokens) :]
    else:
        raise TypeError("chosen and rejected must be text, token IDs, or chat completion messages.")
    if not tokens:
        raise ValueError("A preference completion must contain at least one token.")
    if any(token < 0 for token in tokens):
        raise ValueError("Preference completion token IDs must be nonnegative.")
    return tokens


def prepare_preference(
    row: Mapping[str, Any],
    tokenizer: Any,
    *,
    prompt_key: str = "messages",
    chosen_key: str = "chosen",
    rejected_key: str = "rejected",
    add_eos_token: bool = True,
    chat_template_kwargs: Mapping[str, Any] | None = None,
    max_length: int | None = None,
    row_index: int | None = None,
    media: Any = None,
    processor: Any = None,
    resolver: ProcessorResolver | None = None,
) -> PreferenceExample | ImagePreferenceExample:
    """Prepare one ordered preference pair with a shared rendered prompt.

    prompt_key, chosen_key, and rejected_key select the three input fields.
    Responses are tokenized separately, optionally terminated with EOS, and
    checked against max_length including the shared prompt. Overlong pairs
    raise instead of truncating one alternative differently from the other.
    An internal resolver may supply the shared context instead of media/processor.

    Returns PreferenceExample(prompt, chosen, rejected) with completion-only
    response fields. Prompt labels are masked later by its sequence() method
    or by the DPO trainer when constructing a supervised sequence.
    """

    row, context, location = _prepare_row(
        row, media=media, processor=processor, row_index=row_index,
        resolver=resolver, tokenizer=tokenizer,
    )
    max_length = _max_length(max_length)
    required = (prompt_key, chosen_key, rejected_key)
    if not all(key in row for key in required):
        location = "Dataset row" if row_index is None else f"Dataset row {row_index}"
        raise KeyError(
            f"{location} needs {prompt_key}, {chosen_key}, and {rejected_key}."
        )
    prompt = prepare_prompt(
        row,
        tokenizer,
        prompt_key=prompt_key,
        add_generation_prompt=True,
        chat_template_kwargs=chat_template_kwargs,
        row_index=row_index, media=context,
    )
    prompt_input = get_prepared_input(prompt)
    has_prompt_images = bool(prompt_input.image_spans)
    prompt_tokens = None if has_prompt_images else prompt_input.text_tokens()
    completions: list[list[int]] = []
    # Preserve chosen/rejected ordering for the downstream pairwise objective.
    for key in (chosen_key, rejected_key):
        if has_prompt_images and not isinstance(row[key], str) and not (
            isinstance(row[key], (list, tuple)) and row[key]
            and all(isinstance(token, Integral) and not isinstance(token, bool) for token in row[key])
        ):
            response_messages = row[key]
            if has_images(response_messages):
                raise ValueError(f"{location}.{key}: preference completions must be text-only.")
            full = render_prompt(
                _submitted_messages(row[prompt_key], prompt_input) + list(response_messages), tokenizer,
                add_generation_prompt=False, media=context, location=f"{location}.{key}",
                chat_template_kwargs=chat_template_kwargs,
            ).input
            if not full.starts_with(prompt_input):
                raise ValueError(f"{location}: native template changed the preference prompt prefix.")
            # The completion is text, so labels after the prefix are real tokens.
            tokens = full.labels()[len(prompt_input):]
        else:
            tokens = _completion_tokens(
                row[key], row[prompt_key], [] if has_prompt_images else prompt_tokens,
                tokenizer, chat_template_kwargs,
            )
        _append_eos(tokens, tokenizer, enabled=add_eos_token)
        if max_length is not None and len(prompt_input) + len(tokens) > max_length:
            location = "Dataset row" if row_index is None else f"Dataset row {row_index}"
            detail = (
                f" ({_length_summary(prompt_input)} + completion tokens={len(tokens)}, "
                f"total tokens={len(prompt_input) + len(tokens)})"
                if has_prompt_images else ""
            )
            raise ValueError(f"{location} {key} exceeds max_length={max_length}{detail}.")
        completions.append(tokens)
    if has_prompt_images:
        return ImagePreferenceExample(prompt_input, completions[0], completions[1])
    return PreferenceExample(prompt_tokens, completions[0], completions[1])


# ------------------------------------------------------------------
# Supervised examples: derive unshifted labels and supervision masks
# ------------------------------------------------------------------


def _prepare_sft_input(row, *, context, location, max_length, assistant_only_loss):
    """Validate an explicit full input and its unshifted or shifted labels."""
    from pytrio.types import ModelInput

    conflicts = {"input_ids", "messages", "prompt", "completion", "loss_mask"} & row.keys()
    if conflicts:
        raise ValueError(
            f"{location}: model_input cannot be combined with {', '.join(sorted(conflicts))}."
        )
    if ("labels" in row) == ("target_tokens" in row):
        raise ValueError(f"{location}: model_input requires exactly one of labels or target_tokens.")
    if assistant_only_loss:
        raise ValueError(
            f"{location}: assistant_only_loss requires raw conversational data; "
            "prepared labels already define supervision."
        )
    value = row["model_input"]
    if isinstance(value, ModelInput):
        value = PreparedInput(value)
    if not isinstance(value, PreparedInput):
        raise TypeError(
            f"{location}: model_input must be a PreparedInput or SDK ModelInput, "
            "not serialized data or token IDs."
        )
    if value.image_spans and context.config.enabled is False:
        raise ValueError(f"{location}: image model_input is disabled by media.enabled=False.")
    if len(value) < 2:
        raise ValueError(f"{location}: full model_input must contain at least two positions.")
    if any(end == len(value) for _, end in value.image_spans):
        raise ValueError(f"{location}: full model_input must end with a text position.")
    field = "labels" if "labels" in row else "target_tokens"
    # Reuse canonical label validation before inspecting positional alignment.
    labels = _labels(row[field], field=field)
    expected_length = len(value) if field == "labels" else len(value) - 1
    if len(labels) != expected_length:
        raise ValueError(
            f"{location}: {field} must contain {expected_length} values for the full "
            "model_input (labels are unshifted; target_tokens are labels[1:])."
        )
    if field == "target_tokens":
        labels = [IGNORE_INDEX, *labels]
    for label, token in zip(labels, value.labels(), strict=True):
        if label != IGNORE_INDEX and label != token:
            raise ValueError(
                f"{location}: labels must match text tokens at their full-input positions; "
                "image labels must be -100. Check the one-token shift."
            )
    if value.image_spans:
        if max_length is not None and len(value) > max_length:
            raise ValueError(
                f"{location}: image input exceeds max_length={max_length} "
                f"({_length_summary(value)}); multimodal input is not truncated automatically."
            )
        return ImageSupervisedExample(value, labels)
    tokens = value.text_tokens()
    if max_length is not None:
        tokens, labels = tokens[:max_length], labels[:max_length]
    return SupervisedExample(tokens, labels)


def prepare_sft(
    row: Mapping[str, Any],
    tokenizer: Any,
    *,
    text_field: str = "text",
    max_length: int | None = None,
    completion_only_loss: bool | None = None,
    assistant_only_loss: bool = False,
    add_eos_token: bool = True,
    chat_template_kwargs: Mapping[str, Any] | None = None,
    template: Any = None,
    media: Any = None,
    processor: Any = None,
    row_index: int | None = None,
    resolver: ProcessorResolver | None = None,
) -> SupervisedExample | ImageSupervisedExample:
    """Convert one supported SFT row to equal-length input_ids and labels.

    Args:
        row: Pretokenized IDs, a full model_input with labels/target_tokens,
            a prompt/completion pair, messages, or plain text.
        tokenizer: Encodes raw content and supplies optional assistant masks.
        text_field: Plain-text fallback column, used after other supported shapes.
        max_length: Right-truncate both inputs and labels to this token limit.
        completion_only_loss: Mask the prompt in paired rows; None enables this
            automatically for pairs and disables it for other raw input forms.
        assistant_only_loss: Require a conversational template with assistant masks.
        add_eos_token: Append EOS only to raw non-conversational sequences if absent.
        chat_template_kwargs: Additional options passed to chat rendering.
        template: Selected conversation template for text inputs.
        media: MediaConfig/mapping or shared MediaContext for image inputs.
        processor: Native model processor sharing this tokenizer instance.
        row_index: Optional index for errors on direct in-memory rows.
        resolver: Internal shared resolver, mutually exclusive with media/processor.

    Pretokenized rows retain their IDs and labels; no EOS is appended. They
    can provide labels (-100 masks targets), loss_mask (0/1), or both if the
    masks agree. assistant_only_loss requires raw conversational inputs.
    The returned SupervisedExample remains unshifted and verifies that a
    supervised next-token target survives masking and truncation.

    model_input rows accept PreparedInput or SDK ModelInput containing the
    complete sequence, including the final text target. Supply exactly one
    of unshifted labels (expanded input length) or target_tokens (length minus
    one, already labels[1:]). Active labels must match full-input text tokens;
    image labels are -100. Explicit masks own supervision; assistant_only_loss
    requires raw conversations. No EOS is added. Image inputs are never truncated.
    """

    row, context, location = _prepare_row(
        row, media=media, processor=processor, row_index=row_index,
        resolver=resolver, tokenizer=tokenizer,
    )
    max_length = _max_length(max_length)
    if "model_input" in row:
        return _prepare_sft_input(
            row, context=context, location=location, max_length=max_length,
            assistant_only_loss=assistant_only_loss,
        )
    if has_images(row.get("messages")) or has_images(row.get("prompt")) or has_images(row.get("completion")):
        return _prepare_image_sft(
            row, tokenizer, context=context, location=location, template=template,
            max_length=max_length, completion_only_loss=completion_only_loss,
            assistant_only_loss=assistant_only_loss, chat_template_kwargs=chat_template_kwargs,
        )
    if not isinstance(text_field, str) or not text_field.strip():
        raise ValueError("text_field must be a non-empty string.")
    conversational = False
    if "input_ids" in row:
        # Cached/pretokenized rows already encode supervision boundaries.
        tokens = _token_list(row["input_ids"], source="input_ids")
        if completion_only_loss and "labels" not in row and "loss_mask" not in row:
            raise ValueError(
                "Tokenized completion-only rows require labels or loss_mask for prompt tokens."
            )
        if "labels" in row:
            labels = _token_list(row["labels"], source="labels")
        elif "loss_mask" in row:
            mask = _binary_mask(row["loss_mask"], length=len(tokens), field="loss_mask")
            labels = [
                token if bit else IGNORE_INDEX
                for token, bit in zip(tokens, mask, strict=True)
            ]
        else:
            labels = list(tokens)
        if "labels" in row and "loss_mask" in row:
            # Reject conflicting supervision descriptions rather than picking one.
            mask = _binary_mask(row["loss_mask"], length=len(tokens), field="loss_mask")
            label_mask = [int(label != IGNORE_INDEX) for label in labels]
            if mask != label_mask:
                raise ValueError("labels and loss_mask describe different supervised tokens.")
    else:
        # Raw-input precedence: complete prompt/completion pair, messages, text.
        paired = "prompt" in row and "completion" in row
        prompt_tokens: list[int] = []
        plain_pair_tokens: list[int] | None = None
        value: Any = None
        if paired:
            prompt, completion = row["prompt"], row["completion"]
            conversational = isinstance(prompt, (list, tuple)) and isinstance(
                completion, (list, tuple)
            )
            if conversational:
                prompt_tokens = render_prompt(
                    prompt,
                    tokenizer,
                    chat_template_kwargs=chat_template_kwargs,
                    template=template,
                ).tokens
                value = list(prompt) + list(completion)
            elif isinstance(prompt, str) and isinstance(completion, str):
                prompt_tokens = render_prompt(prompt, tokenizer).tokens
                completion_tokens = render_prompt(completion, tokenizer).tokens
                # Encoding the concatenated strings can merge a token across
                # the supervision boundary, so encode each side independently.
                plain_pair_tokens = prompt_tokens + completion_tokens
            else:
                raise TypeError("prompt and completion must both be text or chat messages.")
        elif "messages" in row:
            conversational, value = True, row["messages"]
        elif text_field in row:
            value = row[text_field]
            if not isinstance(value, str):
                raise TypeError("The dataset text field must contain a string.")
        else:
            raise KeyError(
                "Row needs input_ids, messages, prompt/completion, or the dataset text field."
            )

        assistant_mask: list[int] | None
        if conversational and assistant_only_loss:
            # Token spans come from the template; string matching cannot reliably
            # recover boundaries around role markers, reasoning, and special tokens.
            if template is not None:
                output = template.encode_with_mask(
                    value, add_generation_prompt=False,
                    **dict(chat_template_kwargs or {}),
                )
                mask_field = "assistant_mask"
            else:
                output = tokenizer.apply_chat_template(
                    value,
                    tokenize=True,
                    add_generation_prompt=False,
                    return_dict=True,
                    return_assistant_tokens_mask=True,
                    **dict(chat_template_kwargs or {}),
                )
                mask_field = "assistant_masks"
            tokens = _token_list(output, source="chat template")
            if not isinstance(output, Mapping):
                raise TypeError(f"The chat template must return input_ids and {mask_field}.")
            try:
                assistant_mask = _binary_mask(
                    output.get(mask_field),
                    length=len(tokens),
                    field=mask_field,
                )
            except ValueError as error:
                raise ValueError(
                    "The chat template must return a non-empty assistant token mask."
                ) from error
            if not any(assistant_mask):
                raise ValueError("The chat template must return a non-empty assistant token mask.")
        elif plain_pair_tokens is not None:
            tokens = plain_pair_tokens
            assistant_mask = None
        else:
            tokens = render_prompt(
                value,
                tokenizer,
                add_generation_prompt=False,
                chat_template_kwargs=chat_template_kwargs,
                template=template,
            ).tokens
            assistant_mask = None

        if paired and tokens[: len(prompt_tokens)] != prompt_tokens:
            raise ValueError("The tokenized prompt is not a prefix of the full example.")
        if not conversational:
            # Chat templates own their terminators; avoid appending a second one.
            before_eos = len(tokens)
            _append_eos(tokens, tokenizer, enabled=add_eos_token)
            if len(tokens) != before_eos and assistant_mask is not None:
                assistant_mask.append(1)

        completion_only = completion_only_loss
        if completion_only is None:
            completion_only = paired
        if completion_only and not paired:
            raise ValueError("completion_only_loss requires prompt/completion rows.")
        # When both policies apply, train only assistant tokens in the completion.
        labels = [
            token
            if (not completion_only or index >= len(prompt_tokens))
            and (assistant_mask is None or assistant_mask[index])
            else IGNORE_INDEX
            for index, token in enumerate(tokens)
        ]

    if len(tokens) != len(labels):
        raise ValueError("input_ids and labels must have the same length.")
    if assistant_only_loss and not conversational:
        raise ValueError("assistant_only_loss requires conversational data.")
    if max_length is not None:
        # Slice both fields together; SupervisedExample checks remaining targets.
        tokens, labels = tokens[:max_length], labels[:max_length]
    return SupervisedExample(input_ids=tokens, labels=labels)


def _prepare_image_sft(
    row, tokenizer, *, context, location, template, max_length,
    completion_only_loss, assistant_only_loss, chat_template_kwargs,
):
    if template is not None and (
        getattr(template, "tokenizer", None) is not tokenizer
        or not callable(getattr(template, "encode_with_mask", None))
    ):
        raise ValueError(
            f"{location}: image SFT template must share the native processor tokenizer and provide encode_with_mask()."
        )
    paired = "prompt" in row and "completion" in row
    if completion_only_loss and not paired:
        raise ValueError(f"{location}: completion_only_loss requires prompt/completion rows.")
    prefix_length = 0
    if paired:
        if not isinstance(row["prompt"], (list, tuple)) or not isinstance(row["completion"], (list, tuple)):
            raise TypeError(f"{location}: image prompt and completion must both be message lists.")
        # The prefix processor call below reuses validated image bytes, avoiding
        # a second download or a change to submitted image content.
        value = list(row["prompt"]) + list(row["completion"])
    else:
        value = row["messages"]
    prepared, mask = render_images(
        value, tokenizer, media=context, location=f"{location}.messages",
        add_generation_prompt=False, assistant_mask=assistant_only_loss,
        chat_template_kwargs=chat_template_kwargs,
        segment_template=template,
        message_locations=(
            [f"{location}.prompt[{index}]" for index in range(len(row["prompt"]))]
            + [f"{location}.completion[{index}]" for index in range(len(row["completion"]))]
        ) if paired else None,
    )
    if paired:
        # Reuse bytes to avoid a second URL download changing the prefix image.
        resolved_prompt = _submitted_messages(row["prompt"], prepared)
        prefix, _ = render_images(
            resolved_prompt, tokenizer, media=context, location=f"{location}.prompt",
            add_generation_prompt=True, chat_template_kwargs=chat_template_kwargs,
        )
        if not prepared.starts_with(prefix):
            raise ValueError(f"{location}: native template changed the prompt/image prefix before completion.")
        prefix_length = len(prefix)
    labels = prepared.labels()
    completion_only = paired if completion_only_loss is None else completion_only_loss
    labels = [label if (not completion_only or index >= prefix_length)
              and (mask is None or mask[index]) else IGNORE_INDEX
              for index, label in enumerate(labels)]
    if max_length is not None and len(prepared) > max_length:
        raise ValueError(
            f"{location}: image input exceeds max_length={max_length} "
            f"({_length_summary(prepared)}); multimodal input is not truncated automatically."
        )
    return ImageSupervisedExample(prepared, labels)


# ------------------------------------------------------------------
# Dataset convenience entry point: load and collect prepared examples
# ------------------------------------------------------------------


def prepare_rows(
    rows: Any,
    tokenizer: Any,
    *,
    format: str,
    base_dir: str | None = None,
    media: Any = None,
    processor: Any = None,
    resolver: ProcessorResolver | None = None,
    **kwargs: Any,
) -> list[PromptExample | SupervisedExample | PreferenceExample]:
    """Load rows and eagerly prepare them using an explicitly selected format.

    Args:
        rows: One mapping, a JSONL path, or an existing iterable accepted by load_rows.
        tokenizer: Tokenizer forwarded to the selected single-row processor.
        format: 'prompt', 'sft', or 'preference'; no content-based algorithm guessing.
        base_dir: Absolute image base for memory rows; JSONL uses its own directory.
        media: Media configuration or shared processor/limits context.
        processor: Optional native processor forwarded through the shared context.
        resolver: Internal shared resolver, mutually exclusive with media/processor.
        **kwargs: Format-specific options forwarded to the selected processor.

    Returns:
        An in-memory list of example objects in source order, not runtime batches.
        Use the single-row functions directly when preparing a stream incrementally.

    A messages field can represent either a supervised dialogue or a generation
    prompt, so the caller must specify the intended format. The first invalid
    row stops preparation; no filtering or silent recovery is performed here.
    """

    processors = {
        "prompt": prepare_prompt,
        "sft": prepare_sft,
        "preference": prepare_preference,
    }
    try:
        row_processor = processors[format]
    except KeyError as error:
        raise ValueError("format must be 'prompt', 'sft', or 'preference'.") from error
    if resolver is not None:
        if media is not None or processor is not None:
            raise ValueError("Supply media/processor on ProcessorResolver, not again on prepare.")
        context = resolver.context
    else:
        context = media_context(media, processor=processor)
    prepared = []
    for index, row in enumerate(load_rows(rows, base_dir=base_dir or context.config.base_dir)):
        options = {"resolver": resolver} if resolver is not None else {"media": context}
        prepared.append(row_processor(row, tokenizer, row_index=index, **options, **kwargs))
    return prepared
