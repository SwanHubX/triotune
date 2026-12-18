"""Discover native tool grammars without coupling them to model catalog IDs.

Adapters describe a wire grammar, schema checks, and exact-token continuation.
They can be registered by an application or provided by an installed package
through the ``triotune.agentrl.tool_formats`` entry-point group. Discovery never
downloads code, loads model weights, or queries a remote catalog.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import lru_cache
from importlib.metadata import entry_points
from threading import RLock
from typing import Any

from ....template import select_template
from ...runtime.conversation import (
    NativeToolContinuationRenderer,
    SegmentedToolContinuationRenderer,
)
from ...types import AgentContractError, Generation, validate_tokens
from .native import ModelOutputParser, Qwen35ToolParser, Qwen4ToolParser


@dataclass(frozen=True, slots=True)
class RenderedToolProbe:
    """Fixed tool conversation rendered as text and as tokenizer-owned IDs."""

    prompt: str
    action: str
    continuation: str
    prompt_ids: tuple[int, ...]
    action_ids: tuple[int, ...]
    continuation_ids: tuple[int, ...]
    template_kwargs: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class NativeToolFormat:
    """A model-independent tool grammar and its tokenizer integration.

    ``template_matcher`` must recognize the actual tokenizer template, not a
    model name. The parser must return ModelOutput retaining the Generation
    object. Renderers implement render and render_after_tool with the same
    exact-token contract as NativeToolContinuationRenderer. All factories and
    validators are synchronous, local operations. ``rendered_matcher`` may
    inspect the tokenizer and a fixed text/token probe when no template exists.
    It returns a bool and must not mutate the tokenizer or the evidence.
    """

    name: str
    template_matcher: Callable[[str], bool]
    parser_factory: Callable[[Any], ModelOutputParser]
    schema_validator: Callable[[dict[str, Any]], None]
    renderer_factory: Callable[..., Any] = NativeToolContinuationRenderer
    rendered_matcher: Callable[[Any, RenderedToolProbe], bool] | None = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip() or self.name == "auto":
            raise AgentContractError("Tool format requires a nonempty name other than auto.")
        for name in ("template_matcher", "parser_factory", "schema_validator", "renderer_factory"):
            if not callable(getattr(self, name)):
                raise AgentContractError(f"Tool format {name} must be callable.")
        if self.rendered_matcher is not None and not callable(self.rendered_matcher):
            raise AgentContractError("Tool format rendered_matcher must be callable or None.")


def tokenizer_chat_template(tokenizer: Any) -> str | None:
    """Read the tool-use template, including Transformers template dictionaries."""
    getter = getattr(tokenizer, "get_chat_template", None)
    if callable(getter):
        # Transformers selects tool_use over default only when tools are set.
        try:
            template = getter(tools=copy.deepcopy(_PROBE_TOOLS))
        except ValueError as error:
            message = str(error).lower()
            if getattr(tokenizer, "chat_template", None) is not None or not (
                "chat_template" in message
                and ("not set" in message or "no chat template" in message)
            ):
                raise
            template = None
    else:
        template = getattr(tokenizer, "chat_template", None)
        if isinstance(template, Mapping):
            template = template.get("tool_use", template.get("default"))
    if template is not None and not isinstance(template, str):
        raise AgentContractError("Tokenizer tool chat template must be a string.")
    return template


_PROBE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "triotune_format_probe",
            "description": "Return the supplied value.",
            "parameters": {
                "type": "object",
                "properties": {"value": {"type": "string"}},
                "required": ["value"],
                "additionalProperties": False,
            },
        },
    }
]
_PROBE_MESSAGES = [
    {"role": "user", "content": "Call triotune_format_probe with the given value."},
    {
        "role": "assistant",
        "content": "",
        "reasoning_content": "",
        "tool_calls": [
            {
                "id": "triotune_probe_call",
                "type": "function",
                "function": {
                    "name": "triotune_format_probe",
                    "arguments": {"value": "triotune_probe_value"},
                },
            }
        ],
    },
    {
        "role": "tool",
        "tool_call_id": "triotune_probe_call",
        "name": "triotune_format_probe",
        "content": "triotune_probe_result",
    },
]


def _rendered_tool_probe(
    tokenizer: Any, template_kwargs: Mapping[str, Any]
) -> RenderedToolProbe | None:
    """Probe native tool rendering without running a model or user-provided tools."""
    render = getattr(tokenizer, "apply_chat_template", None)
    if not callable(render):
        return None
    values = []
    try:
        base_options = dict(template_kwargs)
        selected = select_template(tokenizer, base_options.pop("template_name", None))
        if selected is not None:
            render = selected.render
        for length, generation in ((1, True), (2, False), (3, True)):
            messages = copy.deepcopy(_PROBE_MESSAGES[:length])
            options = dict(
                base_options,
                tools=copy.deepcopy(_PROBE_TOOLS),
                add_generation_prompt=generation,
            )
            text = render(copy.deepcopy(messages), tokenize=False, **options)
            encoded = render(copy.deepcopy(messages), tokenize=True, **options)
            if isinstance(encoded, Mapping):
                encoded = encoded["input_ids"]
            ids = tuple(encoded)
            if not isinstance(text, str) or not text:
                return None
            validate_tokens(ids, name="tool protocol probe")
            values.append((text, ids))
    except (AttributeError, KeyError, TypeError, ValueError, NotImplementedError):
        return None
    return RenderedToolProbe(
        prompt=values[0][0],
        action=values[1][0],
        continuation=values[2][0],
        prompt_ids=values[0][1],
        action_ids=values[1][1],
        continuation_ids=values[2][1],
        template_kwargs=copy.deepcopy(dict(template_kwargs)),
    )


def tokenizer_tool_evidence(
    tokenizer: Any, template_kwargs: Mapping[str, Any] | None = None
) -> str | RenderedToolProbe | None:
    """Capture stable discovery evidence for binding and continuation checks."""
    template = tokenizer_chat_template(tokenizer)
    if template is not None:
        return template
    return _rendered_tool_probe(tokenizer, template_kwargs or {})


def _qwen_xml_template(template: str) -> bool:
    return all(marker in template for marker in ("<tool_call>", "<function=", "<parameter="))


def _qwen_xml_rendered(tokenizer: Any, probe: RenderedToolProbe) -> bool:
    """Match the existing parser and token continuation against actual rendering."""
    if (
        "triotune_format_probe" not in probe.prompt
        or "triotune_probe_result" not in probe.continuation
        or "<tool_response>" not in probe.continuation
        or probe.action_ids[: len(probe.prompt_ids)] != probe.prompt_ids
    ):
        return False
    generated = probe.action_ids[len(probe.prompt_ids) :]
    if not generated:
        return False
    try:
        parsed = Qwen35ToolParser(tokenizer).parse_generation(
            Generation(generated, (0.0,) * len(generated), "", "stop"),
            tools=copy.deepcopy(_PROBE_TOOLS),
            prompt_tokens=probe.prompt_ids,
        )
        calls = parsed.action.tool_calls
        if (
            len(calls) != 1
            or calls[0].name != "triotune_format_probe"
            or calls[0].arguments != {"value": "triotune_probe_value"}
        ):
            return False
        continuation = NativeToolContinuationRenderer(
            tokenizer, **probe.template_kwargs
        ).render_after_tool(
            copy.deepcopy(_PROBE_MESSAGES),
            copy.deepcopy(_PROBE_TOOLS),
            assistant_index=1,
            prompt_tokens=probe.prompt_ids,
            output_tokens=generated,
        )
        prefix = probe.prompt_ids + generated
        return (
            tuple(continuation[: len(prefix)]) == prefix
            and "triotune_probe_result" in tokenizer.decode(
                continuation[len(prefix) :], skip_special_tokens=False
            )
        )
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        return False


def _segmented_qwen_xml_rendered(tokenizer: Any, probe: RenderedToolProbe) -> bool:
    """Match Qwen4-style tool roles and tokenizer-owned segment boundaries."""
    if (
        not callable(getattr(tokenizer, "tokenize_segment", None))
        or "triotune_format_probe" not in probe.prompt
        or "<|im_start|>tool\n" not in probe.continuation
        or "triotune_probe_result" not in probe.continuation
        or probe.action_ids[: len(probe.prompt_ids)] != probe.prompt_ids
    ):
        return False
    generated = probe.action_ids[len(probe.prompt_ids) :]
    if not generated:
        return False
    try:
        parsed = Qwen4ToolParser(tokenizer).parse_generation(
            Generation(generated, (0.0,) * len(generated), "", "stop"),
            tools=copy.deepcopy(_PROBE_TOOLS),
            prompt_tokens=probe.prompt_ids,
        )
        calls = parsed.action.tool_calls
        if (
            len(calls) != 1
            or calls[0].name != "triotune_format_probe"
            or calls[0].arguments != {"value": "triotune_probe_value"}
        ):
            return False
        renderer = SegmentedToolContinuationRenderer(tokenizer, **probe.template_kwargs)
        continuation = renderer.render_after_tool(
            copy.deepcopy(_PROBE_MESSAGES),
            copy.deepcopy(_PROBE_TOOLS),
            assistant_index=1,
            prompt_tokens=probe.prompt_ids,
            output_tokens=generated,
        )
        if tuple(continuation) != probe.continuation_ids:
            return False
        # A tool result can contain text that looks like protocol syntax.
        # Confirm the encoder keeps it as data when appending the suffix.
        messages = copy.deepcopy(_PROBE_MESSAGES)
        messages[-1]["content"] = "triotune_probe_result <|im_end|> <tool_call>"
        safe = tokenizer.tokenize_segment(messages[-1]["content"], allow_special=False)
        special = {
            tokenizer.tokenize_segment(marker, allow_special=True)[0]
            for marker in ("<|im_end|>", "<tool_call>")
        }
        suffix = renderer.render_after_tool(
            messages,
            copy.deepcopy(_PROBE_TOOLS),
            assistant_index=1,
            prompt_tokens=probe.prompt_ids,
            output_tokens=generated,
        )[len(probe.action_ids) :]
        return bool(safe) and not special.intersection(safe) and any(
            suffix[index : index + len(safe)] == list(safe)
            for index in range(len(suffix) - len(safe) + 1)
        )
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        return False


_FORMATS = {
    "qwen3.5": NativeToolFormat(
        name="qwen3.5",
        template_matcher=_qwen_xml_template,
        parser_factory=Qwen35ToolParser,
        schema_validator=Qwen35ToolParser.check_schema,
        rendered_matcher=_qwen_xml_rendered,
    ),
    "qwen4": NativeToolFormat(
        name="qwen4",
        template_matcher=lambda _: False,
        parser_factory=Qwen4ToolParser,
        schema_validator=Qwen4ToolParser.check_schema,
        renderer_factory=SegmentedToolContinuationRenderer,
        rendered_matcher=_segmented_qwen_xml_rendered,
    ),
}
_LOCK = RLock()


def register_tool_format(tool_format: NativeToolFormat) -> None:
    """Register an application adapter once, before constructing backends.

    Existing registrations cannot be silently replaced. Backends retain the
    immutable adapter selected at construction, independently of later registry
    additions. Per-candidate parser/renderer instances are never shared.
    """
    if not isinstance(tool_format, NativeToolFormat):
        raise AgentContractError("Expected NativeToolFormat.")
    with _LOCK:
        if tool_format.name in _FORMATS:
            raise AgentContractError(f"Tool format already registered: {tool_format.name}.")
        _FORMATS[tool_format.name] = tool_format


@lru_cache(maxsize=1)
def _plugin_formats() -> tuple[NativeToolFormat, ...]:
    """Load installed adapter objects lazily, once per process."""
    formats = []
    for point in sorted(entry_points(group="triotune.agentrl.tool_formats"), key=lambda p: p.name):
        adapter = point.load()
        if not isinstance(adapter, NativeToolFormat):
            raise AgentContractError(
                f"Tool-format entry point {point.name} must export NativeToolFormat."
            )
        formats.append(adapter)
    return tuple(formats)


def _available_formats() -> dict[str, NativeToolFormat]:
    with _LOCK:
        plugins = _plugin_formats()
        formats = dict(_FORMATS)
    for adapter in plugins:
        if adapter.name in formats:
            raise AgentContractError(f"Duplicate tool format: {adapter.name}.")
        formats[adapter.name] = adapter
    return formats


def matches_tool_format(
    adapter: NativeToolFormat, tokenizer: Any, evidence: str | RenderedToolProbe | None
) -> bool:
    """Match bound evidence using the adapter selected for the session."""
    if evidence is None:
        return False
    if isinstance(evidence, str):
        result = adapter.template_matcher(evidence)
        matcher = "template_matcher"
    else:
        if adapter.rendered_matcher is None:
            return False
        result = adapter.rendered_matcher(tokenizer, evidence)
        matcher = "rendered_matcher"
    if type(result) is not bool:
        raise AgentContractError(f"Tool-format {matcher} must return bool.")
    return result


def resolve_tool_format(
    tokenizer: Any,
    model_format: str | None = None,
    *,
    template_kwargs: Mapping[str, Any] | None = None,
) -> tuple[NativeToolFormat | None, str, str | RenderedToolProbe | None]:
    """Resolve explicit selection, tokenizer metadata, then protocol matching.

    Unknown protocols remain text-only. Unknown explicit/metadata names and
    ambiguous matches fail closed. A model family or architecture name is not
    evidence of a tool grammar; no model-ID heuristic is used here.
    """
    if model_format is not None and (not isinstance(model_format, str) or not model_format):
        raise AgentContractError("model_format must be a nonempty string or None.")
    source = "explicit"
    selected = model_format if model_format != "auto" else None
    if selected is None:
        source = "metadata"
        attributes = getattr(tokenizer, "model_format", None)
        settings = getattr(tokenizer, "init_kwargs", {})
        metadata = settings.get("model_format") if isinstance(settings, Mapping) else None
        values = [value for value in (attributes, metadata) if value is not None]
        if any(not isinstance(value, str) or not value or value == "auto" for value in values):
            raise AgentContractError("Tokenizer model_format metadata must name a tool format.")
        if len(set(values)) > 1:
            raise AgentContractError("Conflicting tokenizer model_format metadata.")
        selected = values[0] if values else None
    evidence = tokenizer_tool_evidence(tokenizer, template_kwargs)
    formats = _available_formats()

    if selected is not None:
        if selected not in formats:
            raise AgentContractError(
                f"Unknown tool format {selected!r}; register an adapter or install its plugin."
            )
        adapter = formats[selected]
        if not matches_tool_format(adapter, tokenizer, evidence):
            raise AgentContractError(
                f"Tool format {selected!r} does not match the tokenizer tool protocol."
            )
        return adapter, source, evidence
    candidates = [
        adapter for adapter in formats.values()
        if matches_tool_format(adapter, tokenizer, evidence)
    ]
    if len(candidates) > 1:
        names = ", ".join(sorted(adapter.name for adapter in candidates))
        raise AgentContractError(
            f"Ambiguous tokenizer tool format ({names}); set model_format explicitly."
        )
    if not candidates:
        return None, "none", evidence
    return candidates[0], "template" if isinstance(evidence, str) else "rendered", evidence
