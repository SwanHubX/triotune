"""Model-name-independent discovery and installable native tool adapters."""

import copy
import json
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

from test_openai_native import FakeSamplingClient, NativeTokenizer, add, xml_call
from triotune.agentrl import (
    AgentAction,
    AgentContractError,
    ExecutionContext,
    NativeToolFormat,
    RenderedToolProbe,
    PyTRIOAgentSampler,
    SamplingSnapshot,
    ToolCall,
    register_tool_format,
)
from triotune.agentrl.integrations.openai import (
    Agent,
    ModelOutput,
    OpenAIClient,
    OpenAISession,
    PyTRIOBackend,
    Qwen35ToolParser,
    Qwen4ToolParser,
)
from triotune.agentrl.integrations.openai import tool_formats
from triotune.agentrl.runtime.conversation import NativeToolContinuationRenderer, SegmentedToolContinuationRenderer
from triotune.agentrl.types import ActionParseError, Generation


class IsolateFormats:
    def setUp(self):
        super().setUp()
        registry = patch.dict(
            tool_formats._FORMATS,
            {name: tool_formats._FORMATS[name] for name in ("qwen3.5", "qwen4")},
            clear=True,
        )
        registry.start()
        self.addCleanup(registry.stop)
        points = patch.object(tool_formats, "entry_points", return_value=[])
        self.points = points.start()
        self.addCleanup(points.stop)
        tool_formats._plugin_formats.cache_clear()
        self.addCleanup(tool_formats._plugin_formats.cache_clear)

    @staticmethod
    def snapshot(tokenizer=None, outputs=()):
        tokenizer = tokenizer or NativeTokenizer()
        sampler = FakeSamplingClient(tokenizer, outputs, noncanonical=True)
        return SamplingSnapshot(
            "fixed", PyTRIOAgentSampler(sampler, tokenizer), tokenizer, 0,
        ), sampler


class PythonEncoderTokenizer(NativeTokenizer):
    """A Python chat encoder with no Jinja template and Qwen-style tools."""

    chat_template = None

    def __init__(self):
        self.marker_suffix = ""

    def get_chat_template(self, *, tools):
        raise ValueError("tokenizer.chat_template is not set")

    def apply_chat_template(
        self, messages, *, tokenize, add_generation_prompt, tools=(), **kwargs
    ):
        text = json.dumps(tools, sort_keys=True) if tools else ""
        thinking = kwargs.get("enable_thinking", True)
        for item in messages:
            if item["role"] == "tool":
                text += (
                    "<|im_start|>user\n<tool_response>\n" + item["content"]
                    + "\n</tool_response><|im_end|>\n"
                )
                continue
            text += "<|im_start|>" + item["role"] + "\n"
            if item["role"] == "assistant" and thinking:
                text += "<think>\n" + item.get("reasoning_content", "") + "\n</think>\n\n"
            text += item.get("content", "")
            for call in item.get("tool_calls", []):
                function = call["function"]
                text += "<tool_call>\n<function=" + function["name"] + ">\n"
                for name, value in function["arguments"].items():
                    text += f"<parameter={name}>\n{value}\n</parameter>\n"
                text += "</function>\n</tool_call>"
            text += "<|im_end|>\n"
        if add_generation_prompt:
            text += "<|im_start|>assistant\n" + ("<think>\n" if thinking else "")
        text += self.marker_suffix
        return self.encode(text) if tokenize else text


class SegmentedPythonTokenizer(PythonEncoderTokenizer):
    """Model-independent fixture with special-token-aware Python segments."""

    markers = ("<|im_start|>", "<|im_end|>", "<think>", "</think>",
               "<tool_call>", "</tool_call>", "<|endoftext|>")

    def tokenize_segment(self, text, *, allow_special=False):
        return super().encode(text) if allow_special else [ord(char) + 1000 for char in text]

    def encode(self, text, **kwargs):
        return self.tokenize_segment(text, allow_special=True)

    def decode(self, tokens, *, skip_special_tokens=False):
        return "".join(
            ("" if skip_special_tokens else self.markers[token - 1])
            if 1 <= token <= len(self.markers)
            else chr(token - (2000 if token >= 2000 else 1000))
            for token in tokens
        )

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, tools=(), **kwargs):
        pieces = []

        def add(text, special):
            pieces.append((text, special))

        if tools:
            add(json.dumps(tools, sort_keys=True), False)
        thinking = kwargs.get("enable_thinking", True)
        for item in messages:
            role = item["role"]
            add("<|im_start|>" + role + "\n", True)
            if role == "assistant":
                add("<think>", True)
                add(item.get("reasoning_content", ""), False)
                add("</think>", True)
            add(item.get("content", ""), False)
            for call in item.get("tool_calls", []):
                function = call["function"]
                add("<tool_call>", True)
                add("\n<function=" + function["name"] + ">\n", False)
                for name, value in function["arguments"].items():
                    add(f"<parameter={name}>\n{value}\n</parameter>\n", False)
                add("</function>\n", False)
                add("</tool_call>", True)
            add("<|im_end|>\n", True)
        if add_generation_prompt:
            add("<|im_start|>assistant\n<think>", True)
            if not thinking:
                add("</think>", True)
        add(self.marker_suffix, False)
        if not tokenize:
            return "".join(text for text, _ in pieces)
        return [token for text, special in pieces for token in self.tokenize_segment(text, allow_special=special)]


class IndependentPythonTokenizer(PythonEncoderTokenizer):
    """A non-Qwen protocol recognized solely by an application adapter."""

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, tools=(), **kwargs):
        messages = copy.deepcopy(messages)
        for item in messages:
            calls = item.pop("tool_calls", [])
            if calls:
                item["content"] = json.dumps(calls[0]["function"], sort_keys=True)
        rendered = super().apply_chat_template(
            messages, tokenize=tokenize, add_generation_prompt=add_generation_prompt,
            tools=tools, **kwargs,
        )
        prefix = "INDEPENDENT_PROTOCOL:"
        return self.encode(prefix) + rendered if tokenize else prefix + rendered


class ToolFormatDiscoveryTests(IsolateFormats, unittest.TestCase):
    def test_unrelated_python_protocol_can_be_registered(self):
        register_tool_format(NativeToolFormat(
            name="independent", template_matcher=lambda _: False,
            parser_factory=Qwen35ToolParser, schema_validator=Qwen35ToolParser.check_schema,
            rendered_matcher=lambda _, probe: probe.prompt.startswith("INDEPENDENT_PROTOCOL:"),
        ))
        snapshot, _ = self.snapshot(IndependentPythonTokenizer())
        self.assertEqual(PyTRIOBackend(snapshot, model="vendor/independent").model_format, "independent")

    def test_python_encoder_can_return_none_from_template_getter(self):
        class NoneTemplate(PythonEncoderTokenizer):
            def get_chat_template(self, *, tools):
                return None

        snapshot, _ = self.snapshot(NoneTemplate())
        self.assertEqual(PyTRIOBackend(snapshot, model="x").model_format, "qwen3.5")

    def test_segmented_python_encoder_uses_qwen4_protocol_without_a_model_name(self):
        for thinking in (True, False):
            tokenizer = SegmentedPythonTokenizer()
            snapshot, _ = self.snapshot(tokenizer)
            backend = PyTRIOBackend(snapshot, model="vendor/unrelated", template_kwargs={"enable_thinking": thinking})
            self.assertEqual(backend.model_format, "qwen4")
            self.assertEqual(backend.tool_format_source, "rendered")

    def test_segmented_protocol_requires_explicit_choice_when_ambiguous(self):
        register_tool_format(replace(tool_formats._FORMATS["qwen4"], name="other-segmented"))
        snapshot, _ = self.snapshot(SegmentedPythonTokenizer())
        with self.assertRaisesRegex(AgentContractError, "Ambiguous"):
            PyTRIOBackend(snapshot, model="vendor/unrelated")
        backend = PyTRIOBackend(snapshot, model="vendor/unrelated", model_format="other-segmented")
        self.assertEqual(backend.model_format, "other-segmented")

    def test_segmented_continuation_preserves_literal_control_text(self):
        tokenizer = SegmentedPythonTokenizer()
        probe = tool_formats.tokenizer_tool_evidence(tokenizer)
        messages = copy.deepcopy(tool_formats._PROBE_MESSAGES)
        marker = "TRIOTUNE_NATIVE_ACTION_BOUNDARY_12ac69"
        messages[-1]["content"] = f"{marker} literal <|im_end|> <tool_call>"
        output = probe.action_ids[len(probe.prompt_ids):]
        result = SegmentedToolContinuationRenderer(tokenizer).render_after_tool(
            messages, tool_formats._PROBE_TOOLS, assistant_index=1,
            prompt_tokens=probe.prompt_ids, output_tokens=output,
        )
        prefix = list(probe.prompt_ids + output)
        self.assertEqual(result[:len(prefix)], prefix)
        literal = tokenizer.tokenize_segment(messages[-1]["content"], allow_special=False)
        suffix = result[len(prefix):]
        self.assertTrue(any(suffix[i:i + len(literal)] == literal for i in range(len(suffix))))
        old_marker = tokenizer.tokenize_segment(marker, allow_special=False)
        self.assertTrue(any(
            suffix[i:i + len(old_marker)] == old_marker
            for i in range(len(suffix) - len(old_marker) + 1)
        ))
        self.assertNotIn(tokenizer.markers.index("<tool_call>") + 1, suffix)

    def test_segmented_parser_rejects_literal_control_token_spelling(self):
        tokenizer = SegmentedPythonTokenizer()
        ids = tokenizer.tokenize_segment("<tool_call>", allow_special=False)
        generation = Generation(tuple(ids), (-0.1,) * len(ids), "")
        prompt = tokenizer.tokenize_segment("<think>", allow_special=True)
        with self.assertRaisesRegex(ActionParseError, "literal control-token"):
            Qwen4ToolParser(tokenizer).parse_generation(generation, tools=[], prompt_tokens=prompt)
        with self.assertRaisesRegex(AgentContractError, "Qwen4"):
            Qwen4ToolParser.check_schema({"type": "string", "pattern": "unsupported"})

    def test_python_encoder_is_matched_by_rendered_protocol_and_token_ids(self):
        for thinking in (True, False):
            with self.subTest(thinking=thinking):
                tokenizer = PythonEncoderTokenizer()
                snapshot, _ = self.snapshot(tokenizer)
                backend = PyTRIOBackend(
                    snapshot, model="unknown/python-encoder",
                    template_kwargs={"enable_thinking": thinking},
                )
                self.assertEqual(backend.model_format, "qwen3.5")
                self.assertEqual(backend.tool_format_source, "rendered")
                self.assertIsInstance(backend._native_template, RenderedToolProbe)

    def test_rendered_detection_checks_metadata_ambiguity_and_probe_errors(self):
        tokenizer = PythonEncoderTokenizer()
        tokenizer.init_kwargs = {"model_format": "qwen3.5"}
        snapshot, _ = self.snapshot(tokenizer)
        self.assertEqual(PyTRIOBackend(snapshot, model="x").tool_format_source, "metadata")
        duplicate = replace(tool_formats._FORMATS["qwen3.5"], name="other-xml")
        register_tool_format(duplicate)
        tokenizer.init_kwargs = {}
        with self.assertRaisesRegex(AgentContractError, "Ambiguous"):
            PyTRIOBackend(snapshot, model="x")
        self.assertEqual(PyTRIOBackend(snapshot, model="x", model_format="other-xml").model_format, "other-xml")

        class NoTools(PythonEncoderTokenizer):
            def apply_chat_template(self, *args, **kwargs):
                raise ValueError("tools are not supported")

        snapshot, _ = self.snapshot(NoTools())
        self.assertFalse(PyTRIOBackend(snapshot, model="x").native_tools)
        with self.assertRaisesRegex(AgentContractError, "does not match"):
            PyTRIOBackend(snapshot, model="x", model_format="qwen3.5")

    def test_python_encoder_supports_installed_rendered_matchers(self):
        adapter = replace(
            tool_formats._FORMATS["qwen3.5"], name="other-grammar",
            template_matcher=lambda _: False,
            rendered_matcher=lambda tokenizer, probe: isinstance(probe, RenderedToolProbe)
            and "triotune_probe_result" in probe.continuation,
        )
        register_tool_format(adapter)
        tokenizer = PythonEncoderTokenizer()
        snapshot, _ = self.snapshot(tokenizer)
        self.assertEqual(PyTRIOBackend(snapshot, model="x", model_format="other-grammar").model_format, "other-grammar")
        register_tool_format(replace(adapter, name="bad-renderer", rendered_matcher=lambda *_: "yes"))
        with self.assertRaisesRegex(AgentContractError, "rendered_matcher must return bool"):
            PyTRIOBackend(snapshot, model="x", model_format="bad-renderer")

    def test_unrelated_get_template_error_is_not_hidden(self):
        class Broken(PythonEncoderTokenizer):
            def get_chat_template(self, *, tools):
                raise ValueError("unexpected tokenizer failure")

        snapshot, _ = self.snapshot(Broken())
        with self.assertRaisesRegex(ValueError, "unexpected tokenizer failure"):
            PyTRIOBackend(snapshot, model="x")

    def test_shared_grammar_is_detected_independently_of_catalog_model_id(self):
        # These are catalog labels, not claims about real model tokenizer files.
        for model in ("Qwen/Qwen3.5-4B", "Qwen/Qwen3.8-27B", "vendor/future-model"):
            with self.subTest(model=model):
                snapshot, _ = self.snapshot()
                backend = PyTRIOBackend(snapshot, model=model)
                self.assertEqual(backend.model_format, "qwen3.5")
                self.assertEqual(backend.tool_format_source, "template")
                self.assertIsInstance(backend.output_parser, Qwen35ToolParser)

    def test_metadata_and_explicit_selection_have_precedence(self):
        tokenizer = NativeTokenizer()
        tokenizer.init_kwargs = {"model_format": "qwen3.5"}
        snapshot, _ = self.snapshot(tokenizer)
        backend = PyTRIOBackend(snapshot, model="alias")
        self.assertEqual(backend.tool_format_source, "metadata")
        tokenizer.model_format = "uninstalled-grammar"
        with self.assertRaisesRegex(AgentContractError, "Conflicting"):
            PyTRIOBackend(snapshot, model="alias")
        backend = PyTRIOBackend(snapshot, model="alias", model_format="qwen3.5")
        self.assertEqual(backend.tool_format_source, "explicit")
        tokenizer.init_kwargs = {}
        with self.assertRaisesRegex(AgentContractError, "register an adapter"):
            PyTRIOBackend(snapshot, model="alias", model_format="auto")

    def test_explicit_names_and_metadata_do_not_bypass_template_validation(self):
        tokenizer = NativeTokenizer()
        tokenizer.chat_template = "different grammar"
        snapshot, _ = self.snapshot(tokenizer)
        for kwargs in ({"model_format": "qwen3.5"}, {}):
            tokenizer.init_kwargs = {"model_format": "qwen3.5"}
            with (
                self.subTest(kwargs=kwargs),
                self.assertRaisesRegex(AgentContractError, "does not match"),
            ):
                PyTRIOBackend(snapshot, model="alias", **kwargs)

    def test_unknown_template_keeps_text_only_even_for_a_known_model_name(self):
        tokenizer = NativeTokenizer()
        tokenizer.chat_template = "plain text template"
        snapshot, _ = self.snapshot(tokenizer)
        backend = PyTRIOBackend(snapshot, model="Qwen/Qwen3.5-4B")
        self.assertFalse(backend.native_tools)
        self.assertIsNone(backend.model_format)

    def test_tool_use_template_dictionary_and_transformers_selection(self):
        tokenizer = NativeTokenizer()
        grammar = tokenizer.chat_template
        tokenizer.chat_template = {"default": "text only", "tool_use": grammar}
        snapshot, _ = self.snapshot(tokenizer)
        self.assertTrue(PyTRIOBackend(snapshot, model="alias").native_tools)

        class TemplateGetter(NativeTokenizer):
            chat_template = {"default": "text only", "custom": grammar}

            def get_chat_template(self, *, tools):
                self.saw_tools = tools
                return self.chat_template["custom"]

        tokenizer = TemplateGetter()
        snapshot, _ = self.snapshot(tokenizer)
        self.assertTrue(PyTRIOBackend(snapshot, model="alias").native_tools)
        self.assertTrue(tokenizer.saw_tools)

    def test_invalid_metadata_and_explicit_values_are_rejected(self):
        for value in (True, [], {}, "", "auto"):
            tokenizer = NativeTokenizer()
            tokenizer.init_kwargs = {"model_format": value}
            snapshot, _ = self.snapshot(tokenizer)
            with self.subTest(metadata=value), self.assertRaises(AgentContractError):
                PyTRIOBackend(snapshot, model="alias")
        snapshot, _ = self.snapshot()
        for value in (True, [], {}, "", "unsupported"):
            with self.subTest(explicit=value), self.assertRaises(AgentContractError):
                PyTRIOBackend(snapshot, model="alias", model_format=value)

    def test_ambiguous_detection_requires_explicit_selection(self):
        adapter = copy.copy(tool_formats._FORMATS["qwen3.5"])
        register_tool_format(replace(adapter, name="other-xml"))
        snapshot, _ = self.snapshot()
        with self.assertRaisesRegex(AgentContractError, "Ambiguous"):
            PyTRIOBackend(snapshot, model="alias")
        self.assertEqual(
            PyTRIOBackend(snapshot, model="alias", model_format="other-xml").model_format,
            "other-xml",
        )
        with self.assertRaisesRegex(AgentContractError, "already registered"):
            register_tool_format(adapter)

    def test_installed_entry_point_is_loaded_once_without_mutating_registry(self):
        adapter = NativeToolFormat(
            name="plugin-xml",
            template_matcher=lambda template: "PLUGIN_XML" in template,
            parser_factory=Qwen35ToolParser,
            schema_validator=Qwen35ToolParser.check_schema,
        )
        point = SimpleNamespace(name="plugin", load=lambda: adapter)
        self.points.return_value = [point]
        tokenizer = NativeTokenizer()
        tokenizer.chat_template = "PLUGIN_XML"
        snapshot, _ = self.snapshot(tokenizer)
        for _ in range(2):
            self.assertEqual(PyTRIOBackend(snapshot, model="new-model").model_format, "plugin-xml")
        self.points.assert_called_once_with(group="triotune.agentrl.tool_formats")
        self.assertNotIn("plugin-xml", tool_formats._FORMATS)

    def test_invalid_plugins_and_duplicate_plugin_names_are_rejected(self):
        for value in (object(), tool_formats._FORMATS["qwen3.5"]):
            tool_formats._plugin_formats.cache_clear()
            self.points.return_value = [SimpleNamespace(name="broken", load=lambda: value)]
            snapshot, _ = self.snapshot()
            with self.subTest(plugin=value), self.assertRaises(AgentContractError):
                PyTRIOBackend(snapshot, model="alias")

    def test_malformed_adapter_factories_fail_before_sampling(self):
        for factory in (lambda tokenizer: None, lambda tokenizer: object()):
            self.points.return_value = [SimpleNamespace(
                name="broken-parser",
                load=lambda: replace(
                    tool_formats._FORMATS["qwen3.5"], name="broken-parser",
                    parser_factory=factory,
                ),
            )]
            tool_formats._plugin_formats.cache_clear()
            snapshot, sampler = self.snapshot()
            with self.assertRaisesRegex(AgentContractError, "parse_generation"):
                PyTRIOBackend(snapshot, model="alias", model_format="broken-parser")
            self.assertEqual(sampler.calls, [])

    def test_non_boolean_matcher_is_rejected(self):
        register_tool_format(replace(
            tool_formats._FORMATS["qwen3.5"], name="bad-matcher",
            template_matcher=lambda template: "yes",
        ))
        snapshot, _ = self.snapshot()
        with self.assertRaisesRegex(AgentContractError, "must return bool"):
            PyTRIOBackend(snapshot, model="alias")


class CustomToolFormatTests(IsolateFormats, unittest.IsolatedAsyncioTestCase):
    async def test_python_encoder_tools_preserve_original_ids_and_reject_mutation(self):
        tokenizer = PythonEncoderTokenizer()
        snapshot, sampler = self.snapshot(tokenizer, [
            "</think>\n" + xml_call() + "<|im_end|>", "</think>\n5<|im_end|>",
        ])
        backend = PyTRIOBackend(snapshot, model="vendor/python-encoder")
        session = OpenAISession(context=ExecutionContext(
            "rollout", "episode", "group", 0, "fixed", policy_version=0,
        ), training=True)
        async with Agent(
            name="python-encoder", instructions="Use add.", tools=[add],
            client=OpenAIClient(backend=backend),
        ) as agent:
            result = await agent.run("2+3", session=session, training=True)
        self.assertEqual(result.text, "5")
        prefix = sampler.calls[0] + sampler.generated[0]
        self.assertEqual(sampler.calls[1][:len(prefix)], prefix)
        self.assertEqual(list(session.interactions[0].output_ids), sampler.generated[0])

        tokenizer.marker_suffix = "changed"
        with self.assertRaisesRegex(AgentContractError, "template was changed"):
            backend._native_prompt("chat_completions", {}, session)

    async def test_rendered_binding_rechecks_parser_capabilities(self):
        tokenizer = SegmentedPythonTokenizer()
        snapshot, _ = self.snapshot(tokenizer)
        backend = PyTRIOBackend(snapshot, model="vendor/python-encoder")
        session = OpenAISession(context=ExecutionContext(
            "rollout", "episode", "group", 0, "fixed", policy_version=0,
        ), training=True)
        tokenizer.decode = lambda *args, **kwargs: "changed decoder"
        with self.assertRaisesRegex(AgentContractError, "template was changed"):
            backend._native_prompt("chat_completions", {}, session)

    async def test_new_grammar_uses_its_parser_schema_and_renderer_with_exact_tokens(self):
        observed = []

        class JsonParser:
            def __init__(self, tokenizer):
                self.tokenizer = tokenizer

            def parse_generation(self, generation, *, tools, prompt_tokens):
                raw = self.tokenizer.decode(generation.tokens)
                text = raw.removesuffix("<|im_end|>")
                message = {"role": "assistant", "content": "", "reasoning_content": ""}
                if text.startswith("{"):
                    value = json.loads(text)
                    call = ToolCall("local-call", value["name"], value["arguments"])
                    message["tool_calls"] = [{
                        "id": call.call_id, "type": "function",
                        "function": {"name": call.name, "arguments": json.dumps(call.arguments)},
                    }]
                    action = AgentAction(message, (call,))
                else:
                    message["content"] = text
                    action = AgentAction(message, final_text=text)
                return ModelOutput(generation, action, message, "", raw)

        class Renderer(NativeToolContinuationRenderer):
            def render_after_tool(self, *args, **kwargs):
                observed.append("continuation")
                return super().render_after_tool(*args, **kwargs)

        def check_schema(schema):
            observed.append("schema")
            self.assertEqual(schema["type"], "object")

        register_tool_format(NativeToolFormat(
            name="local-json",
            template_matcher=lambda template: "LOCAL_JSON" in template,
            parser_factory=JsonParser,
            schema_validator=check_schema,
            renderer_factory=Renderer,
            rendered_matcher=lambda _, probe: probe.prompt.startswith("INDEPENDENT_PROTOCOL:"),
        ))
        for api, python_encoder in (
            ("chat_completions", False), ("responses", False),
            ("chat_completions", True), ("responses", True),
        ):
            tokenizer = IndependentPythonTokenizer() if python_encoder else NativeTokenizer()
            if not python_encoder:
                tokenizer.chat_template = "LOCAL_JSON"
            snapshot, sampler = self.snapshot(tokenizer, [
                '{"name":"add","arguments":{"a":2,"b":3}}<|im_end|>',
                '5<|im_end|>',
            ])
            backend = PyTRIOBackend(snapshot, model="vendor/new-family")
            session = OpenAISession(context=ExecutionContext(
                "rollout", "episode", "group", 0, "fixed", policy_version=0,
            ), training=True)
            async with Agent(
                name="custom", instructions="Use add.", tools=[add],
                client=OpenAIClient(backend=backend), api=api,
            ) as agent:
                result = await agent.run("2+3", session=session, training=True)
            self.assertEqual(result.text, "5")
            prefix = sampler.calls[0] + sampler.generated[0]
            self.assertEqual(sampler.calls[1][:len(prefix)], prefix)
            self.assertEqual(list(session.interactions[0].output_ids), sampler.generated[0])
            self.assertEqual(backend.model_format, "local-json")
        self.assertIn("schema", observed)
        self.assertIn("continuation", observed)

    async def test_plugin_renderer_cannot_replace_sampled_prefix_tokens(self):
        class BrokenRenderer(NativeToolContinuationRenderer):
            def render_after_tool(self, *args, **kwargs):
                return super().render_after_tool(*args, **kwargs)[1:]

        register_tool_format(replace(
            tool_formats._FORMATS["qwen3.5"],
            name="broken-renderer", renderer_factory=BrokenRenderer,
        ))
        snapshot, sampler = self.snapshot(outputs=["</think>\n" + xml_call() + "<|im_end|>"])
        client = OpenAIClient(backend=PyTRIOBackend(
            snapshot, model="alias", model_format="broken-renderer",
        ))
        session = OpenAISession(context=ExecutionContext(
            "rollout", "episode", "group", 0, "fixed", policy_version=0,
        ), training=True)
        async with Agent(
            name="broken", instructions="Use add.", tools=[add], client=client,
        ) as agent:
            with self.assertRaisesRegex(AgentContractError, "sampled prefix"):
                await agent.run("2+3", session=session, training=True)
        self.assertEqual(len(sampler.calls), 1)

    async def test_detected_format_continues_for_new_model_ids_and_rejects_template_mutation(self):
        snapshot, sampler = self.snapshot(outputs=["</think>\n" + xml_call() + "<|im_end|>"])
        client = OpenAIClient(backend=PyTRIOBackend(snapshot, model="Qwen/Qwen3.8-27B"))
        session = OpenAISession(context=ExecutionContext(
            "rollout", "episode", "group", 0, "fixed", policy_version=0,
        ), training=True)
        await client.create_chat_completion(
            messages=[{"role": "user", "content": "2+3"}],
            tools=[{"type": "function", "function": {"name": "add", "parameters": add.parameters}}],
            session=session,
        )
        snapshot.tokenizer.chat_template = "changed"
        with self.assertRaisesRegex(AgentContractError, "template was changed"):
            await client.create_chat_completion(
                messages=[{"role": "user", "content": "other"}], session=session,
            )
        self.assertEqual(len(sampler.calls), 1)

    async def test_live_session_cannot_switch_registered_grammars(self):
        snapshot, sampler = self.snapshot(outputs=["</think>\n" + xml_call() + "<|im_end|>"])
        client = OpenAIClient(backend=PyTRIOBackend(snapshot, model="alias"))
        session = OpenAISession(context=ExecutionContext(
            "rollout", "episode", "group", 0, "fixed", policy_version=0,
        ), training=True)
        await client.create_chat_completion(
            messages=[{"role": "user", "content": "2+3"}],
            tools=[{"type": "function", "function": {"name": "add", "parameters": add.parameters}}],
            session=session,
        )
        register_tool_format(replace(tool_formats._FORMATS["qwen3.5"], name="other-xml"))
        client.backend = PyTRIOBackend(snapshot, model="alias", model_format="other-xml")
        with self.assertRaisesRegex(AgentContractError, "tool format changed"):
            await client.create_chat_completion(
                messages=[{"role": "user", "content": "other"}], session=session,
            )
        self.assertEqual(len(sampler.calls), 1)
