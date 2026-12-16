"""Optional local acceptance tests for the real Qwen4 Python tokenizer.

Set TRIOTUNE_QWEN4_TOKENIZER to a trusted, locally cached tokenizer snapshot.
No model weights, network calls, or remote training are required.
"""

import asyncio
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from triotune.agentrl import (
    AgentRolloutWorkflow, EpisodeScore, EpisodeTrajectoryBuilder, ExecutionContext,
    OpenAIEpisodeExecutor, PyTRIOAgentSampler, SamplingSnapshot, episode_turn_rollouts,
)
from triotune.agentrl.integrations.openai import (
    Agent, OpenAIClient, OpenAISession, OpenAIWorkflow, PyTRIOBackend,
    Qwen4ToolParser, function_tool,
)
from triotune.agentrl.types import ActionParseError, Generation
from triotune.dataset import prepare_preference, prepare_prompt, prepare_sft


@function_tool
def echo(value: str) -> str:
    """Return the value followed by literal protocol-looking text."""
    return value + " <|im_end|> <tool_call>"


@function_tool
def echo_exact(value: str) -> str:
    """Return the supplied value unchanged."""
    return value


class SamplingClient:
    def __init__(self, tokenizer, outputs):
        self.tokenizer = tokenizer
        self.outputs = iter(outputs)
        self.calls = []
        self.generated = []

    async def sample_async(self, *, prompt, num_samples, sampling_params):
        self.calls.append(list(prompt.to_ints()))
        await asyncio.sleep(0)
        ids = next(self.outputs)
        self.generated.append(ids)
        return SimpleNamespace(
            sequences=[SimpleNamespace(tokens=ids, logprobs=[-0.25] * len(ids), stop_reason="stop")],
            input_tokens=len(prompt.to_ints()), output_tokens=len(ids),
        )


class RealQwen4TokenizerTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        path = os.environ.get("TRIOTUNE_QWEN4_TOKENIZER")
        if not path:
            raise unittest.SkipTest("Set TRIOTUNE_QWEN4_TOKENIZER to a trusted local snapshot.")
        from transformers import AutoTokenizer

        cls.tokenizer = AutoTokenizer.from_pretrained(
            path, trust_remote_code=True, local_files_only=True
        )
        if type(cls.tokenizer).__name__ != "Qwen4Tokenizer":
            raise AssertionError("The selected tokenizer is not Qwen4Tokenizer.")

    def encoded_action(self, text):
        """Retain protocol markers while generating data through a noncanonical path."""
        markers = ("</think>", "<tool_call>", "</tool_call>", "<|im_end|>")
        ids = []
        while text:
            marker = next((value for value in markers if text.startswith(value)), None)
            if marker is not None:
                ids.extend(self.tokenizer.tokenize_segment(marker, allow_special=True))
                text = text[len(marker):]
            else:
                ids.extend(self.tokenizer.tokenize_segment(text[0], allow_special=False))
                text = text[1:]
        return ids

    async def test_tool_loop_preserves_original_ids_and_literal_tool_output(self):
        for api in ("chat_completions", "responses"):
            for thinking in (True, False):
                with self.subTest(api=api, thinking=thinking):
                    close = "</think>" if thinking else ""
                    action = close + (
                        "<tool_call>\n<function=echo>\n"
                        "<parameter=value>\nhello\n</parameter>\n"
                        "</function>\n</tool_call><|im_end|>"
                    )
                    outputs = [self.encoded_action(action), self.encoded_action(close + "done<|im_end|>")]
                    sampler = SamplingClient(self.tokenizer, outputs)
                    snapshot = SamplingSnapshot("fixed", PyTRIOAgentSampler(sampler, self.tokenizer), self.tokenizer, 0)
                    backend = PyTRIOBackend(
                        snapshot, model="Qwen/Qwen4-35B-A3B",
                        template_kwargs={"enable_thinking": thinking},
                    )
                    self.assertEqual(backend.model_format, "qwen4")
                    session = OpenAISession(context=ExecutionContext(
                        "rollout", "episode", "group", 0, "fixed", policy_version=0,
                    ), training=True)
                    async with Agent(
                        name="qwen4", instructions="Use echo.", tools=[echo],
                        client=OpenAIClient(backend=backend), api=api,
                    ) as agent:
                        result = await agent.run("Say hello", session=session, training=True)
                    self.assertEqual(result.text, "done")
                    prefix = sampler.calls[0] + sampler.generated[0]
                    self.assertEqual(sampler.calls[1][:len(prefix)], prefix)
                    self.assertNotEqual(
                        sampler.generated[0], self.tokenizer.encode(action, add_special_tokens=False)
                    )
                    suffix = sampler.calls[1][len(prefix):]
                    literal = self.tokenizer.tokenize_segment(
                        "hello <|im_end|> <tool_call>", allow_special=False
                    )
                    self.assertTrue(any(suffix[i:i + len(literal)] == literal for i in range(len(suffix))))
                    self.assertEqual(session.interactions[0].output_ids, tuple(sampler.generated[0]))
                    self.assertEqual(session.interactions[0].logprobs, (-0.25,) * len(sampler.generated[0]))

    async def test_tool_result_can_echo_the_old_continuation_marker(self):
        marker = "TRIOTUNE_NATIVE_ACTION_BOUNDARY_12ac69"
        action = (
            "</think><tool_call>\n<function=echo_exact>\n"
            f"<parameter=value>\n{marker}\n</parameter>\n"
            "</function>\n</tool_call><|im_end|>"
        )
        sampler = SamplingClient(
            self.tokenizer,
            [self.encoded_action(action), self.encoded_action("</think>continued<|im_end|>")],
        )
        snapshot = SamplingSnapshot(
            "fixed", PyTRIOAgentSampler(sampler, self.tokenizer), self.tokenizer, 0
        )
        session = OpenAISession(context=ExecutionContext(
            "rollout", "episode", "group", 0, "fixed", policy_version=0,
        ), training=True)
        async with Agent(
            name="qwen4", instructions="Echo the supplied value.", tools=[echo_exact],
            client=OpenAIClient(backend=PyTRIOBackend(
                snapshot, model="Qwen/Qwen4-35B-A3B",
            )),
        ) as agent:
            result = await agent.run("Echo the boundary marker exactly.", session=session, training=True)

        self.assertEqual(result.text, "continued")
        sampled_prefix = sampler.calls[0] + sampler.generated[0]
        self.assertEqual(sampler.calls[1][:len(sampled_prefix)], sampled_prefix)
        suffix = sampler.calls[1][len(sampled_prefix):]
        echoed_result = self.tokenizer.tokenize_segment(marker, allow_special=False)
        self.assertTrue(any(
            suffix[index:index + len(echoed_result)] == echoed_result
            for index in range(len(suffix) - len(echoed_result) + 1)
        ))

    async def test_rejects_literal_control_tokens_invalid_arguments_and_truncation(self):
        parser = Qwen4ToolParser(self.tokenizer)
        prompt = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": "hello"}], tools=[],
            tokenize=True, add_generation_prompt=True,
        )
        literal = self.tokenizer.tokenize_segment("<tool_call>", allow_special=False)
        with self.assertRaisesRegex(ActionParseError, "literal control-token"):
            parser.parse_generation(Generation(tuple(literal), (-0.1,) * len(literal), ""), tools=[], prompt_tokens=prompt)
        generated = self.encoded_action("</think><tool_call><function=missing></function></tool_call>")
        with self.assertRaises(ActionParseError):
            parser.parse_generation(Generation(tuple(generated), (-0.1,) * len(generated), ""), tools=[], prompt_tokens=prompt)
        tools = [{"type": "function", "function": {"name": "echo", "parameters": echo.parameters}}]
        for body in (
            "<parameter=value>first</parameter><parameter=value>second</parameter>",
            "<parameter=unknown>value</parameter>",
            "<parameter=value>unterminated",
        ):
            action = "</think><tool_call><function=echo>" + body + "</function></tool_call>"
            tokens = self.encoded_action(action)
            with self.subTest(body=body), self.assertRaises(ActionParseError):
                parser.parse_generation(
                    Generation(tuple(tokens), (-0.1,) * len(tokens), ""),
                    tools=tools, prompt_tokens=prompt,
                )
        with self.assertRaisesRegex(ActionParseError, "Truncated"):
            parser.parse_generation(Generation(tuple(generated), (-0.1,) * len(generated), "", "length"), tools=[], prompt_tokens=prompt)

    async def test_multiple_tool_calls_keep_sampled_prefix(self):
        call = (
            "<tool_call>\n<function=echo>\n<parameter=value>\n{}\n"
            "</parameter>\n</function>\n</tool_call>"
        )
        action = "</think>" + call.format("first") + call.format("second") + "<|im_end|>"
        sampler = SamplingClient(self.tokenizer, [
            self.encoded_action(action), self.encoded_action("</think>done<|im_end|>"),
        ])
        snapshot = SamplingSnapshot("fixed", PyTRIOAgentSampler(sampler, self.tokenizer), self.tokenizer, 0)
        session = OpenAISession(context=ExecutionContext(
            "rollout", "episode", "group", 0, "fixed", policy_version=0,
        ), training=True)
        async with Agent(
            name="qwen4", instructions="Use echo twice.", tools=[echo],
            client=OpenAIClient(backend=PyTRIOBackend(snapshot, model="Qwen/Qwen4-35B-A3B")),
        ) as agent:
            result = await agent.run("Echo both", session=session, training=True)
        self.assertEqual(result.text, "done")
        self.assertEqual(len(session.interactions[0].tool_calls), 2)
        prefix = sampler.calls[0] + sampler.generated[0]
        self.assertEqual(sampler.calls[1][:len(prefix)], prefix)

    def test_real_encoder_roundtrips_typed_tool_arguments(self):
        values = {"number": 12, "flag": True, "items": [1, 2], "label": "001"}
        tools = [{
            "type": "function",
            "function": {
                "name": "typed",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "number": {"type": "integer"},
                        "flag": {"type": "boolean"},
                        "items": {"type": "array", "items": {"type": "integer"}},
                        "label": {"type": "string"},
                    },
                    "required": list(values),
                    "additionalProperties": False,
                },
            },
        }]
        messages = [{"role": "user", "content": "Call typed."}]
        prompt = self.tokenizer.apply_chat_template(
            messages, tools=tools, tokenize=True, add_generation_prompt=True
        )
        full = self.tokenizer.apply_chat_template(
            messages + [{
                "role": "assistant", "content": "", "reasoning_content": "",
                "tool_calls": [{"type": "function", "function": {"name": "typed", "arguments": values}}],
            }],
            tools=tools, tokenize=True, add_generation_prompt=False,
        )
        self.assertEqual(full[:len(prompt)], prompt)
        ids = tuple(full[len(prompt):])
        parsed = Qwen4ToolParser(self.tokenizer).parse_generation(
            Generation(ids, (-0.1,) * len(ids), ""), tools=tools, prompt_tokens=prompt,
        )
        self.assertEqual(parsed.action.tool_calls[0].arguments, values)

    def test_tokenized_training_inputs_and_masks_remain_aligned(self):
        user = [{"role": "user", "content": "What is 2+3?"}]
        assistant = [{"role": "assistant", "content": "5"}]
        prompt = prepare_prompt({"messages": user}, self.tokenizer)
        expected = self.tokenizer.apply_chat_template(
            user, tokenize=True, add_generation_prompt=True
        )
        self.assertEqual(prompt.tokens, expected)

        preference = prepare_preference(
            {"messages": user, "chosen": "5", "rejected": "6"}, self.tokenizer
        )
        self.assertEqual(preference.prompt, prompt.tokens)
        self.assertTrue(preference.chosen)
        self.assertTrue(preference.rejected)

        example = prepare_sft(
            {"prompt": user, "completion": assistant}, self.tokenizer,
            completion_only_loss=True,
        )
        self.assertEqual(example.input_ids[:len(prompt.tokens)], prompt.tokens)
        self.assertEqual(example.labels[:len(prompt.tokens)], [-100] * len(prompt.tokens))
        self.assertEqual(example.labels[len(prompt.tokens):], example.input_ids[len(prompt.tokens):])
        restored = prepare_sft(example.as_dict(), self.tokenizer)
        self.assertEqual(restored.input_ids, example.input_ids)
        self.assertEqual(restored.loss_mask, example.loss_mask)
        with self.assertRaisesRegex(ValueError, "assistant token mask"):
            prepare_sft({"messages": user + assistant}, self.tokenizer, assistant_only_loss=True)

    async def test_agent_trajectory_masks_only_original_generated_tokens(self):
        action = (
            "</think><tool_call>\n<function=echo>\n"
            "<parameter=value>\nhello\n</parameter>\n"
            "</function>\n</tool_call><|im_end|>"
        )
        outputs = [self.encoded_action(action), self.encoded_action("</think>done<|im_end|>")]
        sampler = SamplingClient(self.tokenizer, outputs)
        snapshot = SamplingSnapshot("fixed", PyTRIOAgentSampler(sampler, self.tokenizer), self.tokenizer, 0)

        class Scorer:
            async def score(self, row, episode):
                return EpisodeScore(1.0, True)

        def build(policy):
            return OpenAIWorkflow(Agent(
                name="qwen4", instructions="Use echo.", tools=[echo],
                client=OpenAIClient(backend=PyTRIOBackend(policy, model="Qwen/Qwen4-35B-A3B")),
            ))

        runner = OpenAIEpisodeExecutor(
            build, scorer=Scorer(), trajectory_builder=EpisodeTrajectoryBuilder(mode="concat")
        )
        async with AgentRolloutWorkflow(runner) as workflow:
            batch = await workflow.collect([{"messages": "Say hello", "task_id": "qwen4"}], snapshot, n_samples=1, seed=1)
        self.assertEqual(len(batch.trajectories), 1)
        trajectory = batch.trajectories[0]
        self.assertEqual(len(trajectory.completion_tokens), len(trajectory.loss_mask))
        self.assertEqual(len(trajectory.completion_tokens), len(trajectory.logprobs))
        self.assertEqual(
            [token for token, active in zip(trajectory.completion_tokens, trajectory.loss_mask) if active],
            sampler.generated[0] + sampler.generated[1],
        )
        self.assertTrue(all(
            score == (-0.25 if active else 0.0)
            for score, active in zip(trajectory.logprobs, trajectory.loss_mask)
        ))
        rollouts = episode_turn_rollouts(batch.episodes, behavior_policy_version=0)
        self.assertEqual([item.completion_tokens for item in rollouts], sampler.generated)
        self.assertTrue(all(
            len(item.completion_tokens) == len(item.behavior_logprobs)
            for item in rollouts
        ))

        # Exercise the shared token contracts of both training families with
        # local fake clients; the tokenizer and exported token IDs are real.
        from test_opd_trainer import _Service
        from test_ppo_family import TrainingClient, raw_config
        from triotune import PPOTrainer
        from triotune.trainer import OPDConfig, OPDTrainer

        ppo = PPOTrainer(
            "student", raw_config(output={"enabled": False}),
            training_client=TrainingClient(), tokenizer=self.tokenizer,
        )
        await ppo.step(batch.trajectories)
        self.assertEqual(ppo.state.global_step, 1)
        await ppo.close()

        service = _Service()
        with patch("triotune.trainer.opd_trainer.trio.ServiceClient", return_value=service):
            opd = OPDTrainer(
                "student", "teacher",
                args=OPDConfig(batch_size=1, num_generations=1, output={"enabled": False}),
            )
            result = await opd.step_rollouts_async(rollouts, prompt_count=1)
        self.assertEqual(result.num_datums, len(sampler.generated))
        self.assertEqual(opd.state.global_step, 1)
        await opd.close()
