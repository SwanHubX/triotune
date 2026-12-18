"""Own standalone PyTRIO sampling resources and adapt their public responses."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
from contextlib import asynccontextmanager
from dataclasses import dataclass
from uuid import uuid4

import pytrio

from ...api.tokenizer_api import load_tokenizer
from ...agentrl.runtime.sampling import PyTRIOAgentSampler, SamplingSnapshot
from ...api.client_api import call_async
from ...api.capabilities import (
    validate_operation,
    validate_policy_config_capability,
    validate_sampling_request,
)
from ..exception_compat import add_exception_note


@asynccontextmanager
async def owned_resources():
    """Close acquired resources in reverse order and retain the primary error."""
    resources = []

    def own(resource):
        if not any(resource is item for item in resources):
            resources.append(resource)
        return resource

    primary = None
    try:
        yield own
    except BaseException as error:
        primary = error
        raise
    finally:
        cleanup = None
        for resource in reversed(resources):
            try:
                close = getattr(resource, "aclose", None) or getattr(resource, "close", None)
                if callable(close):
                    result = close()
                    if inspect.isawaitable(result):
                        await result
            except BaseException as error:
                if primary is not None:
                    add_exception_note(primary, f"{type(resource).__name__} cleanup also failed: {error}")
                elif cleanup is None:
                    cleanup = error
                else:
                    add_exception_note(cleanup, f"{type(resource).__name__} cleanup also failed: {error}")
        if cleanup is not None:
            raise cleanup


def own_workflow(workflow, own):
    """Register a workflow and any externally owned closeable environment pool."""
    runner = workflow.runner
    visited = set()
    while runner is not None and id(runner) not in visited:
        visited.add(id(runner))
        for name in ("pool", "environment"):
            resource = getattr(runner, name, None)
            if resource is not None and (
                callable(getattr(resource, "close", None))
                or callable(getattr(resource, "aclose", None))
            ):
                own(resource)
        runner = getattr(runner, "runner", None)
    own(workflow)
    return workflow


def enable_cli_sync(workflow):
    """Run local tokenizer and tool adapters inline in a standalone CLI loop."""
    runner = workflow.runner
    visited = set()
    while runner is not None and id(runner) not in visited:
        visited.add(id(runner))
        if hasattr(runner, "inline_sync"):
            runner.inline_sync = True
        tools = getattr(runner, "tools", None)
        if tools is not None and hasattr(tools, "inline_sync"):
            tools.inline_sync = True
        runner = getattr(runner, "runner", None)
    return workflow


@dataclass(frozen=True)
class TextGeneration:
    """The completion fields returned by the current PyTRIO sampler."""

    text: str
    tokens: list[int]
    finish_reason: str | None


@dataclass(frozen=True)
class TextSample:
    """One sampling request, including aggregate usage if supplied by the SDK."""

    generations: list[TextGeneration]
    usage: dict[str, int]


class PolicySession:
    """Expose text sampling and Agent snapshots from the same immutable policy."""

    def __init__(self, sampler, tokenizer, sampling):
        self.sampler = sampler
        self.tokenizer = tokenizer
        self.sampling = sampling
        self.model_id = getattr(sampler, "_triotune_model_id", None) or "unknown"
        self.snapshot_id = getattr(sampler, "sampling_run_cuid", None) or uuid4().hex

    def tokenizer_identity(self):
        """Record the tokenizer name and a fingerprint of its effective base template."""
        identity = {
            "class": type(self.tokenizer).__name__,
            "name": getattr(self.tokenizer, "name_or_path", None),
        }
        template = getattr(self.tokenizer, "chat_template", None)
        if isinstance(template, (str, dict)):
            encoded = json.dumps(template, sort_keys=True, ensure_ascii=False).encode("utf-8")
            identity["chat_template_sha256"] = hashlib.sha256(encoded).hexdigest()
        return identity

    async def sample_text(self, prompt_tokens, *, seed):
        """Sample all candidates for one prompt with one request-level seed."""
        sampling = self.sampling
        params = pytrio.SamplingParams(
            max_tokens=sampling.max_tokens, temperature=sampling.temperature,
            top_p=sampling.top_p, seed=seed,
        )
        prompt = pytrio.ModelInput.from_ints(prompt_tokens)
        validate_sampling_request(
            prompt, params, sampling.num_generations, model_id=self.model_id
        )
        response = await call_async(
            self.sampler, "sample", prompt=prompt,
            num_samples=sampling.num_generations,
            sampling_params=params,
        )
        if len(response.sequences) != sampling.num_generations:
            raise ValueError("Sampler returned an unexpected number of generations.")
        generations = []
        for sequence in response.sequences:
            tokens = list(sequence.tokens)
            if len(tokens) > sampling.max_tokens:
                raise ValueError("Sampler exceeded sampling.max_tokens.")
            text = getattr(sequence, "text", None)
            if text is None:
                text = self.tokenizer.decode(tokens, skip_special_tokens=True)
            if not isinstance(text, str):
                raise TypeError("Sampler must return text or decodable tokens.")
            generations.append(TextGeneration(text, tokens, getattr(sequence, "stop_reason", None)))
        usage = {
            field: value for field in ("input_tokens", "output_tokens")
            if type(value := getattr(response, field, None)) is int and value >= 0
        }
        return TextSample(generations, usage)

    def snapshot(self, stop):
        """Bind the policy to the existing Agent sampler adapter."""
        return SamplingSnapshot(
            self.snapshot_id,
            PyTRIOAgentSampler(
                self.sampler, self.tokenizer, stop=stop,
                temperature=self.sampling.temperature, top_p=self.sampling.top_p,
                inline_decode=True,
            ),
            self.tokenizer,
        )


def open_configured_policy(config):
    """Only ServiceClient consumes metadata on standalone policy runs."""
    return open_policy(
        config.model,
        config.sampling,
        service_session=config.pytrio.service_session,
        policy_config=config,
    )


@asynccontextmanager
async def open_policy(
    model, sampling, *, service_factory=None, service_session=None, policy_config=None
):
    """Acquire only sampling clients, including when an exported URI is loaded."""
    async with owned_resources() as own:
        metadata = service_session.metadata_kwargs() if service_session is not None else {}
        service = own((service_factory or pytrio.ServiceClient)(**metadata))
        capability = await validate_operation(service, model.base_model, "sampling")
        if policy_config is not None:
            validate_policy_config_capability(policy_config, capability)
        create_options = {} if model.checkpoint is None else {"model_path": model.checkpoint}
        create_sampler = asyncio.create_task(
            call_async(
                service,
                "create_sampling_client",
                base_model=model.base_model,
                **create_options,
            )
        )
        try:
            sampler = own(await asyncio.shield(create_sampler))
        except asyncio.CancelledError as error:
            try:
                own(await create_sampler)
            except Exception as startup_error:
                add_exception_note(error, f"Sampler startup also failed: {startup_error}")
            raise
        tokenizer = load_tokenizer(sampler, model.trust_remote_code)
        yield PolicySession(sampler, tokenizer, sampling)
