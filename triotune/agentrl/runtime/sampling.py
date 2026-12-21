"""Adapt fixed PyTRIO policies to the agent's token-level sampling boundary.

This module translates SDK requests and responses only. Snapshot creation and
refresh belong to the trainer; episode budgets and deadlines belong to the
runner. Keeping those lifecycles outside the sampler allows one policy snapshot
to serve every turn and task group collected before the next optimizer update.
"""

from __future__ import annotations

import asyncio
import inspect
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import pytrio as trio

from ...api.client_api import call_async
from ...api.capabilities import validate_samples_per_prompt
from ...utils.token_usage import compute_sample_tokens
from ..types import AgentContractError, AgentSampler, Generation, validate_tokens

# Training behavior-policy log probabilities are valid only for the unwarped
# defaults below. Evaluation may explicitly request another distribution
# because its generations never enter an optimizer update.
PPO_TEMPERATURE = 1.0
PPO_TOP_P = 1.0


def validate_training_snapshot(snapshot) -> None:
    """Reject evaluation distributions before collection or optimization.

    Custom samplers without these attributes retain the existing AgentSampler
    contract: their implementer supplies unwarped behavior probabilities.
    """
    for name in ("temperature", "top_p"):
        value = getattr(snapshot.sampler, name, 1.0)
        if isinstance(value, bool) or value != 1.0:
            raise AgentContractError(
                f"Training snapshots require {name}=1; use is_eval=True for evaluation."
            )


async def create_sampling_snapshot(trainer, *, stop=None, temperature=1.0, top_p=1.0):
    """Support legacy stop-only trainers without swallowing their exceptions."""
    factory = trainer.create_sampling_snapshot
    options = dict(stop=stop, temperature=temperature, top_p=top_p)
    try:
        signature = inspect.signature(factory)
    except (TypeError, ValueError):
        # Some extension callables and Python 3.10's AsyncMock do not expose a
        # valid inspectable signature.  Call such factories exactly once with
        # the complete current contract: retrying after TypeError could mistake
        # an exception raised inside the factory for an argument mismatch.
        return await factory(**options)
    try:
        signature.bind(**options)
    except TypeError:
        if temperature != 1.0 or top_p != 1.0:
            raise AgentContractError(
                "Custom trainer must accept temperature and top_p for non-default evaluation."
            ) from None
        signature.bind(stop=stop)
        options = dict(stop=stop)
    return await factory(**options)


class PyTRIOAgentSampler:
    """Adapt an existing immutable sampling client; never refresh it mid-episode.

    Training callers retain temperature=top_p=1 so returned behavior logprobs
    match the target-logprob contract. Evaluation callers may override them.
    """

    def __init__(
        self,
        client: Any,
        tokenizer: Any,
        *,
        stop: str | Sequence[str] | Sequence[int] | None = None,
        temperature: float = PPO_TEMPERATURE,
        top_p: float = PPO_TOP_P,
        inline_decode: bool = False,
    ):
        """Wrap a sampling client and its tokenizer without changing its weights.

        ``stop`` is forwarded to PyTRIO as a string, string sequence, or token-ID
        sequence. The caller must use stop conventions compatible with its
        parser and chat template, especially when stop markers are not returned.
        inline_decode selects synchronous token decoding for standalone CLI use.
        """
        for name, value in (("temperature", temperature), ("top_p", top_p)):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
                or (name == "top_p" and value > 1)
            ):
                bound = "positive" if name == "temperature" else "in (0, 1]"
                raise ValueError(f"{name} must be finite and {bound}.")
        if type(inline_decode) is not bool:
            raise TypeError("inline_decode must be boolean.")
        self.client, self.tokenizer, self.stop = client, tokenizer, stop
        self.temperature, self.top_p = float(temperature), float(top_p)
        self.inline_decode = inline_decode
        self.sampling_source = "pytrio"

    async def generate(
        self, prompt_tokens: Sequence[int], *, max_tokens: int, seed: int | None = None
    ) -> Generation:
        """Sample one assistant response and validate its training provenance.

        Args:
            prompt_tokens: Exact serialized context, including observations.
            max_tokens: Maximum generated tokens for this request.
            seed: Optional backend seed selected by the collector and runner.

        Returns:
            Original sampled IDs, aligned behavior scores, and request usage.

        Raises:
            AgentContractError: The backend returns multiple sequences, omits
                behavior scores, exceeds the budget, or violates Generation's
                token-alignment requirements.

        Transport errors are deliberately left for the runner to classify.
        """
        from ...dataset.model_input import PreparedInput
        from ...utils.datums import materialize_model_input

        if not isinstance(prompt_tokens, PreparedInput):
            validate_tokens(prompt_tokens, name="prompt_tokens")
        validate_samples_per_prompt(1)
        result = await call_async(
            self.client,
            "sample",
            prompt=materialize_model_input(prompt_tokens),
            # Grouped exploration is expanded into independent episodes by the
            # collector; a single turn must have exactly one continuation.
            num_samples=1,
            sampling_params=trio.SamplingParams(
                max_tokens=max_tokens,
                temperature=self.temperature,
                top_p=self.top_p,
                seed=seed,
                stop=self.stop,
            ),
        )
        if len(result.sequences) != 1:
            raise AgentContractError(
                "An agent request must return exactly one sequence."
            )
        sequence = result.sequences[0]
        if sequence.logprobs is None:
            raise AgentContractError(
                "Agent sampling requires original behavior logprobs."
            )
        tokens = tuple(sequence.tokens)
        if len(tokens) > max_tokens:
            raise AgentContractError("Sampler exceeded the requested output budget.")
        # Decode the original tokens: never trust response text as token identity.
        if self.inline_decode:
            text = self.tokenizer.decode(list(tokens), skip_special_tokens=True)
        else:
            text = await asyncio.to_thread(
                self.tokenizer.decode, list(tokens), skip_special_tokens=True
            )
        usage = compute_sample_tokens(result, prompt_tokens=len(prompt_tokens))
        reason = sequence.stop_reason
        # Compatible clients may use backend-specific termination labels. Fall
        # back to the observed length when no recognized label is available.
        if reason not in {
            "stop",
            "eos",
            "stop_token",
            "length",
            "max_tokens",
            "max_length",
        }:
            reason = "length" if len(tokens) >= max_tokens else "stop"
        return Generation(
            tokens,
            tuple(sequence.logprobs),
            text,
            reason,
            usage.input_tokens,
            usage.output_tokens,
        )


@dataclass(frozen=True, slots=True)
class SamplingSnapshot:
    """One fixed policy shared by all episodes in a collected batch.

    snapshot_id records provenance. The training loop checks policy age before
    consumption, and the exported sampler stays fixed during actor updates.

    ``sampler`` encapsulates the actual fixed policy and ``tokenizer`` supplies
    the default conversation renderer. Freezing this wrapper does not freeze
    arbitrary adapter internals; providers remain responsible for policy
    immutability throughout collection.
    """

    snapshot_id: str
    sampler: AgentSampler
    tokenizer: Any
    # ``policy_version`` is deliberately separate from ``snapshot_id``. The
    # latter identifies one exported sampler instance, while this value lets
    # training code compare policy generations without parsing an opaque ID.
    policy_version: int | str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.snapshot_id, str) or not self.snapshot_id:
            raise ValueError("snapshot_id must be a nonempty string.")
        if self.policy_version is not None and (
            isinstance(self.policy_version, bool)
            or not isinstance(self.policy_version, (int, str))
            or (isinstance(self.policy_version, str) and not self.policy_version)
        ):
            raise ValueError(
                "policy_version must be a nonempty integer/string or None."
            )
