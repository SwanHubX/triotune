"""Evaluate a ReViSQL checkpoint with Pass@1 or SC-16 execution voting."""

from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import replace
from pathlib import Path

import pytrio

from triotune import PPOTrainer
from triotune.agentrl import (
    AgentEvaluationConfig,
    AgentTrainingLoop,
    PyTRIOAgentSampler,
    SamplingSnapshot,
)
from triotune.api.cli_args import CheckpointConfig
from triotune.api.client_api import call_async

from ..config import load_experiment
from ..data import load_rows
from ..environment import build_workflow
from ..reward import ReViSQLScorer, RewardConfig, UnknownVerifier
from ..train import DEFAULT_CONFIG, build_catalog
from .self_consistency import self_consistency_accuracy


class GreedyAgentSampler(PyTRIOAgentSampler):
    """Use exact temperature zero only for evaluation generations.

    The generic adapter rejects zero because PPO behavior-policy sampling must
    remain stochastic and unwarped. This evaluation-only subclass reuses its
    validated generation path while deliberately bypassing that training guard.
    """

    def __init__(self, client, tokenizer, *, stop=None) -> None:
        self.client = client
        self.tokenizer = tokenizer
        self.stop = stop
        self.temperature = 0.0
        self.top_p = 1.0
        self.sampling_source = "pytrio-greedy-evaluation"


async def run(args) -> dict[str, float]:
    experiment = load_experiment(args.config)
    rows = load_rows(
        experiment.data.evaluation_path,
        experiment.data.evaluation_database_root,
        splits=[experiment.data.test_split],
        limit=args.limit or experiment.data.test_limit,
    )
    catalog = build_catalog(experiment, rows)
    # Test metrics use pure execution accuracy. Training-only shaping remains
    # disabled even if it is enabled in the experiment configuration.
    scorer = ReViSQLScorer(
        catalog,
        config=RewardConfig(use_verieql=False, use_evidence_supervision=False),
        verifier=UnknownVerifier(),
    )
    service = await asyncio.to_thread(pytrio.ServiceClient, **experiment.trainer.session_kwargs())
    training_client = await call_async(
        service, "create_training_client_from_state", path=args.checkpoint,
        **experiment.trainer.pytrio.training_run.metadata_kwargs(),
    )
    experiment.trainer.checkpoint = CheckpointConfig()
    trainer = PPOTrainer(
        args=experiment.trainer,
        training_client=training_client,
        service_client=service,
        eval_dataset=rows,
    )
    samples = 16 if args.mode == "sc16" else 1
    evaluation = AgentEvaluationConfig(
        num_generations=samples,
        seed=args.seed,
        pass_ks=(1,),
        temperature=1.0,
        top_p=1.0,
    )
    agent = replace(experiment.agent, evaluation=evaluation, log_path=None)
    try:
        await trainer.initialize()
        workflow = build_workflow(agent, trainer.tokenizer, catalog, scorer)

        async def snapshot_factory():
            snapshot = await trainer.create_sampling_snapshot(stop=agent.stop)
            if args.mode != "greedy":
                return snapshot
            return SamplingSnapshot(
                snapshot.snapshot_id,
                GreedyAgentSampler(
                    snapshot.sampler.client, snapshot.tokenizer, stop=agent.stop
                ),
                snapshot.tokenizer,
                snapshot.policy_version,
            )

        loop = AgentTrainingLoop(
            trainer,
            workflow,
            config=agent,
            snapshot_factory=snapshot_factory,
        )
        metrics = await loop.evaluate(rows)
        if args.mode == "sc16":
            metrics.update(
                self_consistency_accuracy(
                    rows, loop.last_eval_batch.episodes, catalog, seed=args.seed
                )
            )
        return metrics
    finally:
        await trainer.close()
        if "workflow" in locals():
            await workflow.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--mode", choices=("greedy", "sc16"), default="greedy")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    metrics = asyncio.run(run(args))
    text = json.dumps(metrics, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
