"""Run calculator Agent GRPO smoke data with inline tools and scoring."""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict
from pathlib import Path

import yaml

from triotune import PPOConfig, PPOTrainer
from triotune.agentrl import (
    AgentConfig,
    AgentTrainingLoop,
    EpisodeScore,
    FunctionTool,
    FunctionToolExecutor,
)
from triotune.cli.config import load_sft_settings
from triotune.dataset import load_dataset_bundle


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs/launch_agent.yaml"


def calculate(operation: str, a: float, b: float) -> float:
    if operation == "add":
        return a + b
    if operation == "subtract":
        return a - b
    if operation == "multiply":
        return a * b
    if operation == "divide":
        if b == 0:
            raise ValueError("division by zero")
        return a / b
    raise ValueError(f"unsupported operation: {operation}")


class CalculatorScorer:
    async def score(self, row, episode) -> EpisodeScore:
        try:
            correct = float(episode.final_text) == float(row["answer"])
        except (TypeError, ValueError):
            correct = False
        used_tool = any(turn.tool_results for turn in episode.turns)
        success = episode.status == "completed" and correct and used_tool
        return EpisodeScore(
            float(success), success,
            {"correctness": float(correct), "used_tool": float(used_tool)},
        )


def calculator_tools() -> FunctionToolExecutor:
    return FunctionToolExecutor([FunctionTool(
        name="calculate",
        description="Calculate an arithmetic operation on two numbers.",
        parameters={
            "type": "object",
            "properties": {
                "operation": {"type": "string", "enum": ["add", "subtract", "multiply", "divide"]},
                "a": {"type": "number"},
                "b": {"type": "number"},
            },
            "required": ["operation", "a", "b"],
            "additionalProperties": False,
        },
        function=calculate,
        retry_safe=True,
    )])


def boolean(value: str) -> bool:
    if value.lower() not in {"true", "false"}:
        raise argparse.ArgumentTypeError("value must be true or false")
    return value.lower() == "true"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--algorithm", choices=("ppo", "grpo"), default="grpo")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-generations", type=int)
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--max-turns", type=int)
    parser.add_argument("--max-tokens-per-turn", type=int)
    parser.add_argument("--max-generated-tokens", type=int)
    parser.add_argument("--eval-steps", type=int)
    parser.add_argument("--save-steps", type=int)
    parser.add_argument("--sampler-enabled", type=boolean)
    parser.add_argument("--sampler-save-steps", type=int)
    parser.add_argument("--report-to")
    parser.add_argument("--output-dir")
    parser.add_argument("--print-config", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    return parser


def resolve(args):
    settings = load_sft_settings(args.config.expanduser().resolve())
    agent_settings = settings.pop("agent", {})
    settings.pop("workflow", None)
    settings.pop("algorithm", None)
    for name, section, key in (
        ("max_steps", "training", "max_steps"),
        ("batch_size", "training", "batch_size"),
        ("num_generations", "rollout", "num_generations"),
        ("max_tokens", "rollout", "max_tokens"),
        ("eval_steps", "evaluation", "steps"),
        ("save_steps", "checkpoint", "save_every"),
        ("report_to", "reporting", "report_to"),
        ("output_dir", "output", "output_dir"),
    ):
        value = getattr(args, name)
        if value is not None:
            if name == "report_to" and value == "none":
                value = None
            settings.setdefault(section, {})[key] = value
    for name, key in (("sampler_enabled", "enabled"), ("sampler_save_steps", "save_every")):
        value = getattr(args, name)
        if value is not None:
            settings.setdefault("checkpoint", {}).setdefault("sampler", {})[key] = value
    limits = agent_settings.setdefault("limits", {})
    for name, key in (
        ("max_turns", "max_turns"),
        ("max_tokens_per_turn", "max_tokens_per_turn"),
        ("max_generated_tokens", "max_generated_tokens"),
    ):
        value = getattr(args, name)
        if value is not None:
            limits[key] = value
    return PPOConfig.for_algorithm(args.algorithm, **settings), AgentConfig.from_dict(agent_settings)


async def train(config, agent_config, train_rows, valid_rows) -> None:
    trainer = PPOTrainer(args=config, train_dataset=train_rows, eval_dataset=valid_rows)
    await trainer.initialize()
    try:
        workflow = agent_config.build_workflow(
            tokenizer=trainer.tokenizer,
            tools=calculator_tools(),
            scorer=CalculatorScorer(),
        )
    except BaseException as error:
        await trainer.close(state="crashed", error=str(error))
        raise
    await AgentTrainingLoop(trainer, workflow, config=agent_config).train()


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    config, agent_config = resolve(args)
    if args.print_config:
        print(yaml.safe_dump({"trainer": asdict(config), "agent": agent_config.to_dict()}, sort_keys=False))
        return
    bundle = load_dataset_bundle(config.data, seed=config.training.seed)
    if bundle.train is None or not len(bundle.train):
        raise ValueError("The Agent smoke requires a non-empty training dataset.")
    print(f"Prepared {len(bundle.train)} train rows.")
    if bundle.validation is not None:
        print(f"Prepared {len(bundle.validation)} validation rows.")
    if args.prepare_only:
        return
    asyncio.run(train(config, agent_config, bundle.train, bundle.validation))


if __name__ == "__main__":
    main()
