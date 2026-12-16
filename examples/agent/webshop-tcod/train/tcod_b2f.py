"""Train WebShop TCOD-B2F from cached successful teacher trajectories."""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import math
import random
import re
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from statistics import mean
from uuid import uuid4

EXAMPLE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = EXAMPLE_ROOT.parents[2]
sys.path.insert(0, str(EXAMPLE_ROOT))
sys.path.insert(0, str(REPOSITORY_ROOT))

from webshop_bootstrap import require_repository_triotune

require_repository_triotune()

from triotune.agentrl import (
    AgentContractError,
    AgentOPDTrainingLoop,
    EpisodeCollectionError,
)
from triotune.utils.config import load_yaml_config
from triotune.utils.dataloader import EpochAwareRows
from webshop_env.environment import (
    INSTRUCTIONS,
    ShoppingEpisodeExecutor,
    build_workflow,
)

from train.tcod_f2b import (
    CurriculumConfig,
    TCODAgentConfig,
    TCODF2BTrainingLoop,
)
from train.vanilla_opd import (
    Experiment,
    experiment_from_settings,
    resolve_path,
    run as run_opd,
)

DEFAULT_CONFIG = (
    Path(__file__).with_name("configs") / "tcod-b2f-grpo-teacher.yaml"
)
ACTION_PATTERN = re.compile(r"^(search|click)\[[^\[\]\n]+\]$")


def validate_expert_actions(actions, *, max_turns=None):
    """Accept only replayable paths ending in exactly one purchase."""
    if (
        not isinstance(actions, list)
        or not actions
        or any(not isinstance(action, str) or not ACTION_PATTERN.fullmatch(action) for action in actions)
        or actions[-1].lower() != "click[buy now]"
        or any(action.lower() == "click[buy now]" for action in actions[:-1])
        or (max_turns is not None and len(actions) > max_turns)
    ):
        raise ValueError("Expert actions must end in one purchase within the turn budget.")
    return tuple(actions)


@dataclass(frozen=True, slots=True)
class ExpertConfig:
    """Locate successful trajectories and configure their teacher collection."""

    path: Path
    sampler_checkpoint_id: str
    train_checkpoint_id: str
    pass_k: int = 10
    temperature: float = 1.0
    batch_size: int = 4
    seed: int = 42

    def __post_init__(self) -> None:
        object.__setattr__(self, "path", Path(self.path).expanduser().resolve())
        for name in ("sampler_checkpoint_id", "train_checkpoint_id"):
            value = getattr(self, name)
            if (
                not isinstance(value, str)
                or not re.fullmatch(r"ckpt_[a-z0-9]+", value)
            ):
                raise ValueError(f"experts.{name} must be a PyTRIO checkpoint ID.")
        for name in ("pass_k", "batch_size"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"experts.{name} must be a positive integer.")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("experts.seed must be a nonnegative integer.")
        if (
            isinstance(self.temperature, bool)
            or not isinstance(self.temperature, (int, float))
            or not math.isfinite(float(self.temperature))
            or self.temperature <= 0
        ):
            raise ValueError("experts.temperature must be finite and positive.")


@dataclass(frozen=True)
class B2FExperiment(Experiment):
    experts: ExpertConfig
    curriculum: CurriculumConfig


def load_experiment(
    path: Path,
    *,
    steps: int | None = None,
    epochs: int | None = None,
) -> B2FExperiment:
    """Validate B2F, OPD, and expert-cache settings without remote calls."""

    values = load_yaml_config(path)
    root = path.resolve().parent
    curriculum_values = values.pop("curriculum", None)
    expert_values = values.pop("experts", None)
    if not isinstance(curriculum_values, dict):
        raise ValueError("curriculum must declare k_start and growth_interval.")
    if not isinstance(expert_values, dict) or "path" not in expert_values:
        raise ValueError("experts must declare a trajectory-cache path.")
    expert_values = dict(expert_values)
    expert_values["path"] = resolve_path(expert_values["path"], root)
    curriculum = CurriculumConfig(**curriculum_values)
    experts = ExpertConfig(**expert_values)
    base = experiment_from_settings(values, root=root, steps=steps, epochs=epochs)
    if base.trainer.teacher is None or base.trainer.teacher.model_path is None:
        raise ValueError(
            "TCOD-B2F requires the teacher sampler URI in trainer.teacher.model_path."
        )
    agent = TCODAgentConfig(**asdict(base.agent), curriculum=curriculum)
    return B2FExperiment(
        trainer=base.trainer,
        agent=agent,
        data=base.data,
        source_dir=base.source_dir,
        environment_seed=base.environment_seed,
        output_dir=base.output_dir,
        experts=experts,
        curriculum=curriculum,
    )


def load_expert_actions(path: Path, *, allow_empty=False) -> dict[int, tuple[str, ...]]:
    """Load one successful, nonterminal-prefix-safe action list per goal."""

    if not path.is_file():
        raise FileNotFoundError(
            f"Missing TCOD-B2F expert cache: {path}. Run the collect script first."
        )
    experts: dict[int, tuple[str, ...]] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid expert JSONL line {line_number}: {error}") from error
        if not isinstance(record, dict):
            raise ValueError(f"Invalid expert record at line {line_number}.")
        goal_index = record.get("goal_index")
        if (
            type(goal_index) is not int
            or goal_index < 0
            or record.get("success") is not True
        ):
            raise ValueError(f"Invalid successful expert record at line {line_number}.")
        if goal_index in experts:
            raise ValueError(f"Duplicate expert goal_index {goal_index}.")
        experts[goal_index] = validate_expert_actions(record.get("actions"))
    if not experts and not allow_empty:
        raise ValueError("TCOD-B2F expert cache contains no successful trajectories.")
    return experts


def prepare_training_rows(
    train_rows: list[dict],
    eval_rows: list[dict],
    experiment: B2FExperiment,
) -> tuple[EpochAwareRows, list[dict]]:
    """Retain one row per teacher-success task for trainer-managed replay."""

    experts = load_expert_actions(experiment.experts.path)
    for actions in experts.values():
        validate_expert_actions(list(actions), max_turns=experiment.agent.limits.max_turns)
    # Epoch traversal must not turn repeated copies of one goal into a full
    # batch of supposedly distinct expert tasks.
    seen = set()
    eligible = []
    for row in train_rows:
        goal = row["goal_index"]
        if goal in experts and goal not in seen:
            seen.add(goal)
            eligible.append({**row, "expert_actions": list(experts[goal])})
    if len(eligible) < experiment.trainer.batch_size:
        raise ValueError(
            "TCOD-B2F needs at least one full batch of successful expert tasks; "
            f"found {len(eligible)}, need {experiment.trainer.batch_size}."
        )
    def rows_for_epoch(epoch_index: int) -> list[dict]:
        order = list(range(len(eligible)))
        random.Random(experiment.data.seed + epoch_index).shuffle(order)
        return [eligible[index] for index in order]

    return EpochAwareRows(
        eligible,
        rows_for_epoch,
        identity={"kind": "webshop-tcod-b2f-shuffle", "seed": experiment.data.seed},
    ), eval_rows


class B2FShoppingEpisodeExecutor:
    """Replay a successful teacher prefix, then hand its state to the student."""

    def __init__(
        self,
        executor: ShoppingEpisodeExecutor,
        curriculum: CurriculumConfig,
    ) -> None:
        if not isinstance(executor, ShoppingEpisodeExecutor):
            raise TypeError("B2F requires the WebShop episode executor.")
        self.executor = executor
        self.runner = executor.runner
        self.pool = executor.pool
        self.curriculum = curriculum
        self.completed_steps = 0
        self.limits = executor.limits
        self.trajectory_builder = executor.trajectory_builder
        self.resource_owner = executor.resource_owner
        self.anchor_observer = executor.anchor_observer

    async def start(self):
        await self.executor.start()

    async def close(self):
        await self.executor.close()

    def progress(self, completed_steps: int) -> None:
        if type(completed_steps) is not int or completed_steps < 0:
            raise ValueError("completed_steps must be a nonnegative integer.")
        self.completed_steps = completed_steps

    async def run(self, row, snapshot, **kwargs):
        if kwargs.get("is_eval", False):
            return await self.executor.run(row, snapshot, **kwargs)
        context = kwargs["context"]
        actions = row.get("expert_actions")
        validate_expert_actions(actions, max_turns=self.limits.max_turns)
        k = self.curriculum.horizon(self.completed_steps, self.limits.max_turns)
        prefix_length = max(0, len(actions) - k)
        # Never replay the purchase itself. With k>=1 this also follows directly
        # from L-k for a successful trajectory whose last action terminates.
        prefix_length = min(prefix_length, len(actions) - 1)
        try:
            state = await self.pool.open(context.rollout_id, row["goal_index"])
            history = []
            for action in actions[:prefix_length]:
                history.append(
                    {
                        "observation": state["observation"],
                        "action": action,
                    }
                )
                state = await self.pool.step(context.rollout_id, action)
                if state["done"]:
                    raise AgentContractError(
                        "Expert prefix terminated before the student takeover."
                    )
            state = {
                **state,
                # Match the reference workflow's two-step visible history
                # without converting teacher actions into student generations.
                "teacher_prefix_steps": prefix_length,
                "recent_teacher_history": history[-2:],
            }
            task = dict(row)
            task.pop("expert_actions", None)
            task["messages"] = [
                {"role": "system", "content": INSTRUCTIONS},
                {"role": "user", "content": json.dumps(state, ensure_ascii=False)},
            ]
            # Prefix lengths vary by task. A shallow runner copy makes the
            # remaining total interaction budget episode-local while sharing
            # immutable renderers, tools, scorers, and runtime resources.
            runner = copy.copy(self.runner)
            runner.limits = replace(
                self.runner.limits,
                max_turns=max(1, self.limits.max_turns - prefix_length),
            )
            episode = await runner.run(task, snapshot, **kwargs)
            episode.export_metadata.update(
                {
                    "tcod_variant": "b2f",
                    "curriculum_k": k,
                    "teacher_prefix_length": prefix_length,
                    "expert_length": len(actions),
                    "student_max_turns": runner.limits.max_turns,
                }
            )
            return episode
        finally:
            await asyncio.shield(self.pool.release(context.rollout_id))


def build_b2f_workflow(config, tokenizer, pool, curriculum):
    workflow = build_workflow(config, tokenizer, pool)
    workflow.runner = B2FShoppingEpisodeExecutor(workflow.runner, curriculum)
    return workflow


class TCODB2FTrainingLoop(AgentOPDTrainingLoop):
    """Run OPD after application-owned teacher-prefix environment replay."""

    def __init__(self, trainer, workflow, *, config: TCODAgentConfig, **kwargs):
        if not isinstance(workflow.runner, B2FShoppingEpisodeExecutor):
            raise TypeError("TCOD-B2F requires a B2F WebShop executor.")
        self.b2f_executor = workflow.runner
        self.curriculum = config.curriculum
        super().__init__(trainer, workflow, config=config, **kwargs)

    async def collect_and_update(self, rows, *, completed_epochs=None):
        completed_steps = self.trainer.state.global_step
        k = self.curriculum.horizon(
            completed_steps,
            self.config.limits.max_turns,
        )
        self.b2f_executor.progress(completed_steps)
        seed_offset = self._seed_offset
        update = None
        for attempt in range(1, self.config.retry.max_attempts + 1):
            try:
                update = await super().collect_and_update(rows, completed_epochs=completed_epochs)
                break
            except EpisodeCollectionError as error:
                self._seed_offset = seed_offset
                retryable = TCODF2BTrainingLoop._sampling_timeouts(error)
                if not retryable or attempt == self.config.retry.max_attempts:
                    raise
                await asyncio.sleep(self.config.retry.delay(attempt))
            except ExceptionGroup as error:
                self._seed_offset = seed_offset
                retryable = TCODF2BTrainingLoop._teacher_unavailable(error)
                if not retryable or attempt == self.config.retry.max_attempts:
                    raise
                await asyncio.sleep(self.config.retry.delay(attempt))
        if update is None:
            raise RuntimeError("TCOD-B2F collection retry produced no update.")
        metadata = [
            episode.export_metadata for episode in self._accepted_episodes(update.batch)
        ]
        prefix_lengths = [int(item["teacher_prefix_length"]) for item in metadata]
        expert_lengths = [int(item["expert_length"]) for item in metadata]
        metrics = {
            "curriculum/k": float(k),
            "curriculum/teacher_prefix_mean": mean(prefix_lengths),
            "curriculum/teacher_prefix_min": float(min(prefix_lengths)),
            "curriculum/teacher_prefix_max": float(max(prefix_lengths)),
            "curriculum/expert_length_mean": mean(expert_lengths),
            "curriculum/collection_attempts": float(attempt),
        }
        self.update_history[-1]["curriculum"] = {
            "completed_steps": completed_steps,
            "k": k,
            "teacher_prefix_mean": mean(prefix_lengths),
            "teacher_prefix_min": min(prefix_lengths),
            "teacher_prefix_max": max(prefix_lengths),
            "collection_attempts": attempt,
        }
        self.update_history[-1]["metrics"].update(metrics)
        await self.trainer.publish_metrics(metrics)
        self.trainer._checkpoint.publish(self.trainer)
        return update


async def run(
    experiment: B2FExperiment,
) -> dict:
    """Run B2F with cached experts and the shared WebShop resource lifecycle."""

    # Fail before allocating WebShop or PyTRIO resources when the required
    # pre-collected curriculum data is absent or malformed.
    load_expert_actions(experiment.experts.path)
    return await run_opd(
        experiment,
        loop_class=TCODB2FTrainingLoop,
        algorithm="agent_tcod_b2f",
        run_label=f"tcod-b2f-{uuid4().hex[:8]}",
        workflow_factory=lambda config, tokenizer, pool: build_b2f_workflow(
            config,
            tokenizer,
            pool,
            experiment.curriculum,
        ),
        row_preparer=lambda train_rows, eval_rows: prepare_training_rows(
            train_rows,
            eval_rows,
            experiment,
        ),
        report_extra={"experts": asdict(experiment.experts)},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--steps", type=int, help="Override total training updates.")
    parser.add_argument("--epochs", type=int, help="Override training.epochs.")
    parser.add_argument("--check-config", action="store_true")
    args = parser.parse_args()
    experiment = load_experiment(
        args.config,
        steps=args.steps,
        epochs=args.epochs,
    )
    if args.check_config:
        print(json.dumps(asdict(experiment), indent=2, default=str))
        return
    asyncio.run(run(experiment))


if __name__ == "__main__":
    main()
