"""Validated experiment configuration shared by training and evaluation CLIs."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from triotune import PPOConfig
from triotune.agentrl import AgentConfig
from triotune.utils.config import load_yaml_config

try:
    from ..reward import RewardConfig
except ImportError:  # Direct execution from this example directory.
    from reward import RewardConfig


@dataclass(frozen=True, slots=True)
class DataConfig:
    train_path: Path
    evaluation_path: Path
    train_database_root: Path
    evaluation_database_root: Path
    validation_split: str = "validation"
    test_split: str = "arcwise-plat-sql"
    shuffle_seed: int = 0
    train_limit: int | None = None
    validation_limit: int | None = None
    test_limit: int | None = None

    def __post_init__(self) -> None:
        for name in ("train_path", "evaluation_path"):
            if not getattr(self, name).is_file():
                raise FileNotFoundError(f"{name} does not exist: {getattr(self, name)}")
        for name in ("train_database_root", "evaluation_database_root"):
            if not getattr(self, name).is_dir():
                raise FileNotFoundError(f"{name} does not exist: {getattr(self, name)}")
        if type(self.shuffle_seed) is not int or self.shuffle_seed < 0:
            raise ValueError("shuffle_seed must be a nonnegative integer.")
        for name in ("train_limit", "validation_limit", "test_limit"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f"{name} must be a positive integer or None.")


@dataclass(frozen=True, slots=True)
class RuntimeRewardConfig:
    shaping: RewardConfig
    sql_timeout_seconds: float = 30.0
    observation_rows: int = 50
    observation_cell_chars: int = 200
    verieql_timeout_seconds: float = 30.0
    verieql_bound_size: int = 2

    def __post_init__(self) -> None:
        for name in ("sql_timeout_seconds", "verieql_timeout_seconds"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or value <= 0:
                raise ValueError(f"{name} must be positive.")
        for name in (
            "observation_rows",
            "observation_cell_chars",
            "verieql_bound_size",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer.")


@dataclass(frozen=True, slots=True)
class Experiment:
    trainer: PPOConfig
    agent: AgentConfig
    data: DataConfig
    reward: RuntimeRewardConfig
    output_dir: Path
    algorithm: str


def _resolve(root: Path, value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def _find_repository_root(start: Path) -> Path:
    """Find the checkout root without relying on the caller's working directory.

    A valid root contains both the project metadata and the Triotune source
    package. Walking from the configuration file keeps direct scripts, module
    execution, tests, and external working directories behaviorally identical.
    """

    for candidate in (start, *start.parents):
        if (candidate / "pyproject.toml").is_file() and (
            candidate / "triotune"
        ).is_dir():
            return candidate.resolve()
    raise FileNotFoundError(
        f"Could not locate the Triotune repository root from {start}."
    )


def _optional_limit(value: Any) -> int | None:
    return None if value is None else int(value)


def load_experiment(
    path: str | Path,
    *,
    algorithm: str | None = None,
    steps: int | None = None,
    epochs: int | None = None,
    train_limit: int | None = None,
) -> Experiment:
    """Load one reproducible algorithm variant without opening remote clients."""

    config_path = Path(path).expanduser().resolve()
    values = load_yaml_config(config_path)
    unknown = set(values) - {"trainer", "agent", "data", "reward", "output_dir"}
    if unknown:
        raise ValueError(f"Unknown ReViSQL settings: {sorted(unknown)}")
    root = _find_repository_root(config_path.parent)

    trainer_values = dict(values["trainer"])
    selected_algorithm = algorithm or trainer_values.pop("algorithm", "cispo")
    if algorithm is not None:
        trainer_values.pop("algorithm", None)
    if steps is not None:
        if type(steps) is not int or steps < 1:
            raise ValueError("steps must be a positive integer.")
        trainer_values.setdefault("training", {})["max_steps"] = steps
    if epochs is not None:
        if type(epochs) is not int or epochs < 1:
            raise ValueError("epochs must be a positive integer.")
        trainer_values.setdefault("training", {})["epochs"] = epochs

    # The article uses CISPO ratio bounds [0.8, 1.2]. Triotune represents
    # these as deviations from one, so both explicit deviations are 0.2.
    actor = dict(trainer_values.get("actor", {}))
    if selected_algorithm == "cispo":
        actor["eps_clip"] = 0.2
        actor["eps_clip_higher"] = 0.2
    trainer_values["actor"] = actor
    for section, names in (
        ("reporting", ("log_dir",)),
        ("checkpoint", ("state_dir", "resume_from")),
    ):
        module = dict(trainer_values.get(section, {}))
        for name in names:
            if module.get(name):
                module[name] = str(_resolve(root, module[name]))
        trainer_values[section] = module
    trainer = PPOConfig.for_algorithm(selected_algorithm, **trainer_values)
    if trainer.model is None:
        raise ValueError("A PyTRIO model is required.")
    if trainer.use_critic:
        raise ValueError("ReViSQL comparison algorithms must remain critic-free.")
    if trainer.num_generations < 2:
        raise ValueError("Relative-reward training needs at least two generations.")

    agent = AgentConfig.from_dict(values.get("agent", {}))
    if agent.renderer != "token_append" or agent.async_rollouts:
        raise ValueError("This recipe requires token_append and synchronous rollouts.")
    output = _resolve(root, values.get("output_dir", "output/revisql"))
    if agent.log_path is None:
        agent = replace(agent, log_path=str(output / "episodes.jsonl"))
    elif not Path(agent.log_path).is_absolute():
        agent = replace(agent, log_path=str(_resolve(root, agent.log_path)))

    data_values = dict(values["data"])
    data = DataConfig(
        train_path=_resolve(root, data_values.pop("train_path")),
        evaluation_path=_resolve(root, data_values.pop("evaluation_path")),
        train_database_root=_resolve(root, data_values.pop("train_database_root")),
        evaluation_database_root=_resolve(
            root, data_values.pop("evaluation_database_root")
        ),
        validation_split=str(data_values.pop("validation_split", "validation")),
        test_split=str(data_values.pop("test_split", "arcwise-plat-sql")),
        shuffle_seed=int(data_values.pop("shuffle_seed", 0)),
        train_limit=(
            train_limit
            if train_limit is not None
            else _optional_limit(data_values.pop("train_limit", None))
        ),
        validation_limit=_optional_limit(data_values.pop("validation_limit", None)),
        test_limit=_optional_limit(data_values.pop("test_limit", None)),
    )
    if data_values:
        raise ValueError(f"Unknown data settings: {sorted(data_values)}")

    reward_values = dict(values.get("reward", {}))
    shaping = RewardConfig(
        non_equivalence_penalty=float(
            reward_values.pop("non_equivalence_penalty", 0.2)
        ),
        evidence_penalty=float(reward_values.pop("evidence_penalty", 0.1)),
        use_verieql=bool(reward_values.pop("use_verieql", True)),
        use_evidence_supervision=bool(
            reward_values.pop("use_evidence_supervision", True)
        ),
    )
    reward = RuntimeRewardConfig(
        shaping=shaping,
        sql_timeout_seconds=float(reward_values.pop("sql_timeout_seconds", 30)),
        observation_rows=int(reward_values.pop("observation_rows", 50)),
        observation_cell_chars=int(reward_values.pop("observation_cell_chars", 200)),
        verieql_timeout_seconds=float(reward_values.pop("verieql_timeout_seconds", 30)),
        verieql_bound_size=int(reward_values.pop("verieql_bound_size", 2)),
    )
    if reward_values:
        raise ValueError(f"Unknown reward settings: {sorted(reward_values)}")
    return Experiment(trainer, agent, data, reward, output, selected_algorithm)
