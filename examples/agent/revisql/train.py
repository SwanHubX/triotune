"""Train a ReViSQL-style Text-to-SQL agent with a PPO-family algorithm."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any

from triotune import PPOTrainer

if __package__:
    from .checkpoint import BestCheckpointAgentTrainingLoop
    from .config import Experiment, load_experiment
    from .data import load_rows, task_index
    from .environment import DatabaseCatalog, build_workflow
    from .reward import ReViSQLScorer, UnknownVerifier, VeriEQLVerifier
else:
    from checkpoint import BestCheckpointAgentTrainingLoop
    from config import Experiment, load_experiment
    from environment import DatabaseCatalog, build_workflow
    from reward import ReViSQLScorer, UnknownVerifier, VeriEQLVerifier

    from data import load_rows, task_index


DEFAULT_CONFIG = Path(__file__).with_name("config") / "config.yaml"


def load_data(experiment: Experiment):
    """Load the shuffled train split and deterministic validation split."""

    train_rows = load_rows(
        experiment.data.train_path,
        experiment.data.train_database_root,
        shuffle_seed=experiment.data.shuffle_seed,
        limit=experiment.data.train_limit,
    )
    validation_rows = load_rows(
        experiment.data.evaluation_path,
        # The validation slice is held out from BIRD-Platinum and therefore
        # uses BIRD Train databases. Arcwise test rows use Mini-Dev databases.
        experiment.data.train_database_root,
        splits=[experiment.data.validation_split],
        limit=experiment.data.validation_limit,
    )
    return train_rows, validation_rows


def build_catalog(experiment: Experiment, rows) -> DatabaseCatalog:
    return DatabaseCatalog(
        task_index(rows),
        timeout_seconds=experiment.reward.sql_timeout_seconds,
        observation_rows=experiment.reward.observation_rows,
        observation_cell_chars=experiment.reward.observation_cell_chars,
    )


def build_verifier(experiment: Experiment, *, require: bool):
    if not experiment.reward.shaping.use_verieql:
        return UnknownVerifier()
    verifier = VeriEQLVerifier(
        timeout_seconds=experiment.reward.verieql_timeout_seconds,
        bound_size=experiment.reward.verieql_bound_size,
    )
    if require:
        verifier.require_available()
    return verifier


async def run(experiment: Experiment) -> dict[str, Any]:
    """Own one complete remote training lifecycle and its local audit report."""

    train_rows, validation_rows = load_data(experiment)
    catalog = build_catalog(experiment, [*train_rows, *validation_rows])
    verifier = build_verifier(experiment, require=True)
    scorer = ReViSQLScorer(catalog, config=experiment.reward.shaping, verifier=verifier)
    experiment.output_dir.mkdir(parents=True, exist_ok=True)
    trainer = PPOTrainer(
        args=experiment.trainer,
        train_dataset=train_rows,
        eval_dataset=validation_rows,
    )
    loop_owns_cleanup = False
    report: dict[str, Any] = {
        "status": "failed",
        "algorithm": experiment.algorithm,
        "model": experiment.trainer.model.name,
        "train_rows": len(train_rows),
        "validation_rows": len(validation_rows),
    }
    started = time.perf_counter()
    try:
        await trainer.initialize()
        workflow = build_workflow(experiment.agent, trainer.tokenizer, catalog, scorer)
        loop = BestCheckpointAgentTrainingLoop(
            trainer,
            workflow,
            config=experiment.agent,
            best_manifest=experiment.output_dir / "best_checkpoint.json",
        )
        loop_owns_cleanup = True
        state = await loop.train()
        report.update(
            status="completed",
            global_step=state.global_step,
            optimizer_steps=state.optimizer_steps,
            final_checkpoint=state.checkpoint_path,
            best_checkpoint=loop.best_checkpoint,
            best_validation_accuracy=loop.best_accuracy,
            best_step=loop.best_step,
            metrics=state.metrics,
        )
    except BaseException as error:
        report["error"] = f"{type(error).__name__}: {error}"
        if not loop_owns_cleanup:
            await trainer.close(state="crashed", error=str(error))
        raise
    finally:
        report["elapsed_seconds"] = time.perf_counter() - started
        report_path = experiment.output_dir / "train_report.json"
        report_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        print(json.dumps({"status": report["status"], "report": str(report_path)}))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--algorithm",
        choices=("cispo", "grpo", "drgrpo", "gspo"),
        help="Override the algorithm while keeping data and rewards fixed.",
    )
    parser.add_argument("--steps", type=int, help="Override optimizer updates.")
    parser.add_argument("--epochs", type=int, help="Override training.epochs.")
    parser.add_argument(
        "--train-limit", type=int, help="Limit rows for a remote smoke run."
    )
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="Validate configuration and local assets without PyTRIO calls.",
    )
    args = parser.parse_args()
    experiment = load_experiment(
        args.config,
        algorithm=args.algorithm,
        steps=args.steps,
        epochs=args.epochs,
        train_limit=args.train_limit,
    )
    if args.check_config:
        train_rows, validation_rows = load_data(experiment)
        build_catalog(experiment, [*train_rows, *validation_rows])
        print(
            json.dumps(
                {
                    "status": "valid",
                    "algorithm": experiment.algorithm,
                    "model": experiment.trainer.model.name,
                    "train_rows": len(train_rows),
                    "validation_rows": len(validation_rows),
                    "verieql_available": VeriEQLVerifier.available(),
                },
                indent=2,
            )
        )
        return
    asyncio.run(run(experiment))


if __name__ == "__main__":
    main()
