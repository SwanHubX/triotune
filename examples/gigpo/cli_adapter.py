"""Expose the pinned WebShop example as a read-only CLI workflow factory."""

from __future__ import annotations

from pathlib import Path

from .data_prepare import cached_files
from .environment import SessionPool, WEBSHOP_REVISION, WebShopBackend, build_workflow
from .train import DEFAULT_CONFIG, load_experiment


async def webshop_workflow(
    *,
    config,
    tokenizer,
    experiment_config: str | Path = DEFAULT_CONFIG,
):
    """Build the repository WebShop environment and its pinned success verifier."""
    experiment = load_experiment(Path(experiment_config))
    files = cached_files(experiment.data)
    backend = WebShopBackend(
        experiment.source_dir,
        files,
        experiment.environment_seed,
    )
    pool = SessionPool(backend)
    try:
        workflow = build_workflow(
            config,
            tokenizer,
            pool,
            experiment.reward,
        )
    except BaseException:
        await pool.close()
        raise
    workflow.runner.environment_version = WEBSHOP_REVISION
    return workflow
