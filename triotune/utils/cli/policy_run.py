"""Execute standalone runs with streamed predictions and shared policy ownership."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
from contextlib import AsyncExitStack, contextmanager
from dataclasses import asdict, replace
from pathlib import Path

from ...dataset.prompt import render_prompt
from .policy_data import load_policy_rows
from .eval_benchmarks import TEXT_BENCHMARKS
from .evaluators import build_evaluator
from .policy_output import PolicyOutput, SuiteOutput
from .policy_runtime import open_policy


class _BenchmarkError(Exception):
    """Identify a data or scoring failure owned by one benchmark."""


@contextmanager
def _benchmark_errors(enabled):
    try:
        yield
    except Exception as error:
        if not enabled:
            raise
        raise _BenchmarkError(type(error).__name__) from error


async def _run_text(config, rows, policy, output, evaluator=None, *, continue_on_error=False):
    # Check tokenizer compatibility for every selected row before any SDK
    # sampling request or evaluation call. Report the source on template errors.
    rendered = []
    for item in rows:
        output.position = item.location
        with _benchmark_errors(continue_on_error):
            rendered.append(
                render_prompt(
                    item.prompt,
                    policy.tokenizer,
                    chat_template_kwargs=config.sampling.chat_template_kwargs,
                )
            )
    output.meta["seed_rule"] = "sampling.seed + zero-based input position; one request per input"
    sampling = asdict(config.sampling)
    for index, (item, prompt) in enumerate(zip(rows, rendered, strict=True)):
        output.position = item.location
        seed = None if config.sampling.seed is None else config.sampling.seed + index
        sample = await policy.sample_text(prompt.tokens, seed=seed)
        record = {
            "id": item.id, "input": item.original, "generations": [asdict(g) for g in sample.generations],
            "model": vars(config.model), "snapshot_id": policy.snapshot_id,
            "sampling": sampling | {"seed": seed}, "status": "completed",
        }
        if sample.usage:
            record["usage"] = sample.usage
        if evaluator is not None:
            with _benchmark_errors(continue_on_error):
                scores = evaluator.score(item, sample.generations)
                if inspect.isawaitable(scores):
                    scores = await scores
                if (
                    not isinstance(scores, list)
                    or len(scores) != len(sample.generations)
                    or any(not isinstance(score, dict) for score in scores)
                ):
                    raise TypeError("Evaluator score() must return one object per generation.")
                if continue_on_error:
                    json.dumps(scores, allow_nan=False)
            record["scores"] = scores
            record["reference"] = scores[0].get("reference") if scores else None
        output.prediction(record)
    if evaluator is not None:
        with _benchmark_errors(continue_on_error):
            metrics = evaluator.metrics()
            if inspect.isawaitable(metrics):
                metrics = await metrics
            if not isinstance(metrics, dict):
                raise TypeError("Evaluator metrics() must return a mapping.")
            json.dumps(metrics, allow_nan=False)
        output.metrics = metrics
    output.position = None


async def _run_agent(config, rows, policy, output, *, evaluate):
    """Collect Agent episodes through a workflow without creating a trainer."""
    from ...agentrl.runtime.sampling import SamplingSnapshot
    from ...agentrl.training.evaluation import evaluation_metrics
    from ...agentrl.types import SYSTEM_STATUSES
    from ...cli.agent import build_workflow
    from .policy_runtime import enable_cli_sync, own_workflow, owned_resources

    attempts = config.episodes_per_task
    output.meta["seed_rule"] = (
        "base seed + (input index * episodes_per_task + episode index) "
        "* max_turns; turns increment their episode seed"
    )
    if evaluate and max(config.agent.evaluation.pass_ks) > attempts:
        raise ValueError("Agent evaluation pass_k cannot exceed episodes_per_task.")
    source_rows = {item.id: item for item in rows}
    async with owned_resources() as own:
        workflow = own_workflow(
            await build_workflow(config.workflow, config.agent, policy.tokenizer),
            own,
        )
        enable_cli_sync(workflow)
        scoring_runner = workflow.runner
        visited_runners = set()
        while scoring_runner is not None and id(scoring_runner) not in visited_runners:
            visited_runners.add(id(scoring_runner))
            if hasattr(scoring_runner, "scorer"):
                break
            scoring_runner = getattr(scoring_runner, "runner", None)
        scorer = getattr(scoring_runner, "scorer", None)
        if evaluate and not (
            callable(scorer) or callable(getattr(scorer, "score", None))
        ):
            raise ValueError("Agent evaluation requires a workflow scorer or verifier.")
        runner = workflow.runner
        environment_version = None
        while runner is not None:
            environment_version = (
                getattr(runner, "environment_version", None)
                or getattr(runner, "revision", None)
            )
            pool = getattr(runner, "pool", None)
            backend = getattr(pool, "backend", None)
            environment_version = (
                environment_version
                or getattr(backend, "environment_version", None)
                or getattr(backend, "revision", None)
            )
            if environment_version is not None:
                break
            runner = getattr(runner, "runner", None)
        if not evaluate:
            if hasattr(runner, "scorer"):
                runner.scorer = None
        elif not callable(getattr(workflow.runner, "run", None)):
            raise TypeError("Agent workflow must expose an episode runner.")
        episode_rows = [item.row for item in rows]
        batch = await workflow.collect(
            episode_rows,
            policy.snapshot(config.agent.stop),
            n_samples=attempts,
            seed=config.sampling.seed,
            is_eval=True,
            strict=False,
            log_episodes=False,
            export_trajectories=False,
            score_episodes=evaluate,
        )
        if getattr(config, "benchmark", None) == "webshop":
            if not environment_version:
                raise ValueError(
                    "WebShop workflow must expose its pinned environment_version or revision."
                )
            for episode in batch.episodes:
                if episode.status in SYSTEM_STATUSES:
                    continue
                score = episode.score
                if score is None or "task_score" not in score.components:
                    raise ValueError(
                        "WebShop workflow scores must include the official task_score component."
                    )
                task_score = score.components["task_score"]
                expected_success = episode.status == "completed" and task_score == 1.0
                if score.success != expected_success:
                    raise ValueError(
                        "WebShop success must mean a completed episode with task_score == 1."
                    )
        output.meta["agent"] = {
            "benchmark": getattr(config, "benchmark", None),
            "workflow": config.workflow,
            "runner": f"{type(workflow.runner).__module__}.{type(workflow.runner).__qualname__}",
            "episodes_per_task": attempts,
            "environment_version": environment_version,
        }
        for episode in batch.episodes:
            item = source_rows.get(str(episode.task_id))
            output.position = item.location if item is not None else episode.task_id
            record = {
                "task_id": episode.task_id,
                "input": None if item is None else item.original,
                "episode": asdict(episode),
                "model": vars(config.model),
                "snapshot_id": policy.snapshot_id,
                "status": episode.status,
            }
            output.prediction(record, failed=episode.status in SYSTEM_STATUSES)
        if evaluate:
            metrics = batch.metrics(prefix="eval/agent")
            metrics.update(
                evaluation_metrics(
                    batch.episodes,
                    pass_ks=config.agent.evaluation.pass_ks,
                )
            )
            if getattr(config, "benchmark", None) == "webshop":
                task_scores = [
                    episode.score.components["task_score"]
                    for episode in batch.episodes
                    if episode.score is not None
                    and "task_score" in episode.score.components
                ]
                metrics["eval/webshop/episodes"] = float(len(batch.episodes))
                metrics["eval/webshop/scored_episodes"] = float(len(task_scores))
                metrics["eval/webshop/task_score_mean"] = (
                    sum(task_scores) / len(task_scores) if task_scores else 0.0
                )
                metrics["eval/webshop/task_success_rate"] = metrics[
                    "eval/agent/pass@1"
                ]
                metrics["eval/webshop/environment_version"] = environment_version
            output.metrics = metrics
    output.position = None


def _prepare(config, output, rows, provenance, evaluator_factory):
    if provenance is not None:
        dataset_metadata = asdict(provenance)
        source_path = Path(provenance.dataset_id).expanduser()
        if source_path.is_file():
            digest = hashlib.sha256()
            with source_path.open("rb") as source:
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(chunk)
            dataset_metadata["sha256"] = digest.hexdigest()
        output.meta["dataset"] = dataset_metadata
    output.meta["sampling"] = asdict(config.sampling)
    evaluator = None if evaluator_factory is None else evaluator_factory(rows, output)
    if evaluator is not None:
        output.meta["evaluator"] = {
            "name": (
                f"{type(evaluator).__module__}.{type(evaluator).__qualname__}"
            ),
            "version": getattr(evaluator, "version", None),
        }
    if config.task_type == "agent":
        from .policy_data import validate_agent_prompts

        validate_agent_prompts(rows, config.agent)
    return rows, evaluator


async def _run_with_policy(config, output, policy, rows, evaluator, *, evaluate, continue_on_error=False):
    output.meta["snapshot_id"] = policy.snapshot_id
    output.meta["tokenizer"] = policy.tokenizer_identity()
    output.meta["model"] = vars(config.model)
    if config.task_type == "agent":
        await _run_agent(config, rows, policy, output, evaluate=evaluate)
    else:
        await _run_text(config, rows, policy, output, evaluator, continue_on_error=continue_on_error)


async def _execute(config, output, prompt, evaluator_factory, evaluate):
    rows, provenance = load_policy_rows(config, prompt=prompt)
    rows, evaluator = _prepare(config, output, rows, provenance, evaluator_factory)
    async with open_policy(config.model, config.sampling) as policy:
        await _run_with_policy(config, output, policy, rows, evaluator, evaluate=evaluate)


async def _prepare_evaluation(item, writer):
    config = item.config
    spec = TEXT_BENCHMARKS.get(config.benchmark)
    if spec is not None and spec.prompt_version is not None:
        writer.meta["prompt_version"] = (
            f"{config.benchmark}_few_shot_v1" if item.few_shot else spec.prompt_version
        )

    def evaluator_factory(rows, _):
        options = dict(config.evaluation.settings)
        if config.evaluation.reference_key is not None:
            options["reference_key"] = config.evaluation.reference_key
        return build_evaluator(config.evaluation.evaluator, rows, settings=options)

    preparation = asyncio.create_task(asyncio.to_thread(_load_evaluation_rows, item, spec))
    try:
        rows, provenance, metadata = await asyncio.shield(preparation)
    except asyncio.CancelledError:
        # Let the background dataset load finish before unwinding the run.
        await asyncio.gather(preparation, return_exceptions=True)
        raise
    factory = evaluator_factory if config.evaluation is not None else None
    metadata["selected_rows_sha256"] = hashlib.sha256(
        json.dumps(
            [{"id": row.id, "input": row.original} for row in rows],
            sort_keys=True, ensure_ascii=False, allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()
    metadata["selected_ids"] = [row.id for row in rows]
    writer.meta.update(metadata)
    rows, evaluator = _prepare(config, writer, rows, provenance, factory)
    if config.benchmark in ("humaneval", "mbpp"):
        await evaluator.preflight()
    return rows, evaluator


def _load_evaluation_rows(item, spec):
    config = item.config
    adapter = spec.adapt_row if spec is not None else None

    def load(dataset):
        return load_policy_rows(
            replace(config, dataset=dataset), registry=item.registry, adapt_row=adapter,
            scoped_ids=adapter is not None,
        )

    if not item.subsets and not item.few_shot:
        dataset = config.dataset
        metadata = {}
        if config.benchmark == "tabmwp":
            from .eval_assets import TABMWP_ASSET, prepare_tabmwp

            dataset = replace(dataset, source=str(prepare_tabmwp(dataset.loader_options.get("cache_dir"))))
            metadata["asset"] = TABMWP_ASSET
        rows, source = load(dataset)
        return rows, source, metadata

    rows, coverage, examples, sources = [], {}, {}, []
    remaining = config.dataset.sample
    for subset in item.subsets or (config.dataset.subset,):
        if remaining == 0:
            coverage[subset] = 0
            continue
        dataset = replace(config.dataset, subset=subset, sample=remaining)
        selected, source = load(dataset)
        sources.append(asdict(source))
        coverage[subset] = len(selected)
        if remaining is not None:
            remaining -= len(selected)
        if item.few_shot:
            # Read examples from a separate split. Group the aggregate MMLU
            # split by subject before matching the requested number of shots.
            candidates, example_source = load(replace(dataset, split=spec.example_split, sample=None))
            groups = {}
            for example in candidates:
                groups.setdefault(example.row["subject"], []).append(example)
            target_prompts = {example.prompt for example in selected}
            target_ids = {
                example.id for example in selected
            }
            chosen = {}
            for target in selected:
                group = target.row["subject"]
                if group not in chosen:
                    distinct = {}
                    for example in groups.get(group, []):
                        if example.prompt not in target_prompts and example.id not in target_ids:
                            distinct.setdefault(example.prompt, example)
                    chosen[group] = list(distinct.values())[:item.few_shot]
                    if len(chosen[group]) != item.few_shot:
                        raise ValueError(f"Not enough independent examples for {config.benchmark}/{group}.")
                shots = chosen[group]
                prefix = "\n\n".join(
                    f"{example.prompt}\nAnswer: {example.row[spec.reference_key]}"
                    for example in shots
                )
                rows.append(replace(target, prompt=f"{prefix}\n\n{target.prompt}"))
            examples[subset] = {
                "source": asdict(example_source),
                "groups": {group: [example.id for example in shots] for group, shots in chosen.items()},
            }
        else:
            rows.extend(selected)
    metadata = {"subset_coverage": coverage, "dataset_sources": sources}
    if examples:
        metadata["few_shot_examples"] = examples
    return rows, None, metadata


async def run_evaluation(items, rendered):
    """Run each evaluation with its own output and one shared sampling session."""
    first = items[0].config
    if len(items) == 1:
        item = items[0]
        with PolicyOutput(first, item.rendered, evaluate=True).open() as writer:
            rows, evaluator = await _prepare_evaluation(item, writer)
            async with open_policy(first.model, first.sampling) as policy:
                await _run_with_policy(first, writer, policy, rows, evaluator, evaluate=True)
        metrics = {item.name: writer.metrics} if writer.metrics is not None else {}
        return writer.meta["status"], {item.name: writer.summary()}, metrics

    suite = SuiteOutput(Path(first.output_dir).parent, first, items, rendered)
    with suite.open():
        async with AsyncExitStack() as resources:
            policy = None
            for item in items:
                recoverable = (_BenchmarkError,) if item.continue_on_error else ()
                with suite.item(item, recoverable=recoverable) as writer:
                    with _benchmark_errors(item.continue_on_error):
                        rows, evaluator = await _prepare_evaluation(item, writer)
                    if policy is None:
                        policy = await resources.enter_async_context(open_policy(first.model, first.sampling))
                    await _run_with_policy(
                        item.config, writer, policy, rows, evaluator,
                        evaluate=True, continue_on_error=item.continue_on_error,
                    )
    return suite.run["status"], suite.results, suite.metrics


def run_policy_command(config, rendered, *, evaluate=False, prompt=None, output=None,
                       evaluator_factory=None):
    """Own output, dataset preflight, policy loading and terminal status."""
    with PolicyOutput(config, rendered, output=output, evaluate=evaluate).open() as writer:
        asyncio.run(_execute(config, writer, prompt, evaluator_factory, evaluate))
    return int(bool(writer.meta["failed"]))
