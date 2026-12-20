"""DPO training with PyTRIO clients for model execution.

Preference pairs are scored against a fixed reference sampler. PyTRIO's
``forward_backward_custom`` evaluates policy logprobs remotely, computes the
pairwise loss locally, and sends its gradients back to the training service.
"""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import pytrio as trio
from tqdm import tqdm

from ..api.cli_args import DPOConfig, _resolve_media_config_context
from ..api.client_api import call, call_async, optimizer_params
from ..api.capabilities import (
    partition_sampling_requests, validate_operation_sync, validate_image_config_capability,
)
from ..api.media import inspect_local_media_adapter, require_media_dependencies
from ..api.tokenizer_api import load_tokenizer
from ..dataset import (
    PreferenceExample,
    PromptExample,
    dataset_provenance_metadata,
    prepare_preference,
    prepare_prompt,
)
from ..utils.artifacts import RunArtifacts
from ..utils.checkpoint import (
    TrainingCheckpoint,
    save_checkpoint,
    save_checkpoint_async,
    training_limit,
)
from ..utils.dataloader import (
    iter_batches,
    iter_replayable_batches,
    iter_training_batches,
    is_sized_random_access,
    num_batches,
    planned_update_total,
    validate_iterable_replay,
)
from ..utils.lifecycle import RunReporter, first_update_step
from ..utils.metrics import MetricsAPI
from ..utils.sampler_checkpoint import SamplerCheckpoint
from ..utils.scoring import (
    score_completion,
    score_completion_async,
)
from ..utils.terminal import (
    DPO_EVAL_FIELDS,
    DPO_TRAIN_FIELDS,
    write_progress_metrics,
    write_step_progress,
)
from ..utils.token_usage import compute_sample_tokens, compute_train_tokens
from ..utils.updates import run_update, run_update_async
from .dpo.datum import build_dpo_datum
from .dpo.loss import DPOObjective, dpo_evaluation_metrics
from .dpo.state import DPOResult, DPOState


class DPOTrainer:
    """Train a PyTRIO LoRA policy from ``messages``, ``chosen``, ``rejected`` rows.

    ``model`` and optional ``ref_model`` are PyTRIO base-model IDs. With no
    ``ref_model``, the fixed reference is the unmodified base model. A custom
    reference must use the same tokenizer vocabulary as the trained model.

    eval_dataset holds replayable preference rows in the same format as training.
    DPOConfig.eval_steps schedules current-policy versus fixed-reference scoring
    between optimizer updates, without backward or optimizer calls.
    """

    def __init__(
        self,
        model: str | None = None,
        ref_model: str | None = None,
        args: DPOConfig | None = None,
        train_dataset: Iterable[Mapping[str, Any]] | None = None,
        eval_dataset: Iterable[Mapping[str, Any]] | None = None,
        *,
        lora_rank: int | None = None,
    ) -> None:
        """Create policy/reference clients and validate their token contract."""

        self.args = _resolve_media_config_context(args or DPOConfig())
        configured_model = self.args.model
        if model is None and configured_model is not None:
            model = configured_model.name
        if ref_model is None and self.args.reference is not None:
            ref_model = self.args.reference.name
        if lora_rank is None:
            lora_rank = configured_model.lora_rank if configured_model is not None else 32
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a PyTRIO base-model ID.")
        if ref_model is not None and (
            not isinstance(ref_model, str) or not ref_model.strip()
        ):
            raise ValueError("ref_model must be a PyTRIO base-model ID when provided.")
        self.model = model.strip()
        self.lora_rank = lora_rank
        self.ref_model = ref_model.strip() if ref_model is not None else self.model
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        self._checkpoint = TrainingCheckpoint(
            self.args, "dpo", train_dataset, eval_dataset,
            identity={"model": self.model, "reference": self.ref_model, "lora_rank": lora_rank},
        )
        self._sampler_checkpoint = SamplerCheckpoint.from_config(self._checkpoint.config, "dpo")
        self._checkpoint.bind_loop()
        self._artifacts = RunArtifacts(
            "dpo",
            self.args,
            model=self.model,
            lora_rank=lora_rank,
            train_dataset=self.train_dataset,
            eval_dataset=self.eval_dataset,
            metadata={"reference_model": self.ref_model},
        )
        with self._artifacts.preparing():
            self._service_client = trio.ServiceClient(**self._checkpoint.config.session_kwargs())
            image_validation = {}
            if self.args.data.media.enabled:
                for component, model_id, transport, operations in (
                    (
                        "policy",
                        self.model,
                        "training",
                        ("training", "scoring", "sampling"),
                    ),
                    ("reference", self.ref_model, "sampling", ("scoring",)),
                ):
                    capability = validate_operation_sync(self._service_client, model_id, transport)
                    image_validation[component] = validate_image_config_capability(
                        self.args,
                        capability,
                        component=component,
                        operations=operations,
                    )
                if any(
                    "unknown" in operations.values()
                    for operations in image_validation.values()
                ):
                    require_media_dependencies(component="policy")
                    model_by_component = {
                        "policy": self.model,
                        "reference": self.ref_model,
                    }
                    image_validation = {
                        component: {
                            "operations": operations,
                            **inspect_local_media_adapter(
                                model_by_component[component],
                                component=component,
                                template_name=self.args.data.template_name,
                                trust_remote_code=getattr(
                                    self.args.model, "trust_remote_code", None
                                ),
                            ),
                        }
                        for component, operations in image_validation.items()
                        if "unknown" in operations.values()
                    }
            self._training_client = self._checkpoint.create_client(self._service_client,
                base_model=self.model, rank=lora_rank, seed=self.args.seed
            )
            validate_operation_sync(self._service_client, self.ref_model, "sampling")
            self._reference_client = self._service_client.create_sampling_client(
                base_model=self.ref_model
            )
            trust_remote_code = getattr(self.args.model, "trust_remote_code", None)
            self._tokenizer = load_tokenizer(self._training_client, trust_remote_code)
            if image_validation:
                self._artifacts.metadata["image_validation"] = image_validation
            reference_tokenizer = (
                load_tokenizer(self._reference_client, trust_remote_code)
                if hasattr(self._reference_client, "get_tokenizer") else None
            )
            policy_vocab = getattr(self._tokenizer, "get_vocab", None)
            reference_vocab = getattr(reference_tokenizer, "get_vocab", None)
            if (
                callable(policy_vocab)
                and callable(reference_vocab)
                and policy_vocab() != reference_vocab()
            ):
                raise ValueError(
                    "DPO policy and reference models must use identical token-to-ID vocabularies."
                )
            self.state = DPOState()
            self._last_eval_step: int | None = None
            self._total_tokens = 0
            self._total_pairs = 0
            self._sample_input_tokens = 0
            self._sample_output_tokens = 0
            self._metrics_api = MetricsAPI.from_config(
                self.args,
                default_name=f"{self.model.rsplit('/', 1)[-1]}-dpo",
                metadata={
                    "model": self.model,
                    "ref_model": self.ref_model,
                    "lora_rank": lora_rank,
                    "dataset_provenance": dataset_provenance_metadata(
                        self.train_dataset, self.eval_dataset
                    ),
                },
                logging_steps=self.args.logging_steps,
                defer_start=True,
            )
            self._run_reporter = RunReporter(
                "dpo",
                self.args,
                model=self.model,
                lora_rank=lora_rank,
                train_dataset=self.train_dataset,
                eval_dataset=self.eval_dataset,
                reference_model=self.ref_model,
                artifacts=self._artifacts,
            )

            self._checkpoint.restore(self)

    def _ensure_run_started(self) -> None:
        """Start local artifacts, metrics, and terminal reporting idempotently."""

        paths = self._artifacts.start()
        self._checkpoint.bind_run_directory(
            paths.run_dir if paths is not None else None,
            state_dir=paths.state if paths is not None else None,
        )
        if paths is None:
            self._metrics_api.start()
        else:
            self._metrics_api.start(log_dir=str(paths.logs))
        self._artifacts.register_local(
            "metrics", self._metrics_api.history_path, kind="metrics"
        )
        self._run_reporter.start(
            state_dir=self._checkpoint.directory if self._checkpoint.enabled else None,
            metrics_path=self._metrics_api.history_path,
            artifact_paths=self._artifacts.display_paths(include_result=False),
        )

    # ------------------------------------------------------------------
    # Preference preparation and model scoring
    # ------------------------------------------------------------------

    def _preferences(
        self, rows: Sequence[Mapping[str, Any]]
    ) -> list[PreferenceExample]:
        """Validate and tokenize ordered chosen/rejected dataset rows."""

        if not rows:
            raise ValueError("A DPO step requires at least one preference pair.")
        return [
            prepare_preference(
                row,
                self._tokenizer,
                prompt_key=self.args.prompt_key,
                add_eos_token=self.args.add_eos_token,
                chat_template_kwargs=self.args.chat_template_kwargs,
                max_length=self.args.max_length,
                row_index=index,
            )
            for index, row in enumerate(rows)
        ]

    def _datums(self, pairs: Sequence[PreferenceExample]) -> list[Any]:
        """Expand every pair to chosen then rejected PyTRIO datums."""

        return [
            build_dpo_datum(pair.prompt, completion)
            for pair in pairs
            for completion in (pair.chosen, pair.rejected)
        ]

    def _scores(self, client: Any, pairs: Sequence[PreferenceExample]) -> list[float]:
        """Return completion-only sequence logprobs in pair order."""

        scores = []
        for pair in pairs:
            for completion in (pair.chosen, pair.rejected):
                # DPO uses one scalar score per response. The shared scoring
                # helper preserves token alignment; DPO owns the sequence sum.
                values = score_completion(
                    client,
                    pair.prompt,
                    completion,
                    model_input_factory=trio.ModelInput.from_ints,
                    source="Reference sampler",
                )
                scores.append(sum(values))
        return scores

    async def _scores_async(
        self, client: Any, pairs: Sequence[PreferenceExample]
    ) -> list[float]:
        """Asynchronously score all chosen/rejected sequences in one batch."""

        requests = [
            (pair.prompt, completion)
            for pair in pairs
            for completion in (pair.chosen, pair.rejected)
        ]
        values = await asyncio.gather(
            *(
                # Each request returns token-level completion scores. Reduction
                # remains below so sync and async DPO follow the same contract.
                score_completion_async(
                    client,
                    prompt,
                    completion,
                    model_input_factory=trio.ModelInput.from_ints,
                    source="Reference sampler",
                )
                for prompt, completion in requests
            )
        )
        return [sum(result) for result in values]

    def _reference_scores(self, pairs: Sequence[PreferenceExample]) -> list[float]:
        """Score preference completions under the fixed reference policy."""

        return self._scores(self._reference_client, pairs)

    async def _reference_scores_async(
        self, pairs: Sequence[PreferenceExample]
    ) -> list[float]:
        """Asynchronously score completions under the fixed reference policy."""

        return await self._scores_async(self._reference_client, pairs)

    # ------------------------------------------------------------------
    # Validation: current policy versus the fixed reference
    # ------------------------------------------------------------------

    def _evaluation_metrics(
        self,
        policy_scores: Sequence[float],
        reference_scores: Sequence[float],
    ) -> dict[str, float]:
        """Compute the actual pairwise DPO objective without accumulating gradients."""

        return dpo_evaluation_metrics(
            policy_scores,
            reference_scores,
            beta=self.args.beta,
        )

    def _evaluation_batches(
        self, dataset: Iterable[Mapping[str, Any]]
    ) -> Iterable[list[Mapping[str, Any]]]:
        """Yield preference batches using DPO evaluation limits."""

        config = self.args
        batch_size = config.eval_batch_size or config.batch_size
        yield from iter_batches(dataset, batch_size, max_batches=config.eval_max_batches)

    def _publish_evaluation(self, metrics: Mapping[str, float]) -> dict[str, float]:
        """Store DPO validation metrics without changing optimizer state."""

        values = {str(name): float(value) for name, value in metrics.items()}
        self._last_eval_step = self.state.global_step
        self.state.metrics.update(values)
        self._metrics_api.publish(values, step=self.state.global_step)
        return values

    def evaluate(
        self,
        eval_dataset: Iterable[Mapping[str, Any]] | None = None,
    ) -> dict[str, float]:
        """Evaluate current-policy preference accuracy and DPO loss."""

        dataset = eval_dataset if eval_dataset is not None else self.eval_dataset
        if dataset is None:
            raise ValueError("eval_dataset is required for evaluate().")
        policy_client = call(
            self._training_client, "save_weights_and_get_sampling_client"
        )
        totals: dict[str, float] = {}
        pairs_total = 0
        batch_size = self.args.eval_batch_size or self.args.batch_size
        progress = tqdm(
            self._evaluation_batches(dataset),
            total=num_batches(
                dataset,
                batch_size,
                max_batches=self.args.eval_max_batches,
            ),
            desc="DPO eval",
            unit="batch",
            dynamic_ncols=True,
        )
        for rows in progress:
            pairs = self._preferences(rows)
            metrics = self._evaluation_metrics(
                self._scores(policy_client, pairs), self._reference_scores(pairs)
            )
            count = len(pairs)
            for name, value in metrics.items():
                if name != "eval/pairs":
                    totals[name] = totals.get(name, 0.0) + value * count
            pairs_total += count
        if pairs_total == 0:
            raise ValueError("eval_dataset must contain at least one preference pair.")
        metrics = {
            name: value / pairs_total for name, value in totals.items()
        }
        metrics["eval/pairs"] = float(pairs_total)
        write_progress_metrics(progress, metrics, DPO_EVAL_FIELDS)
        return self._publish_evaluation(metrics)

    async def evaluate_async(
        self,
        eval_dataset: Iterable[Mapping[str, Any]] | None = None,
    ) -> dict[str, float]:
        """Asynchronous counterpart to :meth:`evaluate`."""

        dataset = eval_dataset if eval_dataset is not None else self.eval_dataset
        if dataset is None:
            raise ValueError("eval_dataset is required for evaluate_async().")
        policy_client = await call_async(
            self._training_client, "save_weights_and_get_sampling_client"
        )
        totals: dict[str, float] = {}
        pairs_total = 0
        batch_size = self.args.eval_batch_size or self.args.batch_size
        progress = tqdm(
            self._evaluation_batches(dataset),
            total=num_batches(
                dataset,
                batch_size,
                max_batches=self.args.eval_max_batches,
            ),
            desc="DPO eval",
            unit="batch",
            dynamic_ncols=True,
        )
        for rows in progress:
            pairs = self._preferences(rows)
            policy, reference = await asyncio.gather(
                self._scores_async(policy_client, pairs),
                self._reference_scores_async(pairs),
            )
            metrics = self._evaluation_metrics(policy, reference)
            count = len(pairs)
            for name, value in metrics.items():
                if name != "eval/pairs":
                    totals[name] = totals.get(name, 0.0) + value * count
            pairs_total += count
        if pairs_total == 0:
            raise ValueError("eval_dataset must contain at least one preference pair.")
        metrics = {
            name: value / pairs_total for name, value in totals.items()
        }
        metrics["eval/pairs"] = float(pairs_total)
        write_progress_metrics(progress, metrics, DPO_EVAL_FIELDS)
        return self._publish_evaluation(metrics)

    # ------------------------------------------------------------------
    # One optimizer update and training metrics
    # ------------------------------------------------------------------

    def _metrics(self, forward: Any, optim: Any) -> dict[str, float]:
        """Normalize remote metrics while excluding the custom-loss surrogate."""

        metrics = {"optim/lr": self.args.learning_rate}
        for response in (forward, optim):
            for name, value in getattr(response, "metrics", {}).items():
                # PyTRIO's custom backward reports a linear surrogate loss here,
                # while train/loss is the actual pairwise DPO objective.
                if name in {
                    "loss_sum",
                    "loss_mean",
                    "scalar/loss_sum",
                    "scalar/loss_mean",
                }:
                    continue
                if isinstance(value, (int, float)) and math.isfinite(value):
                    metrics[name] = float(value)
        if "grad_norm" in metrics:
            metrics["optim/grad_norm"] = metrics["grad_norm"]
        return metrics

    def _finish_run(self, state: str, error: str | None = None, *, flush: bool = True) -> None:
        """Close the reporting backend once and clear the owned run handle."""

        self._metrics_api.finish(state=state, error=error, flush=flush)

    def _record_metrics(self, metrics: dict[str, float], count: int) -> None:
        """Accumulate step metrics and flush at the configured interval."""

        self._metrics_api.record(
            {**metrics, "train/pairs": count},
            step=self.state.global_step,
            weights={
                name: float(count)
                for name in metrics
                if name == "train/loss"
                or name == "train/logratio_margin"
                or name.startswith(("reward/", "train/logp", "train/reference_logp"))
            },
        )

    def _flush_metrics(self) -> None:
        """Publish and clear the current DPO metric window."""

        self._metrics_api.flush(step=self.state.global_step)

    def _finish_step(
        self,
        metrics: dict[str, float],
        count: int,
        started: float,
        completed_epochs: int | None = None,
    ) -> DPOResult:
        """Publish one successful synchronous update and optional checkpoint."""

        self.state.global_step += 1
        self.state.optimizer_steps += 1
        self._total_tokens += int(metrics["data/tokens"])
        self._total_pairs += count
        if completed_epochs is not None:
            metrics["train/epoch"] = float(completed_epochs)
        elif (
            self._checkpoint.in_train_loop
            and self.train_dataset is not None
            and hasattr(self.train_dataset, "__len__")
        ):
            metrics["train/epoch"] = self.state.data_cursor / max(1, len(self.train_dataset))
        metrics.update(
            {
                "usage/train_tokens": metrics["data/tokens"],
                "usage/train_tokens_total": float(self._total_tokens),
            }
        )
        self.state.metrics = metrics
        if self.args.save_every and self.state.global_step % self.args.save_every == 0:
            save_started = time.perf_counter()
            self._save_state()
            metrics["time/save"] = time.perf_counter() - save_started
        result = DPOResult(
            self.state.global_step,
            metrics,
            count,
            self.state.checkpoint_path,
        )
        metrics["time/step"] = time.perf_counter() - started
        metrics["time/tokens_per_second"] = metrics["data/tokens"] / metrics["time/step"]
        metrics["time/pairs_per_second"] = count / metrics["time/step"]
        self._record_metrics(metrics, count)
        self._checkpoint.publish(self)
        if self._sampler_checkpoint.due(self.state.global_step):
            self.save_sampler_checkpoint()
        return result

    def save_sampler_checkpoint(self, *, final: bool = False) -> str | None:
        """Export the current policy for Playground if explicitly enabled."""
        self._checkpoint.publish(self)
        path = self._sampler_checkpoint.save(
            self._training_client, self.state, self._metrics_api, final=final
        )
        self._checkpoint.publish(self)
        return path

    async def save_sampler_checkpoint_async(self, *, final: bool = False) -> str | None:
        """Asynchronous Playground export, independent of Train checkpoints."""
        self._checkpoint.publish(self)
        path = await self._sampler_checkpoint.save_async(
            self._training_client, self.state, self._metrics_api, final=final
        )
        self._checkpoint.publish(self)
        return path

    def close(self) -> None:
        """Finalize metrics and artifacts for callers driving individual steps."""

        self._artifacts.release_reservation()
        self._finish_run("success")
        self._artifacts.finish(
            self.state,
            metrics_path=self._metrics_api.history_path,
            sampler_step=self._sampler_checkpoint.saved_step,
        )
        self._run_reporter.complete(
            self.state,
            metrics_path=self._metrics_api.history_path,
            artifact_paths=self._artifacts.display_paths(include_result=True),
            sampler_step=self._sampler_checkpoint.saved_step,
        )

    def _save_state(self, *, final: bool = False) -> str:
        """Save policy weights and optimizer state for the current step."""

        path = save_checkpoint(
            self._training_client, "dpo", self.state.global_step, config=self._checkpoint.config, final=final
        )
        self.state.checkpoint_path = path
        self._checkpoint.remote_saved(self, publish=False)
        return path

    async def _save_state_async(self, *, final: bool = False) -> str:
        """Asynchronous counterpart to :meth:`_save_state`."""

        path = await save_checkpoint_async(
            self._training_client, "dpo", self.state.global_step, config=self._checkpoint.config, final=final
        )
        self.state.checkpoint_path = path
        self._checkpoint.remote_saved(self, publish=False)
        return path

    @first_update_step("Preparing the first DPO training update", include_training=True)
    def step(
        self,
        rows: Sequence[Mapping[str, Any]],
        *,
        _completed_epochs: int | None = None,
    ) -> DPOResult:
        """Score one preference batch, backpropagate DPO loss, and optimize."""

        self._ensure_run_started()
        self._checkpoint.require_training_loop()
        started = time.perf_counter()
        pairs = self._preferences(rows)
        datums = self._datums(pairs)
        prepared = time.perf_counter()
        reference = self._reference_scores(pairs)
        referenced = time.perf_counter()
        adam = optimizer_params(
            self.args, trio.AdamParams, step=self.state.optimizer_steps + 1,
            total_steps=self._checkpoint.optimizer_horizons["actor"],
        )
        update = run_update(
            self._training_client,
            DPOObjective(reference, self.args.beta),
            datums,
            adam,
        )
        metrics = self._metrics(update.forward, update.optimizer)
        metrics["optim/lr"] = adam.learning_rate
        metrics.update({
            "data/tokens": compute_train_tokens(datums),
            "time/prepare": prepared - started,
            "time/reference": referenced - prepared,
            "time/forward_backward": update.forward_seconds,
            "time/optim": update.optimizer_seconds,
        })
        result = self._finish_step(
            metrics, len(pairs), started, _completed_epochs
        )
        self._artifacts.snapshot(
            self.state, metrics_path=self._metrics_api.history_path
        )
        self._run_reporter.log_step(
            step=self.state.global_step,
            total=planned_update_total(self.args, self.train_dataset),
            metrics=result.metrics,
            terminal=not self._checkpoint.in_train_loop,
        )
        return result

    @first_update_step("Preparing the first DPO training update", include_training=True)
    async def step_async(
        self,
        rows: Sequence[Mapping[str, Any]],
        *,
        _completed_epochs: int | None = None,
    ) -> DPOResult:
        """Asynchronous counterpart to :meth:`step`."""

        self._ensure_run_started()
        self._checkpoint.require_training_loop()
        started = time.perf_counter()
        pairs = self._preferences(rows)
        datums = self._datums(pairs)
        prepared = time.perf_counter()
        reference = await self._reference_scores_async(pairs)
        referenced = time.perf_counter()
        adam = optimizer_params(
            self.args, trio.AdamParams, step=self.state.optimizer_steps + 1,
            total_steps=self._checkpoint.optimizer_horizons["actor"],
        )
        update = await run_update_async(
            self._training_client,
            DPOObjective(reference, self.args.beta),
            datums,
            adam,
        )
        metrics = self._metrics(update.forward, update.optimizer)
        metrics["optim/lr"] = adam.learning_rate
        metrics.update({
            "data/tokens": compute_train_tokens(datums),
            "time/prepare": prepared - started,
            "time/reference": referenced - prepared,
            "time/forward_backward": update.forward_seconds,
            "time/optim": update.optimizer_seconds,
        })
        self.state.global_step += 1
        self.state.optimizer_steps += 1
        self._total_tokens += int(metrics["data/tokens"])
        self._total_pairs += len(pairs)
        if _completed_epochs is not None:
            metrics["train/epoch"] = float(_completed_epochs)
        elif (
            self._checkpoint.in_train_loop
            and self.train_dataset is not None
            and hasattr(self.train_dataset, "__len__")
        ):
            metrics["train/epoch"] = self.state.data_cursor / max(
                1, len(self.train_dataset)
            )
        metrics.update(
            {
                "usage/train_tokens": metrics["data/tokens"],
                "usage/train_tokens_total": float(self._total_tokens),
            }
        )
        self.state.metrics = metrics
        if self.args.save_every and self.state.global_step % self.args.save_every == 0:
            save_started = time.perf_counter()
            await self._save_state_async()
            metrics["time/save"] = time.perf_counter() - save_started
        result = DPOResult(
            self.state.global_step,
            metrics,
            len(pairs),
            self.state.checkpoint_path,
        )
        metrics["time/step"] = time.perf_counter() - started
        metrics["time/tokens_per_second"] = metrics["data/tokens"] / metrics["time/step"]
        metrics["time/pairs_per_second"] = len(pairs) / metrics["time/step"]
        self._record_metrics(metrics, len(pairs))
        self._checkpoint.publish(self)
        if self._sampler_checkpoint.due(self.state.global_step):
            await self.save_sampler_checkpoint_async()
        self._artifacts.snapshot(
            self.state, metrics_path=self._metrics_api.history_path
        )
        self._run_reporter.log_step(
            step=self.state.global_step,
            total=planned_update_total(self.args, self.train_dataset),
            metrics=result.metrics,
        )
        return result

    def _log_final_checkpoint(self) -> None:
        """Record the final checkpoint URI in configured metric outputs."""

        if self.state.checkpoint_path is not None:
            self._metrics_api.log_text(
                key="checkpoint/path",
                data=self.state.checkpoint_path,
                step=self.state.global_step,
            )

    def _final_sample_prompts(
        self, rows: Sequence[Mapping[str, Any]]
    ) -> list[PromptExample]:
        """Prepare at most four prompts for final qualitative sampling."""

        return [
            prepare_prompt(
                row,
                self._tokenizer,
                prompt_key=self.args.prompt_key,
                chat_template_kwargs=self.args.chat_template_kwargs,
                max_length=self.args.max_length,
                min_completion_tokens=1,
                row_index=index,
            )
            for index, row in enumerate(rows[:4])
        ]

    # ------------------------------------------------------------------
    # Final qualitative samples and run summary
    # ------------------------------------------------------------------

    def _final_sampling_params(self, prompt_length: int) -> Any:
        """Fit final generation inside the configured total token budget."""

        max_tokens = 128
        if self.args.max_length is not None:
            max_tokens = min(max_tokens, self.args.max_length - prompt_length)
        return trio.SamplingParams(max_tokens=max_tokens, seed=self.args.seed)

    def _final_sampling_batches(self, prompts: Sequence[PromptExample]):
        """Partition final sample prompts by their aggregate wire size."""
        prepared = [
            (
                prompt,
                trio.ModelInput.from_ints(prompt.tokens),
                self._final_sampling_params(len(prompt.tokens)),
            )
            for prompt in prompts
        ]
        by_params = {id(item[2]): item for item in prepared}
        requests = [(item[1], item[2], 1) for item in prepared]
        return [
            [by_params[id(request[1])] for request in batch]
            for batch in partition_sampling_requests(requests)
        ]

    def _write_final_samples(
        self, prompts: Sequence[PromptExample], responses: Sequence[Any]
    ) -> None:
        """Decode and publish current-policy responses to validation prompts."""

        texts = []
        captions = []
        input_tokens = 0
        output_tokens = 0
        for prompt, response in zip(prompts, responses, strict=True):
            if not response.sequences:
                raise ValueError("Final inference returned no sequences.")
            sequence = response.sequences[0]
            completion = sequence.text
            if completion is None:
                completion = self._tokenizer.decode(sequence.tokens, skip_special_tokens=True)
            texts.append(completion)
            captions.append(prompt.text)
            usage = compute_sample_tokens(
                response,
                prompt_tokens=len(prompt.tokens),
            )
            input_tokens += usage.input_tokens
            output_tokens += usage.output_tokens
        self._sample_input_tokens += input_tokens
        self._sample_output_tokens += output_tokens
        usage_metrics = {
            "usage/sample_input_tokens": float(input_tokens),
            "usage/sample_output_tokens": float(output_tokens),
            "usage/sample_input_tokens_total": float(self._sample_input_tokens),
            "usage/sample_output_tokens_total": float(self._sample_output_tokens),
        }
        self.state.metrics.update(usage_metrics)
        self._metrics_api.log_text(
            key="sample/text",
            data=texts,
            caption=captions,
            step=self.state.global_step,
        )

    def _log_final_samples(self, rows: Sequence[Mapping[str, Any]]) -> None:
        """Snapshot current weights and synchronously generate final samples."""

        if not self._metrics_api.enabled or not rows:
            return
        client = call(self._training_client, "save_weights_and_get_sampling_client")
        prompts = self._final_sample_prompts(rows)
        responses = []
        for batch in self._final_sampling_batches(prompts):
            responses.extend(
                call(
                    client,
                    "sample",
                    prompt=model_input,
                    num_samples=1,
                    sampling_params=params,
                )
                for _, model_input, params in batch
            )
        self._write_final_samples(prompts, responses)

    async def _log_final_samples_async(self, rows: Sequence[Mapping[str, Any]]) -> None:
        """Asynchronously generate final samples from a current-policy snapshot."""

        if not self._metrics_api.enabled or not rows:
            return
        client = await call_async(self._training_client, "save_weights_and_get_sampling_client")
        prompts = self._final_sample_prompts(rows)
        responses = []
        for batch in self._final_sampling_batches(prompts):
            responses.extend(
                await asyncio.gather(
                    *(
                        call_async(
                            client,
                            "sample",
                            prompt=model_input,
                            num_samples=1,
                            sampling_params=params,
                        )
                        for _, model_input, params in batch
                    )
                )
            )
        self._write_final_samples(prompts, responses)

    def _log_training_summary(self, started: float) -> None:
        """Record whole-run throughput after at least one successful update."""

        if not self.state.global_step:
            return
        elapsed = time.perf_counter() - started
        summary = {
            "time/train_runtime": elapsed,
            "time/train_steps_per_second": self.state.global_step / elapsed,
            "time/train_tokens_per_second": self._total_tokens / elapsed,
            "time/train_pairs_per_second": self._total_pairs / elapsed,
            "data/total_tokens": self._total_tokens,
            "data/total_pairs": self._total_pairs,
            "usage/train_tokens_total": self._total_tokens,
            "usage/sample_input_tokens": self._sample_input_tokens,
            "usage/sample_output_tokens": self._sample_output_tokens,
            "usage/sample_input_tokens_total": self._sample_input_tokens,
            "usage/sample_output_tokens_total": self._sample_output_tokens,
        }
        self.state.metrics.update(summary)
        self._metrics_api.publish(summary, step=self.state.global_step)

    # ------------------------------------------------------------------
    # Full dataset training
    # ------------------------------------------------------------------

    def train(self, *, stop_after_step: int | None = None) -> DPOState:
        """Train through the configured dataset epoch or update target."""

        with self._artifacts.preparing():
            if self.train_dataset is None:
                raise ValueError("train_dataset is required for train().")
            if (
                hasattr(self.train_dataset, "__len__")
                and len(self.train_dataset) == 0
                and (self.args.epochs is not None or self.args.max_steps is not None)
            ):
                raise ValueError("DPO training dataset is empty.")
            stream_replay = validate_iterable_replay(
                self.train_dataset,
                epochs=self.args.epochs,
                max_steps=self.args.max_steps,
                state=self.state,
                checkpoint_enabled=self._checkpoint.enabled,
                stop_after_step=stop_after_step,
                algorithm="DPO",
            )
            started = time.perf_counter()
            limit, paused = training_limit(self.args, self.state.global_step, stop_after_step)
            self._ensure_run_started()
        self._checkpoint.begin()
        self._checkpoint.in_train_loop = True
        if is_sized_random_access(self.train_dataset) and len(self.train_dataset) > 0:
            batches = iter_training_batches(self.train_dataset, self.args.batch_size, self.state.data_cursor)
        elif stream_replay:
            batches = iter_replayable_batches(
                self.train_dataset, self.args.batch_size, epochs=self.args.epochs
            )
        else:
            batches = iter_batches(self._checkpoint.rows(self), self.args.batch_size)
        progress = tqdm(
            total=planned_update_total(self.args, self.train_dataset),
            initial=self.state.global_step,
            desc="DPO train",
            unit="step",
            dynamic_ncols=True,
            leave=False,
        )
        last_rows: list[Mapping[str, Any]] = []
        try:
            if (
                self._checkpoint.evaluation_due(self, self._last_eval_step)
            ):
                self.evaluate()
            while (
                (limit is None or self.state.global_step < limit)
                and (
                    stream_replay
                    or self.args.epochs is None
                    or self.state.data_cursor < self.args.epochs * len(self.train_dataset)
                )
                and (
                    self.args.epochs is not None
                    or self.args.max_steps is not None
                    or not hasattr(self.train_dataset, "__len__")
                    or len(self.train_dataset) == 0
                    or self.state.data_cursor < len(self.train_dataset)
                )
            ):
                item = next(batches, None)
                if item is None:
                    break
                completed_epochs = None
                if hasattr(item, "completed_epochs"):
                    rows = item.rows
                    end_cursor = item.end_cursor
                    completed_epochs = item.completed_epochs
                    previous_cursor = self.state.data_cursor
                    self.state.data_cursor = end_cursor
                elif isinstance(item, tuple) and len(item) == 3:
                    rows, end_cursor, _ = item
                    previous_cursor = self.state.data_cursor
                    self.state.data_cursor = end_cursor
                else:
                    rows = item
                    previous_cursor = None
                try:
                    result = self.step(rows, _completed_epochs=completed_epochs)
                except BaseException:
                    if previous_cursor is not None:
                        self.state.data_cursor = previous_cursor
                    raise
                last_rows = rows
                progress.update(1)
                write_step_progress(
                    progress,
                    result.metrics,
                    DPO_TRAIN_FIELDS,
                    log_callback=self._run_reporter.log_step,
                )
                if (
                    self.eval_dataset is not None
                    and self.args.eval_steps > 0
                    and self.state.global_step % self.args.eval_steps == 0
                    and self._last_eval_step != self.state.global_step
                ):
                    self.evaluate()
                    self._checkpoint.publish(self)
            if (
                not stream_replay
                and not hasattr(self.train_dataset, "__getitem__")
                and self.args.epochs is None
                and self.args.max_steps is not None
                and self.state.global_step < self.args.max_steps
            ):
                raise ValueError(
                    "DPO reached the end of a non-indexed dataset before max_steps: "
                    f"target {self.args.max_steps}, completed {self.state.global_step}. "
                    "Use a replayable sized dataset to cycle training rows."
                )
            if stream_replay and self.args.epochs is not None and self.state.metrics.get("train/epoch", 0) >= self.args.epochs:
                paused = False
            elif not stream_replay and self.args.epochs is not None and self.state.data_cursor >= self.args.epochs * len(self.train_dataset):
                paused = False
            if self._checkpoint.needs_train_save(self.state.global_step):
                self._save_state(final=not paused)
            if (
                self.eval_dataset is not None
                and not paused
                and self.args.eval_after_train
                and self._last_eval_step != self.state.global_step
            ):
                self.evaluate()
            if not paused:
                self._flush_metrics()
            self._log_final_checkpoint()
            if not paused:
                self._log_final_samples(last_rows)
            self._log_training_summary(started)
            if not paused and self._checkpoint.needs_final_export(self):
                self.save_sampler_checkpoint(final=True)
            if self.state.checkpoint_path is not None:
                self._checkpoint.publish(self)
        except BaseException as error:
            self._finish_run("crashed", str(error))
            self._artifacts.fail_safely(
                error,
                self.state,
                metrics_path=self._metrics_api.history_path,
            )
            progress.close()
            self._run_reporter.failed(
                error,
                self.state,
                metrics_path=self._metrics_api.history_path,
                artifact_paths=self._artifacts.display_paths(include_result=True),
            )
            raise
        else:
            self._finish_run("success", flush=not paused)
        finally:
            self._checkpoint.end()
            progress.close()
        self._artifacts.finish(
            self.state,
            status="paused" if paused else "success",
            metrics_path=self._metrics_api.history_path,
            sampler_step=self._sampler_checkpoint.saved_step,
        )
        self._run_reporter.complete(
            self.state,
            paused=paused,
            metrics_path=self._metrics_api.history_path,
            artifact_paths=self._artifacts.display_paths(include_result=True),
            sampler_step=self._sampler_checkpoint.saved_step,
        )
        return self.state

    async def train_async(self, *, stop_after_step: int | None = None) -> DPOState:
        """Train asynchronously through the configured training target."""

        with self._artifacts.preparing():
            if self.train_dataset is None:
                raise ValueError("train_dataset is required for train_async().")
            if (
                hasattr(self.train_dataset, "__len__")
                and len(self.train_dataset) == 0
                and (self.args.epochs is not None or self.args.max_steps is not None)
            ):
                raise ValueError("DPO training dataset is empty.")
            stream_replay = validate_iterable_replay(
                self.train_dataset,
                epochs=self.args.epochs,
                max_steps=self.args.max_steps,
                state=self.state,
                checkpoint_enabled=self._checkpoint.enabled,
                stop_after_step=stop_after_step,
                algorithm="DPO",
            )
            started = time.perf_counter()
            limit, paused = training_limit(self.args, self.state.global_step, stop_after_step)
            self._ensure_run_started()
        self._checkpoint.begin()
        self._checkpoint.in_train_loop = True
        if is_sized_random_access(self.train_dataset) and len(self.train_dataset) > 0:
            batches = iter_training_batches(self.train_dataset, self.args.batch_size, self.state.data_cursor)
        elif stream_replay:
            batches = iter_replayable_batches(
                self.train_dataset, self.args.batch_size, epochs=self.args.epochs
            )
        else:
            batches = iter_batches(self._checkpoint.rows(self), self.args.batch_size)
        progress = tqdm(
            total=planned_update_total(self.args, self.train_dataset),
            initial=self.state.global_step,
            desc="DPO train",
            unit="step",
            dynamic_ncols=True,
            leave=False,
        )
        last_rows: list[Mapping[str, Any]] = []
        try:
            if (
                self._checkpoint.evaluation_due(self, self._last_eval_step)
            ):
                await self.evaluate_async()
            while (
                (limit is None or self.state.global_step < limit)
                and (stream_replay or self.args.epochs is None or self.state.data_cursor < self.args.epochs * len(self.train_dataset))
                and (
                    self.args.epochs is not None
                    or self.args.max_steps is not None
                    or not hasattr(self.train_dataset, "__len__")
                    or len(self.train_dataset) == 0
                    or self.state.data_cursor < len(self.train_dataset)
                )
            ):
                item = next(batches, None)
                if item is None:
                    break
                completed_epochs = None
                if hasattr(item, "completed_epochs"):
                    rows = item.rows
                    end_cursor = item.end_cursor
                    completed_epochs = item.completed_epochs
                    previous_cursor = self.state.data_cursor
                    self.state.data_cursor = end_cursor
                elif isinstance(item, tuple) and len(item) == 3:
                    rows, end_cursor, _ = item
                    previous_cursor = self.state.data_cursor
                    self.state.data_cursor = end_cursor
                else:
                    rows = item
                    previous_cursor = None
                try:
                    result = await self.step_async(
                        rows, _completed_epochs=completed_epochs
                    )
                except BaseException:
                    if previous_cursor is not None:
                        self.state.data_cursor = previous_cursor
                    raise
                last_rows = rows
                progress.update(1)
                write_step_progress(
                    progress,
                    result.metrics,
                    DPO_TRAIN_FIELDS,
                    log_callback=self._run_reporter.log_step,
                )
                if (
                    self.eval_dataset is not None
                    and self.args.eval_steps > 0
                    and self.state.global_step % self.args.eval_steps == 0
                    and self._last_eval_step != self.state.global_step
                ):
                    await self.evaluate_async()
                    self._checkpoint.publish(self)
            if (
                not stream_replay
                and not hasattr(self.train_dataset, "__getitem__")
                and self.args.epochs is None
                and self.args.max_steps is not None
                and self.state.global_step < self.args.max_steps
            ):
                raise ValueError(
                    "DPO reached the end of a non-indexed dataset before max_steps: "
                    f"target {self.args.max_steps}, completed {self.state.global_step}. "
                    "Use a replayable sized dataset to cycle training rows."
                )
            if stream_replay and self.args.epochs is not None and self.state.metrics.get("train/epoch", 0) >= self.args.epochs:
                paused = False
            elif not stream_replay and self.args.epochs is not None and self.state.data_cursor >= self.args.epochs * len(self.train_dataset):
                paused = False
            if self._checkpoint.needs_train_save(self.state.global_step):
                await self._save_state_async(final=not paused)
            if (
                self.eval_dataset is not None
                and not paused
                and self.args.eval_after_train
                and self._last_eval_step != self.state.global_step
            ):
                await self.evaluate_async()
            if not paused:
                self._flush_metrics()
            self._log_final_checkpoint()
            if not paused:
                await self._log_final_samples_async(last_rows)
            self._log_training_summary(started)
            if not paused and self._checkpoint.needs_final_export(self):
                await self.save_sampler_checkpoint_async(final=True)
            if self.state.checkpoint_path is not None:
                self._checkpoint.publish(self)
        except BaseException as error:
            self._finish_run("crashed", str(error))
            self._artifacts.fail_safely(
                error,
                self.state,
                metrics_path=self._metrics_api.history_path,
            )
            progress.close()
            self._run_reporter.failed(
                error,
                self.state,
                metrics_path=self._metrics_api.history_path,
                artifact_paths=self._artifacts.display_paths(include_result=True),
            )
            raise
        else:
            self._finish_run("success", flush=not paused)
        finally:
            self._checkpoint.end()
            progress.close()
        self._artifacts.finish(
            self.state,
            status="paused" if paused else "success",
            metrics_path=self._metrics_api.history_path,
            sampler_step=self._sampler_checkpoint.saved_step,
        )
        self._run_reporter.complete(
            self.state,
            paused=paused,
            metrics_path=self._metrics_api.history_path,
            artifact_paths=self._artifacts.display_paths(include_result=True),
            sampler_step=self._sampler_checkpoint.saved_step,
        )
        return self.state
