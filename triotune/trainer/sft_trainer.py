"""Text and image SFT trainer using PyTRIO's remote cross-entropy loss."""

from __future__ import annotations

import asyncio
import copy
import math
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from typing import Any

import pytrio as trio
from tqdm import tqdm

from ..api.cli_args import SFTConfig, _resolve_media_config_context
from ..api.client_api import optimizer_params, submit_async, wait_async
from ..api.capabilities import (
    validate_image_config_capability, validate_image_operation, validate_operation_sync,
)
from ..api.media import inspect_local_media_adapter, require_media_dependencies
from ..api.loss_api import BuiltinPyTrioObjective, LossSpec
from ..api.tokenizer_api import load_tokenizer, tokenizer_resource_id
from ..dataset import (
    ImageSupervisedExample,
    SupervisedExample,
    dataset_provenance_metadata,
    prepare_sft,
)
from ..template import select_template
from ..utils.artifacts import RunArtifacts
from ..utils.checkpoint import (
    TrainingCheckpoint,
    checkpoint_path,
    save_checkpoint_async,
    train_checkpoint_kwargs,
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
from ..utils.datums import causal_datum
from ..utils.lifecycle import FirstUpdateStatus, RunReporter, first_update_step
from ..utils.metrics import MetricsAPI
from ..utils.sampler_checkpoint import SamplerCheckpoint
from ..utils.terminal import (
    SFT_EVAL_FIELDS,
    SFT_TRAIN_FIELDS,
    write_progress_metrics,
    write_step_progress,
)
from ..utils.token_usage import compute_target_tokens, compute_train_tokens
from .sft.state import SFTState


class SFTTrainer:
    """Train a PyTRIO LoRA model from supported supervised dataset rows.

    Prompt-completion rows train on the completion by default; other rows train
    on all next tokens. Input rows may contain text, messages, a
    prompt/completion pair, or pre-tokenized IDs. ``assistant_only_loss``
    requires a chat template that returns assistant token masks. Image rows
    are detected automatically and need a compatible native processor; real image chunks
    are retained and image targets are masked. Packing is unsupported. Public
    training methods are coroutines.

    eval_dataset contains held-out rows in the same format as train_dataset.
    It must be replayable for periodic evaluation. SFTConfig.eval_steps counts
    completed optimizer updates; evaluation drains outstanding training batches
    and runs forward only, leaving optimizer state and global_step unchanged.
    """

    @classmethod
    def from_config(cls, args: SFTConfig, **kwargs) -> SFTTrainer:
        """Load configured dataset sources and construct a trainer in one call."""

        from ..dataset import load_dataset_bundle

        if not isinstance(args, SFTConfig):
            raise TypeError("args must be an SFTConfig.")
        if any(name in kwargs for name in ("train_dataset", "eval_dataset")):
            raise ValueError(
                "from_config() owns train_dataset and eval_dataset; construct SFTTrainer directly "
                "to inject in-memory rows."
            )
        bundle = load_dataset_bundle(args.data, seed=args.training.seed)
        if bundle.train is None:
            raise ValueError("data.train_dataset must contain at least one source.")
        trainer = cls(
            args=args,
            train_dataset=bundle.train,
            eval_dataset=bundle.validation,
            **kwargs,
        )
        trainer.test_dataset = bundle.test
        trainer.dataset_bundle = bundle
        return trainer

    def __init__(
        self,
        model: str | None = None,
        args: SFTConfig | None = None,
        train_dataset: Iterable[Mapping[str, Any]] | None = None,
        eval_dataset: Iterable[Mapping[str, Any]] | None = None,
        *,
        lora_rank: int | None = None,
        template_name: str | None = None,
        processor: Any = None,
    ) -> None:
        """Create the remote training client and local pipeline state."""

        self.args = _resolve_media_config_context(args or SFTConfig())
        if template_name is not None:
            # Record overrides in run/checkpoint configuration without changing
            # a caller's reusable config or its original data module.
            self.args = copy.copy(self.args)
            self.args.data = replace(self.args.data, template_name=template_name)
        configured_model = self.args.model
        if model is None and configured_model is not None:
            model = configured_model.name
        if lora_rank is None:
            lora_rank = configured_model.lora_rank if configured_model is not None else 32
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a PyTRIO base-model ID.")
        self.model = model.strip()
        self.lora_rank = lora_rank
        if self.args.data.media.enabled and (
            self.args.checkpoint.state_dir or self.args.checkpoint.resume_from
        ):
            # Row JSON identity cannot detect changed files/URL content, and
            # runtime bytes/PIL/ModelInput objects have no resumable identity.
            # Reject before reading a manifest, serializing rows or allocating
            # remote resources; ordinary remote saves remain available.
            raise ValueError(
                "Image SFT checkpoint recovery is not supported: media.enabled=True "
                "cannot be combined with checkpoint.state_dir or checkpoint.resume_from "
                "(manifest or Train URI). Image source content is not verified on resume. "
                "Remote checkpoint saves and checkpoint.weights_from initialization "
                "remain available; weights_from starts a new run."
            )
        from ..dataset.load import load_rows
        # Establish source indices before batching so Python and file-backed
        # rows retain useful locations even in later batches and epochs.
        self.train_dataset = (
            load_rows(train_dataset, base_dir=self.args.data.media.base_dir)
            if train_dataset is not None else None
        )
        self.eval_dataset = (
            load_rows(eval_dataset, base_dir=self.args.data.media.base_dir)
            if eval_dataset is not None else None
        )
        self._checkpoint = TrainingCheckpoint(
            self.args, "sft", train_dataset, eval_dataset,
            identity={"model": self.model, "lora_rank": lora_rank},
        )
        self._sampler_checkpoint = SamplerCheckpoint.from_config(self._checkpoint.config, "sft")
        self._checkpoint.bind_loop()
        self._artifacts = RunArtifacts(
            "sft",
            self.args,
            model=self.model,
            lora_rank=lora_rank,
            train_dataset=self.train_dataset,
            eval_dataset=self.eval_dataset,
        )
        if self.args.data.media.enabled:
            self._artifacts.metadata["image_checkpoint_resume"] = {
                "status": "unsupported",
                "reason": "Image source content is not verified on resume.",
            }
        with self._artifacts.preparing():
            service = trio.ServiceClient(**self._checkpoint.config.session_kwargs())
            self._media_service = service
            self._image_input_validated = False
            image_statuses = {}
            if self.args.data.media.enabled:
                capability = validate_operation_sync(service, self.model, "training")
                image_statuses = validate_image_config_capability(
                    self.args, capability, component="actor", operations=("training",)
                )
                if "unknown" in image_statuses.values() and processor is None:
                    require_media_dependencies(component="actor")
                    self._artifacts.metadata["image_validation"] = {
                        "actor": {
                            "operations": image_statuses,
                            **inspect_local_media_adapter(
                                self.model,
                                component="actor",
                                template_name=self.args.data.template_name,
                                processor_model_id=self.args.data.media.processor_model_id,
                                trust_remote_code=getattr(
                                    self.args.model, "trust_remote_code", None
                                ),
                            ),
                        }
                    }
            self._image_input_validated = self.args.data.media.enabled is True
            self._client = self._checkpoint.create_client(
                service,
                base_model=self.model, rank=lora_rank, seed=self.args.seed,
            )
            trust_remote_code = getattr(self.args.model, "trust_remote_code", None)
            self._tokenizer = load_tokenizer(self._client, trust_remote_code)
            processor_model_id = (
                self.args.data.media.processor_model_id
                or tokenizer_resource_id(self._client, self._tokenizer)
            )
            self._template = select_template(self._tokenizer, self.args.data.template_name)
            from ..dataset.vision import MediaContext
            self._media_context = MediaContext(
                self.args.data.media, processor=processor, model_id=self.model,
                processor_model_id=processor_model_id,
                trust_remote_code=trust_remote_code,
            )
            self._objective = BuiltinPyTrioObjective(LossSpec("cross_entropy"))
            self.state = SFTState()
            self._last_eval_step: int | None = None
            self._train_tokens = 0
            dataset_provenance = dataset_provenance_metadata(train_dataset, eval_dataset)
            self._metrics_api = MetricsAPI.from_config(
                self.args,
                default_name=f"{self.model.rsplit('/', 1)[-1]}-sft",
                metadata={
                    "model": self.model,
                    "lora_rank": lora_rank,
                    "dataset_provenance": dataset_provenance,
                },
                logging_steps=self.args.logging_steps,
                defer_start=True,
            )
            self._run_reporter = RunReporter(
                "sft",
                self.args,
                model=self.model,
                lora_rank=lora_rank,
                train_dataset=self.train_dataset,
                eval_dataset=self.eval_dataset,
                artifacts=self._artifacts,
            )

            self._checkpoint.restore(self)
            # Reserve submission indices independently of asynchronously collected
            # results. Restarts begin at the last acknowledged optimizer count.
            self._submitted_optimizer_steps = self.state.optimizer_steps

    def set_result_path(self, path: str) -> None:
        """Select an explicit result JSON destination before training starts."""

        self._artifacts.set_result_path(path)

    def _ensure_run_started(self) -> None:
        """Start local artifacts, metrics, and terminal reporting idempotently."""

        paths = self._artifacts.start()
        self._checkpoint.bind_run_directory(
            paths.run_dir if paths is not None else None,
            state_dir=paths.state if paths is not None else None,
        )
        start_options = {}
        if (
            self.args.checkpoint.resume_from is not None
            and self.state.global_step > 0
        ):
            start_options["purge_step"] = self.state.global_step + 1
        if paths is None:
            self._metrics_api.start(**start_options)
        else:
            self._metrics_api.start(log_dir=str(paths.logs), **start_options)
        self._artifacts.register_local(
            "metrics", self._metrics_api.history_path, kind="metrics"
        )
        self._run_reporter.start(
            state_dir=self._checkpoint.directory if self._checkpoint.enabled else None,
            metrics_path=self._metrics_api.history_path,
            artifact_paths=self._artifacts.display_paths(include_result=False),
        )

    # ------------------------------------------------------------------
    # Dataset conversion
    # ------------------------------------------------------------------

    def get_tokenizer(self) -> Any:
        """Return this training client's tokenizer for external preprocessing.

        Datasets can build labels with the exact tokenizer owned by the
        trainer without reaching into private client state. No remote client
        is created or refreshed by this accessor.
        """
        return self._tokenizer

    def _validate_detected_images(self, row) -> None:
        """Validate automatic image mode lazily, including late validation rows."""
        from ..dataset.vision import row_has_images

        if self.args.data.media.enabled is not None or not row_has_images(row):
            return
        if self.args.checkpoint.state_dir or self.args.checkpoint.resume_from:
            raise ValueError(
                "Image SFT checkpoint recovery is not supported: automatically detected "
                "images cannot be combined with checkpoint.state_dir or checkpoint.resume_from. "
                "Image source content is not verified on resume."
            )
        if self._image_input_validated:
            return
        capability = validate_operation_sync(self._media_service, self.model, "training")
        statuses = {"training": validate_image_operation(capability, "training", component="actor")}
        report = {"operations": statuses}
        if "unknown" in statuses.values() and self._media_context.processor is None:
            report.update(inspect_local_media_adapter(
                self.model, component="actor", template_name=self.args.data.template_name,
                processor_model_id=self.args.data.media.processor_model_id,
                trust_remote_code=getattr(self.args.model, "trust_remote_code", None),
            ))
        self._artifacts.metadata["image_validation"] = {"actor": report}
        self._artifacts.metadata["image_checkpoint_resume"] = {
            "status": "unsupported",
            "reason": "Image source content is not verified on resume.",
        }
        self._image_input_validated = True

    def _prepare_example(
        self, row: Mapping[str, Any], *, row_index: int = 0
    ) -> SupervisedExample | ImageSupervisedExample:
        """Prepare raw rows or explicit full model_input + labels/target_tokens.

        Training and validation share this path. Prepared inputs carry their
        own supervision; prepare_sft checks expanded lengths and shift rules
        before any remote batch is submitted.
        """

        self._validate_detected_images(row)
        return prepare_sft(
            row,
            self._tokenizer,
            text_field=self.args.dataset_text_field,
            max_length=self.args.max_length,
            completion_only_loss=self.args.completion_only_loss,
            assistant_only_loss=self.args.assistant_only_loss,
            add_eos_token=self.args.add_eos_token,
            chat_template_kwargs=self.args.chat_template_kwargs,
            template=self._template,
            media=self._media_context, row_index=row_index,
        )

    def _prepare_datums(
        self, rows: Sequence[Mapping[str, Any]]
    ) -> tuple[list[SupervisedExample | ImageSupervisedExample], list[Any]]:
        """Keep full mixed inputs and shift only once through causal_datum.

        Image examples expose expanded labels, never fabricated image IDs.
        Targets are already labels[1:]; the shared builder removes the final
        text input position while preserving every real ImageChunk.
        """

        examples = [self._prepare_example(row, row_index=index) for index, row in enumerate(rows)]
        datums = [
            causal_datum(
                example.input if isinstance(example, ImageSupervisedExample) else example.input_ids,
                example.target_tokens,
            )
            for example in examples
        ]
        return examples, datums

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def _evaluation_batches(
        self, dataset: Iterable[Mapping[str, Any]]
    ) -> Iterable[list[Mapping[str, Any]]]:
        """Yield SFT validation batches under this trainer's evaluation limits."""

        config = self.args
        batch_size = config.eval_batch_size or config.batch_size
        yield from iter_batches(dataset, batch_size, max_batches=config.eval_max_batches)

    def _publish_evaluation(self, metrics: Mapping[str, float]) -> dict[str, float]:
        """Store and log SFT validation metrics without advancing the step."""

        values = {str(name): float(value) for name, value in metrics.items()}
        self._last_eval_step = self.state.global_step
        self.state.metrics.update(values)
        self._metrics_api.publish(values, step=self.state.global_step)
        return values

    async def evaluate(
        self,
        eval_dataset: Iterable[Mapping[str, Any]] | None = None,
    ) -> dict[str, float]:
        """Measure token-weighted validation loss without backward or optimizer calls."""

        dataset = eval_dataset if eval_dataset is not None else self.eval_dataset
        if dataset is None:
            raise ValueError("eval_dataset is required for evaluate().")
        loss_sum = 0.0
        token_count = 0
        example_count = 0
        batch_count = 0
        batch_size = self.args.eval_batch_size or self.args.batch_size
        progress = tqdm(
            self._evaluation_batches(dataset),
            total=num_batches(
                dataset,
                batch_size,
                max_batches=self.args.eval_max_batches,
            ),
            desc="SFT eval",
            unit="batch",
            dynamic_ncols=True,
        )
        for rows in progress:
            examples, datums = self._prepare_datums(rows)
            response = await self._objective.forward_async(self._client, datums)
            raw = getattr(response, "metrics", {})
            active_tokens = compute_target_tokens(datums)
            if "token_count" in raw and raw["token_count"] != active_tokens:
                raise ValueError("PyTRIO token_count must match effective text targets.")
            mean_loss = float(raw.get("loss_mean", raw.get("loss", math.nan)))
            if active_tokens < 1 or not math.isfinite(mean_loss):
                raise ValueError("PyTRIO forward() returned invalid validation metrics.")
            loss_sum += float(raw.get("loss_sum", mean_loss * active_tokens))
            token_count += active_tokens
            example_count += len(rows)
            batch_count += 1
        if batch_count == 0:
            raise ValueError("eval_dataset must contain at least one row.")
        metrics = {
            "eval/loss": loss_sum / token_count,
            "eval/perplexity": math.exp(min(700.0, loss_sum / token_count)),
            "eval/tokens": float(token_count),
            "eval/examples": float(example_count),
            "eval/batches": float(batch_count),
        }
        # Evaluation reports only its final validation aggregates. Optimizer
        # values from the preceding training step would be stale here.
        write_progress_metrics(progress, metrics, SFT_EVAL_FIELDS)
        return self._publish_evaluation(metrics)

    # ------------------------------------------------------------------
    # One optimizer update
    # ------------------------------------------------------------------

    @first_update_step("Preparing the first training update")
    async def step(self, rows: Sequence[Mapping[str, Any]]) -> dict[str, float]:
        """Submit one batch and wait for it; train() pipelines multiple batches."""
        self._ensure_run_started()
        metrics = await (await self._submit_step(rows, self.state.global_step + 1))
        self._artifacts.snapshot(
            self.state,
            metrics_path=self._metrics_api.history_path,
        )
        self._run_reporter.log_step(
            step=self.state.global_step,
            total=planned_update_total(self.args, self.train_dataset),
            metrics=metrics,
            terminal=not self._checkpoint.in_train_loop,
        )
        return metrics

    async def _submit_step(
        self,
        rows: Sequence[Mapping[str, Any]],
        step: int,
        previous: asyncio.Task[dict[str, float]] | None = None,
        clock: list[float] | None = None,
        row_end_cursor: int | None = None,
        completed_epochs: int | None = None,
    ) -> asyncio.Task[dict[str, float]]:
        """Submit FB, optimizer and optional save requests in SDK order.

        Submission is separated from result collection so ``train()`` can keep
        multiple batches in flight. The returned task publishes state only
        after the previous batch task, preserving monotonically ordered logs.
        """

        self._checkpoint.require_training_loop()
        if not rows:
            raise ValueError("An SFT step requires at least one row.")
        started = time.perf_counter()
        examples, datums = self._prepare_datums(rows)
        train_tokens = compute_train_tokens(datums)

        # Await submission only; result resolution happens in collect(). The
        # PyTRIO client preserves FB -> optim -> save request ordering.
        forward_future = await self._objective.submit_async(self._client, datums)
        optimizer_step = self._submitted_optimizer_steps + 1
        adam = optimizer_params(
            self.args, trio.AdamParams, step=optimizer_step,
            total_steps=self._checkpoint.optimizer_horizons["actor"],
        )
        optim_future = await submit_async(self._client, "optim_step", adam)
        self._submitted_optimizer_steps = optimizer_step
        save_future = None
        if self.args.save_every and step % self.args.save_every == 0:
            save_future = await submit_async(
                self._client,
                "save_state",
                **train_checkpoint_kwargs("sft", step, config=self._checkpoint.config),
            )
        sampler_future = None
        sampler_error = None
        if self._sampler_checkpoint.due(step):
            try:
                sampler_future = await self._sampler_checkpoint.submit_async(self._client, step)
            except Exception as error:
                # A rejected export submission must not discard the already
                # submitted optimizer and Train-save acknowledgements.
                sampler_error = error
        token_count = compute_target_tokens(datums)
        histograms = None
        if self.args.report_to == "tensorboard" and self.args.record_histograms:
            histograms = {
                "train/input_tokens_per_example": [
                    len(example.model_input) for example in examples
                ],
                "train/supervised_tokens_per_example": [
                    sum(target != -100 for target in example.target_tokens)
                    for example in examples
                ],
            }

        async def collect() -> dict[str, float]:
            """Resolve one queued update and publish it in dataset order."""

            forward = await wait_async(forward_future)
            optim = await wait_async(optim_future)
            latency = time.perf_counter() - started
            # Results may arrive out of order; publish state/logs in batch order.
            if previous is not None:
                await previous
            if row_end_cursor is not None:
                self.state.data_cursor = row_end_cursor
            self._train_tokens += train_tokens
            metrics = {
                str(key): float(value)
                for result in (forward, optim)
                for key, value in getattr(result, "metrics", {}).items()
                if isinstance(value, (int, float)) and math.isfinite(value)
            }
            if "loss_mean" in metrics:
                metrics["train/loss"] = metrics["loss_mean"]
                metrics["train/perplexity"] = math.exp(
                    min(700.0, metrics["loss_mean"])
                )
            for name in ("token_accuracy", "accuracy"):
                if name in metrics:
                    metrics["train/token_accuracy"] = metrics.pop(name)
                    break
            now = time.perf_counter()
            metrics.update(
                {
                    "train/tokens": float(token_count),
                    "train/learning_rate": adam.learning_rate,
                    "usage/train_tokens": float(train_tokens),
                    "usage/train_tokens_total": float(self._train_tokens),
                    "time/request_latency": latency,
                    "time/step": now
                    - (clock[1] if clock is not None else started),
                }
            )
            if completed_epochs is not None:
                metrics["train/epoch"] = float(completed_epochs)
            elif row_end_cursor is not None and hasattr(self.train_dataset, "__len__"):
                metrics["train/epoch"] = self.state.data_cursor / max(
                    1, len(self.train_dataset)
                )
            if clock is not None:
                metrics["time/train"] = now - clock[0]
                clock[1] = now
            if save_future is not None:
                self.state.checkpoint_path = checkpoint_path(await wait_async(save_future))
            self.state.global_step = step
            self.state.optimizer_steps = optimizer_step
            self.state.metrics = metrics
            self._metrics_api.record(
                metrics,
                step=step,
                weights={
                    name: float(token_count)
                    for name in (
                        "train/loss",
                        "train/perplexity",
                        "train/token_accuracy",
                    )
                    if name in metrics
                },
                histograms=histograms,
            )
            if save_future is not None:
                self._checkpoint.remote_saved(self)
            if sampler_error is not None:
                raise sampler_error
            if sampler_future is not None:
                await self._sampler_checkpoint.collect_async(
                    sampler_future, self.state, self._metrics_api, step
                )
                self._checkpoint.publish(self)
            return metrics

        return asyncio.create_task(collect())

    async def save_sampler_checkpoint_async(self, *, final: bool = False) -> str | None:
        """Export the completed policy for Playground when sampler.enabled is true.

        Call after step()/train(), with no pipeline submissions outstanding.
        Train checkpoints and optimizer state are unaffected.
        """
        path = await self._sampler_checkpoint.save_async(
            self._client, self.state, self._metrics_api, final=final
        )
        self._checkpoint.publish(self)
        return path

    async def close(self) -> None:
        """Finalize metrics and artifacts for callers driving individual steps."""

        self._artifacts.release_reservation()
        self._metrics_api.finish()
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

    async def _save_state(self, *, final: bool = False) -> None:
        """Save weights and optimizer state at the current completed step."""

        self.state.checkpoint_path = await save_checkpoint_async(
            self._client, "sft", self.state.global_step,
            config=self._checkpoint.config, final=final, error_method="save_state",
        )
        self._checkpoint.remote_saved(self)

    # ------------------------------------------------------------------
    # Full dataset training
    # ------------------------------------------------------------------

    async def train(self, *, stop_after_step: int | None = None) -> SFTState:
        """Train to the configured target while bounding outstanding batches."""

        with self._artifacts.preparing():
            if self.train_dataset is None:
                raise ValueError("train_dataset is required for train().")
            if (
                hasattr(self.train_dataset, "__len__")
                and len(self.train_dataset) == 0
                and (self.args.epochs is not None or self.args.max_steps is not None)
            ):
                raise ValueError("SFT training dataset is empty.")
            sized_random_access = is_sized_random_access(self.train_dataset)
            stream_replay = validate_iterable_replay(
                self.train_dataset,
                epochs=self.args.epochs,
                max_steps=self.args.max_steps,
                state=self.state,
                checkpoint_enabled=self._checkpoint.enabled,
                stop_after_step=stop_after_step,
                algorithm="SFT",
            )
            limit, paused = training_limit(self.args, self.state.global_step, stop_after_step)
            self._ensure_run_started()
        self._checkpoint.begin()
        self._checkpoint.in_train_loop = True
        replay_batches = sized_random_access and len(self.train_dataset) > 0
        if replay_batches:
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
            desc="SFT train",
            unit="step",
            dynamic_ncols=True,
            leave=False,
        )
        pending: list[asyncio.Task[dict[str, float]]] = []
        previous = None
        submitted = self.state.global_step
        read_cursor = self.state.data_cursor
        initial_step, initial_tokens = self.state.global_step, self._train_tokens
        first_update = FirstUpdateStatus(
            self._run_reporter, lambda: self.state.global_step, initial_step
        )
        clock = [time.perf_counter()] * 2

        def report(task: asyncio.Task[dict[str, float]]) -> None:
            """Advance terminal progress after a successful batch task."""

            if not task.cancelled() and task.exception() is None:
                first_update.cancel()
                metrics = task.result()
                progress.update(1)
                write_step_progress(
                    progress,
                    metrics,
                    SFT_TRAIN_FIELDS,
                    log_callback=self._run_reporter.log_step,
                )

        try:
            if (
                self._checkpoint.evaluation_due(self, self._last_eval_step)
            ):
                await self.evaluate()
            while (
                (limit is None or submitted < limit)
                and (
                    stream_replay
                    or self.args.epochs is None
                    or read_cursor < self.args.epochs * len(self.train_dataset)
                )
                and (
                    self.args.epochs is not None
                    or self.args.max_steps is not None
                    or not replay_batches
                    or read_cursor < len(self.train_dataset)
                )
            ):
                # Complete checkpoints serialize submissions so local cursor/RNG
                # state cannot describe work queued beyond the saved optimizer.
                if len(pending) >= (
                    1
                    if self.args.epochs is not None or self._checkpoint.enabled
                    else self.args.max_in_flight
                ):
                    await pending.pop(0)
                while pending and pending[0].done():
                    pending.pop(0).result()
                item = next(batches, None)
                if item is None:
                    break
                row_end_cursor = None
                completed_epochs = None
                if hasattr(item, "completed_epochs"):
                    rows = item.rows
                    row_end_cursor = item.end_cursor
                    completed_epochs = item.completed_epochs
                    read_cursor = row_end_cursor
                elif isinstance(item, tuple) and len(item) == 3:
                    rows, end_cursor, _ = item
                    row_end_cursor = end_cursor
                    read_cursor = end_cursor
                else:
                    rows = item
                    previous_cursor = None
                submitted += 1
                if submitted == initial_step + 1:
                    first_update.start("Preparing and submitting the first training batch")
                previous = await self._submit_step(
                    rows,
                    submitted,
                    previous,
                    clock,
                    row_end_cursor,
                    completed_epochs,
                )
                previous.add_done_callback(report)
                pending.append(previous)
                if submitted == initial_step + 1:
                    first_update.update("Waiting for the first training update")
                # Keep committed row accounting exact while the async result is
                # pending. Epoch boundaries must not include speculative reads.
                if self.args.epochs is not None or self._checkpoint.enabled:
                    await pending.pop(0)
                if (
                    self.eval_dataset is not None
                    and self.args.eval_steps > 0
                    and submitted % self.args.eval_steps == 0
                    and self._last_eval_step != submitted
                ):
                    # All updates through this boundary must finish before forward
                    # evaluation reads the model; do not enqueue the next batch yet.
                    await asyncio.gather(*pending)
                    pending.clear()
                    await self.evaluate()
                    self._checkpoint.publish(self)
            await asyncio.gather(*pending)
            if (
                not replay_batches
                and not stream_replay
                and self.args.epochs is None
                and self.args.max_steps is not None
                and self.state.global_step < self.args.max_steps
            ):
                raise ValueError(
                    "SFT reached the end of a non-indexed dataset before max_steps: "
                    f"target {self.args.max_steps}, completed {self.state.global_step}. "
                    "Use a replayable sized dataset to cycle training rows."
                )
            if stream_replay and self.args.epochs is not None and self.state.metrics.get("train/epoch", 0) >= self.args.epochs:
                paused = False
            elif self.args.epochs is not None and self.state.data_cursor >= self.args.epochs * len(self.train_dataset):
                paused = False
            if self._checkpoint.needs_train_save(self.state.global_step):
                await self._save_state(final=not paused)
            if (
                self.eval_dataset is not None
                and not paused
                and self.args.eval_after_train
                and self._last_eval_step != self.state.global_step
            ):
                await self.evaluate()
            if self.state.global_step > initial_step:
                elapsed = time.perf_counter() - clock[0]
                summary = {
                    "time/train_runtime": elapsed,
                    "time/train_steps_per_second": (
                        self.state.global_step - initial_step
                    )
                    / elapsed,
                    "time/train_tokens_per_second": (
                        self._train_tokens - initial_tokens
                    )
                    / elapsed,
                    "usage/train_tokens_total": float(self._train_tokens),
                }
                self.state.metrics.update(summary)
                self._metrics_api.publish(summary, step=self.state.global_step)
            if self.state.checkpoint_path is not None:
                self._metrics_api.log_text(
                    key="checkpoint/path",
                    data=self.state.checkpoint_path,
                    step=self.state.global_step,
                )
            if not paused and self._checkpoint.needs_final_export(self):
                await self.save_sampler_checkpoint_async(final=True)
            if self.state.checkpoint_path is not None:
                self._checkpoint.publish(self)
            self._metrics_api.finish(flush=not paused)
        except BaseException as error:
            first_update.cancel()
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            self._metrics_api.finish(state="crashed", error=str(error))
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
        finally:
            await first_update.close()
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
