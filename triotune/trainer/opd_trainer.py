"""PyTRIO OPD: student rollouts, routed teacher scores, remote policy updates.

Only sampled-token logprobs are transferred. This implements the local
reverse-KL policy-gradient surrogate, not full-vocabulary KL distillation.
"""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field as dataclass_field
from string import Formatter
from typing import Any
from uuid import uuid4

import numpy as np
import pytrio as trio
from tqdm import tqdm

from ..api.cli_args import OPSDConfig, OPDConfig, _resolve_media_config_context
from ..api.client_api import call_async, optimizer_params
from ..api.capabilities import validate_operation_sync, validate_image_config_capability
from ..api.media import inspect_local_media_adapter, require_media_dependencies
from ..api.tokenizer_api import load_tokenizer
from ..dataset import dataset_provenance_metadata, prepare_prompt
from ..utils.artifacts import RunArtifacts
from ..utils.checkpoint import TrainingCheckpoint, save_checkpoint_async, training_limit
from ..utils.dataloader import (
    iter_batches,
    iter_replayable_batches,
    iter_training_batches,
    is_sized_random_access,
    num_batches,
    planned_update_total,
    validate_iterable_replay,
)
from ..utils.lifecycle import FirstUpdateStatus, RunReporter, first_update_step
from ..utils.metrics import MetricsAPI
from ..utils.sampler_checkpoint import SamplerCheckpoint
from ..utils.terminal import (
    OPD_EVAL_FIELDS,
    OPD_TRAIN_FIELDS,
    write_progress_metrics,
    write_step_progress,
)
from ..utils.token_usage import compute_train_tokens
from ..utils.training_scores import training_logprobs
from ..utils.updates import run_update_async
from .opd.contracts import (
    OPDPrompt,
    OPDResult,
    OPDRollout,
    OPDState,
    OPDTeacherGroup,
    OPDTeacherSpec,
    OPDTrainingSample,
)
from .opd.execution import OPDExecutionPlan
from .opd.execution import OPSDExecutionPlan
from .opd.contracts import OPSDPrompt


# ---------------------------------------------------------------------------
# OPSD prompt rendering: student problem context and privileged teacher context
# ---------------------------------------------------------------------------


def _render_opsd_template(template: str, values: Mapping[str, Any], label: str) -> str:
    """Render a prompt template and reject unavailable or empty fields."""
    fields = {field for _, field, _, _ in Formatter().parse(template) if field}
    missing = fields.difference(values)
    if missing:
        raise ValueError(f"{label} prompt template refers to unavailable fields: {', '.join(sorted(missing))}.")
    try:
        rendered = template.format_map(values)
    except (KeyError, ValueError, IndexError) as error:
        raise ValueError(f"Could not render {label} prompt template: {error}") from error
    if not rendered.strip():
        raise ValueError(f"{label} prompt must render non-empty text.")
    return rendered


def prepare_opsd_prompt(row: Mapping[str, Any], tokenizer: Any, *, config: Any,
                        row_index: int) -> OPSDPrompt:
    """Build separate student and privileged teacher prompt token sequences."""
    for key in (config.problem_key, config.solution_key):
        if key not in row or not isinstance(row[key], str) or not row[key].strip():
            raise ValueError(f"OPSD prompt requires non-empty text in {key!r}.")
    values = {"problem": row[config.problem_key], "solution": row[config.solution_key]}
    student_text = _render_opsd_template(config.student_prompt_template, {"problem": values["problem"]}, "Student")
    teacher_text = _render_opsd_template(config.teacher_prompt_template, values, "Teacher")
    rollout = config.rollout
    student = prepare_prompt(
        {"prompt": student_text}, tokenizer, prompt_key="prompt",
        add_generation_prompt=rollout.add_generation_prompt,
        chat_template_kwargs=rollout.chat_template_kwargs,
        max_length=rollout.max_length, min_completion_tokens=1, row_index=row_index,
    )
    teacher = prepare_prompt(
        {"prompt": teacher_text}, tokenizer, prompt_key="prompt",
        add_generation_prompt=rollout.add_generation_prompt,
        chat_template_kwargs=rollout.chat_template_kwargs,
        max_length=rollout.max_length, min_completion_tokens=1, row_index=row_index,
    )
    return OPSDPrompt(
        student.text, teacher.text, student.tokens, teacher.tokens, row_index
    )


def _remote_metrics(*responses: Any) -> dict[str, float]:
    """Normalize finite backend loss and gradient metrics."""

    metrics: dict[str, float] = {}
    for response in responses:
        raw = getattr(response, "metrics", None)
        if not isinstance(raw, Mapping):
            continue
        for key, value in raw.items():
            if (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
            ):
                metrics[str(key)] = float(value)
    for key in ("loss_mean", "loss", "loss:mean", "scalar/loss_mean"):
        if key in metrics:
            metrics["train/loss"] = metrics[key]
            break
    for key in ("grad_norm", "gradient_norm"):
        if key in metrics:
            metrics["optim/grad_norm"] = metrics[key]
            break
    return metrics


def _importance_metrics(forward: Any, datums: Sequence[Any], cap: float | None):
    """Measure current/behavior ratios returned by the policy forward pass."""

    outputs = getattr(forward, "loss_fn_outputs", None)
    if outputs is None or outputs == []:
        return {}
    if not isinstance(outputs, list) or len(outputs) != len(datums):
        raise ValueError("OPD forward output count must match datums.")
    ratios = []
    for datum, output in zip(datums, outputs, strict=True):
        if not isinstance(output, Mapping) or "logprobs" not in output:
            raise ValueError("OPD forward output requires training logprobs.")
        fields = getattr(datum, "loss_fn_inputs", {})
        labels = getattr(fields.get("target_tokens"), "data", None)
        behavior = getattr(fields.get("logprobs"), "data", None)
        if not all(isinstance(values, list) for values in (labels, behavior)):
            return {}
        current = training_logprobs(output["logprobs"], labels, source="OPD forward")
        behavior = training_logprobs(behavior, labels, source="OPD behavior")
        ratios.extend(
            math.exp(min(700.0, float(now) - float(old)))
            for label, old, now in zip(labels, behavior, current, strict=True)
            if label != -100
        )
    if not ratios:
        return {}
    values = np.asarray(ratios, dtype=np.float64)
    metrics = {
        "policy/importance_ratio_mean": float(np.mean(values)),
        "policy/importance_ratio_std": float(np.std(values)),
    }
    if cap is not None:
        metrics["policy/cap_fraction"] = float(np.mean(values > cap))
    return metrics


@dataclass(slots=True)
class _OPDMetricTotals:
    """Streaming sufficient statistics for OPD trainer reporting."""

    prompt_count: int = 0
    completion_count: int = 0
    token_count: int = 0
    completion_length_min: int | None = None
    completion_length_max: int = 0
    truncated_count: int = 0
    student_logprob_sum: float = 0.0
    teacher_logprob_sum: float = 0.0
    advantage_sum: float = 0.0
    advantage_square_sum: float = 0.0
    teacher_weight_token_sum: float = 0.0
    weighted_reverse_kl_sum: float = 0.0
    weighted_reverse_kl_square_sum: float = 0.0

    def add(
        self,
        samples: Sequence[OPDTrainingSample],
        *,
        prompt_count: int,
    ) -> None:
        if (
            isinstance(prompt_count, bool)
            or not isinstance(prompt_count, int)
            or prompt_count < 0
        ):
            raise ValueError("prompt_count must be a nonnegative integer.")
        self.prompt_count += prompt_count
        self.completion_count += len(samples)
        self.token_count += sum(sample.tokens for sample in samples)
        lengths = [sample.tokens for sample in samples]
        if lengths:
            smallest = min(lengths)
            self.completion_length_min = (
                smallest
                if self.completion_length_min is None
                else min(self.completion_length_min, smallest)
            )
            self.completion_length_max = max(self.completion_length_max, max(lengths))
        self.truncated_count += sum(sample.rollout.truncated for sample in samples)
        self.student_logprob_sum += sum(sample.student_sum for sample in samples)
        self.teacher_logprob_sum += sum(sample.teacher_sum for sample in samples)
        self.advantage_sum += sum(sample.advantage_sum for sample in samples)
        self.advantage_square_sum += sum(
            value**2 for sample in samples for value in sample.advantages
        )
        self.teacher_weight_token_sum += sum(
            sample.teacher_weight_sum * sample.tokens for sample in samples
        )
        self.weighted_reverse_kl_sum += sum(
            sample.teacher_weight_sum * (sample.student_sum - sample.teacher_sum)
            for sample in samples
        )
        self.weighted_reverse_kl_square_sum += sum(
            (sample.teacher_weight_sum * (student - teacher)) ** 2
            for sample in samples
            for student, teacher in zip(
                sample.rollout.behavior_logprobs,
                sample.teacher_logprobs,
                strict=True,
            )
        )

    def distillation(self, *, prefix: str) -> dict[str, float]:
        if self.token_count <= 0:
            raise ValueError("OPD metrics require at least one completion token.")
        reverse_kl = self.weighted_reverse_kl_sum / self.token_count
        return {
            f"{prefix}/reverse_kl_sampled": reverse_kl,
            f"{prefix}/reverse_kl_sampled_std": math.sqrt(
                max(
                    0.0,
                    self.weighted_reverse_kl_square_sum / self.token_count
                    - reverse_kl**2,
                )
            ),
            f"{prefix}/student_logprob": self.student_logprob_sum / self.token_count,
            f"{prefix}/teacher_logprob": self.teacher_logprob_sum / self.token_count,
            f"{prefix}/advantage_mean": self.advantage_sum / self.token_count,
            f"{prefix}/advantage_std": math.sqrt(
                max(
                    0.0,
                    self.advantage_square_sum / self.token_count
                    - (self.advantage_sum / self.token_count) ** 2,
                )
            ),
            f"{prefix}/teacher_weight_sum": self.teacher_weight_token_sum
            / self.token_count,
        }


@dataclass(frozen=True, slots=True)
class _OPDMetricReducer:
    """Build training and evaluation views from OPD sufficient statistics."""

    def training(
        self,
        samples: Sequence[OPDTrainingSample],
        *,
        prompt_count: int,
        behavior_policy_version: int,
    ) -> dict[str, float]:
        totals = _OPDMetricTotals()
        totals.add(samples, prompt_count=prompt_count)
        metrics = totals.distillation(prefix="distill")
        metrics.update(
            {
                "data/prompts": float(totals.prompt_count),
                "data/completions": float(totals.completion_count),
                "data/completion_tokens": float(totals.token_count),
                "policy/behavior_version": float(behavior_policy_version),
                "policy/entropy_sampled": -totals.student_logprob_sum
                / totals.token_count,
                "rollout/completion_length_mean": totals.token_count
                / totals.completion_count,
                "rollout/completion_length_min": float(totals.completion_length_min),
                "rollout/completion_length_max": float(totals.completion_length_max),
                "rollout/truncated_fraction": totals.truncated_count
                / totals.completion_count,
            }
        )
        return metrics

    def evaluation(
        self,
        samples: Sequence[OPDTrainingSample],
        *,
        prompt_count: int,
    ) -> dict[str, float]:
        totals = _OPDMetricTotals()
        totals.add(samples, prompt_count=prompt_count)
        return self.evaluation_totals(totals)

    def evaluation_totals(self, totals: _OPDMetricTotals) -> dict[str, float]:
        metrics = totals.distillation(prefix="eval")
        metrics.update(
            {
                "eval/prompts": float(totals.prompt_count),
                "eval/completions": float(totals.completion_count),
                "eval/tokens": float(totals.token_count),
                "eval/completion_length_mean": totals.token_count
                / totals.completion_count,
                "eval/completion_length_min": float(totals.completion_length_min),
                "eval/completion_length_max": float(totals.completion_length_max),
                "eval/truncated_fraction": totals.truncated_count
                / totals.completion_count,
            }
        )
        return metrics


def resolve_teacher_topology(teacher_model, teacher_model_path, teachers, teacher_groups):
    """Validate and normalize teacher IDs and group membership before creating clients."""
    # Keep the original single-teacher constructor fully compatible while
    # making the multi-teacher form explicit and unambiguous.
    if teachers is None:
        if not isinstance(teacher_model, str) or not teacher_model.strip():
            raise ValueError("teacher_model must be a PyTRIO base-model ID.")
        teacher_specs = (
            OPDTeacherSpec(
                teacher_id="default",
                model=teacher_model,
                model_path=teacher_model_path,
            ),
        )
    else:
        if teacher_model is not None or teacher_model_path is not None:
            raise ValueError(
                "Pass either teacher_model/teacher_model_path or teachers, "
                "not both."
            )
        if (
            isinstance(teachers, (str, bytes))
            or not isinstance(teachers, Sequence)
            or not teachers
            or any(not isinstance(spec, OPDTeacherSpec) for spec in teachers)
        ):
            raise ValueError(
                "teachers must be a non-empty sequence of OPDTeacherSpec."
            )
        teacher_specs = tuple(teachers)
    teacher_ids = [spec.teacher_id for spec in teacher_specs]
    if len(set(teacher_ids)) != len(teacher_ids):
        raise ValueError("Teacher IDs must be unique.")

    if teacher_groups is None:
        group_specs = (
            OPDTeacherGroup(
                name="default",
                teachers={teacher_id: 1.0 for teacher_id in teacher_ids},
            ),
        )
    else:
        if (
            isinstance(teacher_groups, (str, bytes))
            or not isinstance(teacher_groups, Sequence)
            or not teacher_groups
            or any(
                not isinstance(group, OPDTeacherGroup) for group in teacher_groups
            )
        ):
            raise ValueError(
                "teacher_groups must be a non-empty sequence of OPDTeacherGroup."
            )
        group_specs = tuple(teacher_groups)
    group_names = [group.name for group in group_specs]
    if len(set(group_names)) != len(group_names):
        raise ValueError("Teacher group names must be unique.")
    unknown_ids = {
        teacher_id
        for group in group_specs
        for teacher_id in group.teachers
        if teacher_id not in teacher_ids
    }
    if unknown_ids:
        names = ", ".join(sorted(unknown_ids))
        raise ValueError(f"Teacher groups reference unknown IDs: {names}.")

    return teacher_specs, group_specs


class OPDTrainer:
    """Distill one or more fixed teachers into a PyTRIO LoRA student.

    The legacy ``teacher_model``/``teacher_model_path`` pair configures one
    teacher. Multi-teacher runs pass ``teachers`` and optional ``teacher_groups``.
    Each row may select a group through ``teacher_group_key``; all teachers in
    that group score the exact student-sampled tokens. Student and teacher
    token-to-ID vocabularies must match.

    eval_dataset holds replayable prompts. OPDConfig.eval_steps schedules student
    rollouts and routed teacher scoring between updates. Evaluation does not
    advance the optimizer step or the behavior-policy version.

    Async methods are the primary implementation; sync methods run them with
    asyncio.run. Client construction is synchronous (use asyncio.to_thread in
    an async application). Calls on one trainer must not overlap.
    """

    def __init__(
        self,
        model: str | None = None,
        teacher_model: str | None = None,
        args: OPDConfig | None = None,
        train_dataset: Iterable[Mapping[str, Any]] | None = None,
        eval_dataset: Iterable[Mapping[str, Any]] | None = None,
        *,
        lora_rank: int | None = None,
        teacher_model_path: str | None = None,
        teachers: Sequence[OPDTeacherSpec] | None = None,
        teacher_groups: Sequence[OPDTeacherGroup] | None = None,
        teacher_group_key: str = "teacher_group",
        execution_plan: OPDExecutionPlan | None = None,
        defer_checkpoint_loop_binding: bool = False,
    ) -> None:
        """Create clients and bind an immutable OPD algorithm execution plan."""

        self.args = _resolve_media_config_context(args or OPDConfig())
        configured_model = self.args.model
        if model is None and configured_model is not None:
            model = configured_model.name
        if lora_rank is None:
            lora_rank = (
                configured_model.lora_rank if configured_model is not None else 32
            )
        if teachers is None and self.args.teacher is not None:
            if teacher_model is None:
                teacher_model = self.args.teacher.name
            if teacher_model_path is None:
                teacher_model_path = self.args.teacher.model_path
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a PyTRIO base-model ID.")
        if type(defer_checkpoint_loop_binding) is not bool:
            raise TypeError("defer_checkpoint_loop_binding must be boolean.")
        if (
            isinstance(lora_rank, bool)
            or not isinstance(lora_rank, int)
            or lora_rank < 1
        ):
            raise ValueError("lora_rank must be a positive integer.")
        self.model = model.strip()
        self.lora_rank = lora_rank
        if not isinstance(teacher_group_key, str) or not teacher_group_key.strip():
            raise ValueError("teacher_group_key must be a non-empty string.")
        self.teacher_group_key = teacher_group_key.strip()

        teacher_specs, group_specs = resolve_teacher_topology(
            teacher_model, teacher_model_path, teachers, teacher_groups
        )

        self.teacher_specs = teacher_specs
        self.teacher_groups = {
            group.name: dict(group.teachers) for group in group_specs
        }
        if "default" in self.teacher_groups:
            self.default_teacher_group: str | None = "default"
        elif len(group_specs) == 1:
            self.default_teacher_group = group_specs[0].name
        else:
            self.default_teacher_group = None
        # Retain the old public attributes for single-teacher integrations.
        self.teacher_model = teacher_specs[0].model if len(teacher_specs) == 1 else None
        self.teacher_model_path = (
            teacher_specs[0].model_path if len(teacher_specs) == 1 else None
        )
        if execution_plan is not None and not isinstance(
            execution_plan, OPDExecutionPlan
        ):
            raise TypeError("execution_plan must be an OPDExecutionPlan.")
        self.execution_plan = execution_plan or OPDExecutionPlan.from_config(self.args)
        self._objective = self.execution_plan.objective
        self._metric_reducer = _OPDMetricReducer()
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        self.state = OPDState()
        self._last_eval_step: int | None = None
        self._checkpoint = TrainingCheckpoint(
            self.args,
            "opd",
            train_dataset,
            eval_dataset,
            identity={
                "model": self.model,
                "lora_rank": lora_rank,
                "teachers": [asdict(spec) for spec in teacher_specs],
                "teacher_groups": self.teacher_groups,
                "teacher_group_key": teacher_group_key,
            },
        )
        self._sampler_checkpoint = SamplerCheckpoint.from_config(self._checkpoint.config, "opd")
        if self._checkpoint.enabled and execution_plan is not None:
            raise ValueError(
                "Complete checkpoints require the built-in OPD execution plan."
            )
        # An external AgentRL loop has additional deterministic state (notably
        # its seed cursor).  It must bind its identity before checkpoint-loop
        # restoration; the built-in prompt loop retains the historical eager
        # binding behavior.
        agent_resume = (
            self._checkpoint.loaded is not None
            and self._checkpoint.loaded["loop"]["kind"] == "agent_opd"
        )
        if not defer_checkpoint_loop_binding and not agent_resume:
            self._checkpoint.bind_loop()
        self._artifacts = RunArtifacts(
            "opd",
            self.args,
            model=self.model,
            lora_rank=lora_rank,
            train_dataset=self.train_dataset,
            eval_dataset=self.eval_dataset,
            metadata={
                "teachers": [spec.model for spec in self.teacher_specs],
            },
        )
        with self._artifacts.preparing():
            self._service_client = trio.ServiceClient(**self._checkpoint.config.session_kwargs())
            image_validation = {}
            if self.args.data.media.enabled:
                capability = validate_operation_sync(self._service_client, self.model, "training")
                image_validation["student"] = validate_image_config_capability(
                    self.args,
                    capability,
                    component="student",
                    operations=("training", "sampling"),
                )
                for spec in self.teacher_specs:
                    capability = validate_operation_sync(self._service_client, spec.model, "sampling")
                    image_validation[f"teacher:{spec.teacher_id}"] = validate_image_config_capability(
                        self.args,
                        capability,
                        component=f"teacher:{spec.teacher_id}",
                        operations=("scoring",),
                    )
                if any("unknown" in operations.values() for operations in image_validation.values()):
                    require_media_dependencies(component="student")
                    model_by_component = {"student": self.model}
                    model_by_component.update({
                        f"teacher:{spec.teacher_id}": spec.model
                        for spec in self.teacher_specs
                    })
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
            self._training_client = self._checkpoint.create_client(
                self._service_client,
                base_model=self.model,
                rank=lora_rank,
                seed=self.args.seed,
            )
            trust_remote_code = getattr(self.args.model, "trust_remote_code", None)
            self._tokenizer = load_tokenizer(self._training_client, trust_remote_code)
            if image_validation:
                self._artifacts.metadata["image_validation"] = image_validation
            self._teacher_clients: dict[str, Any] = {}
            student_vocab = self._tokenizer.get_vocab()
            for spec in self.teacher_specs:
                validate_operation_sync(self._service_client, spec.model, "sampling")
                client = self._service_client.create_sampling_client(
                    base_model=spec.model,
                    model_path=spec.model_path,
                )
                if student_vocab != load_tokenizer(
                    client, trust_remote_code
                ).get_vocab():
                    raise ValueError(
                        "OPD requires identical student and teacher token-to-ID "
                        f"vocabularies; teacher {spec.teacher_id!r} is incompatible."
                    )
                self._teacher_clients[spec.teacher_id] = client
            # Preserve the private single-teacher handle used by older tests and
            # extensions; new execution always consumes the ID-to-client mapping.
            self._teacher_client = next(iter(self._teacher_clients.values()))
            self._student_sampler: Any = None
            self._busy = False
            self._requires_restart = False
            self._sampling_seed_offset = 0
            self._total_tokens = 0
            self._sample_input_tokens = 0
            self._sample_output_tokens = 0
            self._metrics_api = MetricsAPI.from_config(
                self.args,
                default_name=f"{self.model.rsplit('/', 1)[-1]}-opd",
                metadata={
                    "model": self.model,
                    "teacher_model": self.teacher_model,
                    "teacher_model_path": self.teacher_model_path,
                    "teachers": [
                        {
                            "teacher_id": spec.teacher_id,
                            "model": spec.model,
                            "model_path": spec.model_path,
                        }
                        for spec in self.teacher_specs
                    ],
                    "teacher_groups": self.teacher_groups,
                    "teacher_group_key": self.teacher_group_key,
                    "lora_rank": lora_rank,
                    "sampling_temperature": 1.0,
                    "sampling_top_p": 1.0,
                    "sampling_top_k": -1,
                    "dataset_provenance": dataset_provenance_metadata(
                        self.train_dataset, self.eval_dataset
                    ),
                },
                logging_steps=self.args.logging_steps,
                defer_start=True,
            )
            self._run_reporter = RunReporter(
                "opd",
                self.args,
                model=self.model,
                lora_rank=lora_rank,
                train_dataset=self.train_dataset,
                eval_dataset=self.eval_dataset,
                teacher_models=[spec.model for spec in self.teacher_specs],
                artifacts=self._artifacts,
            )

            self._checkpoint.restore(self)

    def _ensure_run_started(
        self,
        *,
        algorithm: str = "opd",
        agent_config: Any | None = None,
        episode_path: str | None = None,
        create_episodes: bool = True,
    ) -> None:
        """Start local artifacts and metrics for built-in or AgentRL loops."""

        paths = self._artifacts.start(
            algorithm=algorithm,
            agent_config=agent_config,
            episode_path=episode_path,
            create_episodes=create_episodes,
        )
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

    @property
    def tokenizer(self):
        """Expose the student tokenizer used by exact-token AgentRL rendering."""

        return self._tokenizer

    # ------------------------------------------------------------------
    # Re-entrancy and failure-state guard
    # ------------------------------------------------------------------

    def _enter(self) -> None:
        """Reserve the trainer for one operation and reject unsafe reuse."""

        if self._busy:
            raise RuntimeError("Calls on one OPDTrainer must not overlap.")
        if self._requires_restart:
            raise RuntimeError(
                "An update failed or was cancelled; recreate the trainer from "
                "a valid checkpoint."
            )
        self._busy = True

    # ------------------------------------------------------------------
    # Prompt preparation, student rollout, and teacher scoring
    # ------------------------------------------------------------------

    def _prompts(self, rows: Sequence[Mapping[str, Any]]) -> list[OPDPrompt]:
        """Render prompt rows and attach immutable teacher-group routing."""

        if not rows:
            raise ValueError("An OPD step requires at least one prompt.")
        prompts = []
        for index, row in enumerate(rows):
            if not isinstance(row, Mapping):
                raise TypeError(f"Row {index} must be a mapping.")
            route = row.get(self.teacher_group_key, self.default_teacher_group)
            if route is None:
                raise ValueError(
                    f"Row {index} must provide {self.teacher_group_key!r} because "
                    "multiple teacher groups are configured without a default."
                )
            if not isinstance(route, str) or not route.strip():
                raise ValueError(
                    f"Row {index} {self.teacher_group_key!r} must be a non-empty "
                    "string."
                )
            route = route.strip()
            if route not in self.teacher_groups:
                raise ValueError(f"Row {index} uses unknown teacher group {route!r}.")
            try:
                prompt = prepare_prompt(
                    row,
                    self._tokenizer,
                    prompt_key=self.args.prompt_key,
                    add_generation_prompt=self.args.add_generation_prompt,
                    chat_template_kwargs=self.args.chat_template_kwargs,
                    max_length=self.args.max_length,
                    min_completion_tokens=1,
                    row_index=index,
                )
            except KeyError as error:
                # OPD historically treats every malformed prompt row as a
                # value error; retain that trainer contract at this boundary.
                raise ValueError(str(error)) from error
            prompts.append(OPDPrompt(prompt.text, prompt.tokens, route))
        return prompts

    async def _rollout_and_score(
        self, prompts: list[OPDPrompt], sampler: Any
    ) -> list[OPDTrainingSample]:
        """Delegate the complete algorithm transaction to the bound plan."""

        return await self.execution_plan.materialize(
            prompts,
            sampler=sampler,
            teacher_clients=self._teacher_clients,
            teacher_groups=self.teacher_groups,
            config=self.args,
            behavior_policy_version=self.state.behavior_policy_version,
            seed_offset=self._sampling_seed_offset,
            sampling_params_factory=trio.SamplingParams,
            model_input_factory=trio.ModelInput.from_ints,
        )

    async def _optimize_scored_async(
        self,
        scored: Sequence[OPDTrainingSample],
        *,
        prompt_count: int,
        behavior_policy_version: int,
        sample_input_tokens: int,
        sample_output_tokens: int,
        started: float,
        prepared: float,
        snapshotted: float,
        referenced: float,
        completed_epochs: int | None = None,
    ) -> OPDResult:
        """Apply one OPD update to immutable, teacher-scored student actions.

        Both the ordinary prompt path and the multi-turn agent path terminate
        here.  Keeping optimizer ownership in one method guarantees identical
        importance weighting, metrics, checkpoint cadence, failure poisoning,
        and policy-version advancement for both collection front ends.

        ``prompt_count`` is the number of logical tasks represented by the
        update.  ``scored`` may be larger because one agent task contributes a
        separate datum for every generated turn.  Token counters describe the
        original student requests rather than teacher-scoring requests.
        """

        if not scored:
            raise ValueError("An OPD update requires at least one scored rollout.")
        if type(prompt_count) is not int or prompt_count < 1:
            raise ValueError("prompt_count must be a positive integer.")
        if behavior_policy_version != self.state.behavior_policy_version:
            raise ValueError(
                "Scored rollouts must match the current behavior-policy version."
            )
        for name, value in (
            ("sample_input_tokens", sample_input_tokens),
            ("sample_output_tokens", sample_output_tokens),
        ):
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer.")

        datums = [sample.datum for sample in scored]
        # A failed/cancelled backward can leave partial remote gradients. Keep
        # the trainer unusable until both backward and optimizer have succeeded.
        self._requires_restart = True
        adam = optimizer_params(
            self.args,
            trio.AdamParams,
            step=self.state.optimizer_steps + 1,
            total_steps=self._checkpoint.optimizer_horizons["actor"],
        )
        update = await run_update_async(
            self._training_client,
            self._objective,
            datums,
            adam,
        )
        self.state.global_step += 1
        self.state.optimizer_steps += 1
        self.state.behavior_policy_version += 1
        self._sampling_seed_offset += prompt_count
        # A snapshot is immutable.  Clearing the handle forces the next batch
        # to export the newly updated student instead of reusing stale weights.
        self._student_sampler = None
        self._requires_restart = False

        input_tokens = compute_train_tokens(datums)
        metrics = _remote_metrics(update.forward, update.optimizer)
        metrics.update(
            _importance_metrics(
                update.forward,
                datums,
                self.args.importance_ratio_cap,
            )
        )
        metrics.update(
            self._metric_reducer.training(
                scored,
                prompt_count=prompt_count,
                behavior_policy_version=behavior_policy_version,
            )
        )
        metrics.update(
            {
                "optim/lr": adam.learning_rate,
                "data/input_tokens": float(input_tokens),
                "time/prepare": prepared - started,
                "time/snapshot": snapshotted - prepared,
                "time/rollout_teacher": referenced - snapshotted,
                "time/forward_backward": update.forward_seconds,
                "time/optim": update.optimizer_seconds,
            }
        )
        if self.args.importance_ratio_cap is not None:
            metrics["policy/importance_ratio_cap"] = float(
                self.args.importance_ratio_cap
            )

        checkpoint_path = None
        self._total_tokens += input_tokens
        self._sample_input_tokens += sample_input_tokens
        self._sample_output_tokens += sample_output_tokens
        metrics.update(
            {
                "usage/train_tokens": float(input_tokens),
                "usage/train_tokens_total": float(self._total_tokens),
                "usage/sample_input_tokens": float(sample_input_tokens),
                "usage/sample_output_tokens": float(sample_output_tokens),
                "usage/sample_input_tokens_total": float(self._sample_input_tokens),
                "usage/sample_output_tokens_total": float(self._sample_output_tokens),
            }
        )
        if completed_epochs is not None:
            metrics["train/epoch"] = float(completed_epochs)
        elif (
            self._checkpoint.in_train_loop
            and self.train_dataset is not None
            and hasattr(self.train_dataset, "__len__")
        ):
            metrics["train/epoch"] = self.state.data_cursor / max(
                1, len(self.train_dataset)
            )
        self.state.metrics = metrics
        save_started = time.perf_counter()
        if self.args.save_every and self.state.global_step % self.args.save_every == 0:
            checkpoint_path = await self._save_state_async()
        metrics["time/checkpoint"] = time.perf_counter() - save_started
        metrics["time/step"] = time.perf_counter() - started
        metrics["time/tokens_per_second"] = input_tokens / metrics["time/step"]
        self._log(metrics)
        # An application loop owns additional progress such as agent seeds and
        # episode history.  It publishes only after recording that state.
        if self._checkpoint.loop_owner is None:
            self._checkpoint.publish(self)
            if self._sampler_checkpoint.due(self.state.global_step):
                await self._sampler_checkpoint.save_async(
                    self._training_client, self.state, self._metrics_api
                )
                self._checkpoint.publish(self)
        return OPDResult(
            self.state.global_step,
            metrics,
            len(datums),
            behavior_policy_version,
            checkpoint_path,
        )

    # ------------------------------------------------------------------
    # Backend metrics, checkpointing, and reporting
    # ------------------------------------------------------------------

    async def _save_state_async(self, *, final: bool = False) -> str:
        """Save student weights and optimizer state at the current step."""

        path = await save_checkpoint_async(
            self._training_client,
            "opd",
            self.state.global_step,
            error_method="save_state",
            config=self._checkpoint.config, final=final,
        )
        self.state.checkpoint_path = path
        self._checkpoint.remote_saved(self, publish=False)
        return path

    def _log(self, metrics: dict[str, float]) -> None:
        """Accumulate OPD metrics and flush at the configured interval."""

        token_count = metrics.get("data/completion_tokens", 1.0)
        weights = {
            name: token_count
            for name in metrics
            if name.startswith(("distill/", "policy/"))
        }
        if "train/loss" in metrics:
            weights["train/loss"] = metrics.get("token_count", token_count)
        self._metrics_api.record(
            metrics,
            step=self.state.global_step,
            weights=weights,
        )

    def _flush_log(self) -> None:
        """Publish and clear the current OPD metric window."""

        self._metrics_api.flush(step=self.state.global_step)

    def _finish_run(
        self, state: str, error: str | None = None, *, flush: bool = True
    ) -> None:
        """Close the reporting backend once and clear the owned run handle."""

        self._metrics_api.finish(state=state, error=error, flush=flush)

    async def _step_async(
        self,
        rows: Sequence[Mapping[str, Any]],
        *,
        completed_epochs: int | None = None,
    ) -> OPDResult:
        """Execute one fresh-rollout OPD update without taking the public lock."""

        self._checkpoint.require_training_loop()
        started = time.perf_counter()
        prompts = await asyncio.to_thread(self._prompts, rows)
        prepared = time.perf_counter()
        if self._student_sampler is None:
            self._student_sampler = await call_async(
                self._training_client,
                "save_weights_and_get_sampling_client",
            )
        snapshotted = time.perf_counter()
        version = self.state.behavior_policy_version
        scored = await self._rollout_and_score(prompts, self._student_sampler)
        referenced = time.perf_counter()
        sample_input_tokens = sum(len(prompt.tokens) for prompt in prompts)
        sample_output_tokens = sum(sample.tokens for sample in scored)
        return await self._optimize_scored_async(
            scored,
            prompt_count=len(prompts),
            behavior_policy_version=version,
            sample_input_tokens=sample_input_tokens,
            sample_output_tokens=sample_output_tokens,
            started=started,
            prepared=prepared,
            snapshotted=snapshotted,
            referenced=referenced,
            completed_epochs=completed_epochs,
        )

    # ------------------------------------------------------------------
    # Public one-step update
    # ------------------------------------------------------------------

    @first_update_step("Preparing the first OPD training update")
    async def step_async(self, rows: Sequence[Mapping[str, Any]]) -> OPDResult:
        """Generate fresh student completions and perform one optimizer update."""
        self._ensure_run_started()
        self._run_reporter.start(
            state_dir=self._checkpoint.directory if self._checkpoint.enabled else None,
            metrics_path=self._metrics_api.history_path,
            artifact_paths=self._artifacts.display_paths(include_result=False),
        )
        self._enter()
        try:
            result = await self._step_async(rows)
            self._artifacts.snapshot(
                self.state, metrics_path=self._metrics_api.history_path
            )
            if not str(self._artifacts.run_algorithm).startswith("agent-"):
                self._run_reporter.log_step(
                    step=self.state.global_step,
                    total=self.args.max_steps,
                    metrics=result.metrics,
                    terminal=not self._checkpoint.in_train_loop,
                )
            return result
        finally:
            self._busy = False

    async def create_sampling_snapshot(
        self,
        *,
        stop=None,
        temperature: float = 1.0,
        top_p: float = 1.0,
    ):
        """Export one immutable student policy for a complete agent batch.

        Every turn in a multi-turn episode must use the same behavior policy.
        The returned ``SamplingSnapshot`` binds the PyTRIO sampling client,
        tokenizer, opaque snapshot identity, and numeric policy version that
        later OPD validation checks before any teacher or optimizer request.
        """

        from ..agentrl.runtime.sampling import PyTRIOAgentSampler, SamplingSnapshot

        self._enter()
        try:
            self._student_sampler = await call_async(
                self._training_client,
                "save_weights_and_get_sampling_client",
            )
            return SamplingSnapshot(
                f"opd-step-{self.state.global_step}-{uuid4().hex}",
                PyTRIOAgentSampler(
                    self._student_sampler,
                    self._tokenizer,
                    stop=stop,
                    temperature=temperature,
                    top_p=top_p,
                ),
                self._tokenizer,
                policy_version=self.state.behavior_policy_version,
            )
        finally:
            self._busy = False

    async def _step_rollouts_async(
        self,
        rollouts: Sequence[OPDRollout],
        *,
        prompt_count: int,
        completed_epochs: int | None = None,
    ) -> OPDResult:
        """Teacher-score exact agent turns and perform one optimizer update."""

        self._checkpoint.require_training_loop()
        if not rollouts:
            raise ValueError("Agent OPD requires at least one generated turn.")
        version = self.state.behavior_policy_version
        for rollout in rollouts:
            if not isinstance(rollout, OPDRollout):
                raise TypeError("Agent OPD input must contain OPDRollout records.")
            if rollout.behavior_policy_version != version:
                raise ValueError(
                    "Agent OPD rejects stale or mixed behavior-policy versions."
                )

        started = time.perf_counter()
        # Agent collection has already produced exact prompt and completion
        # token IDs.  No second student generation is allowed at this boundary.
        prepared = snapshotted = time.perf_counter()
        scored = await self.execution_plan.materialize_rollouts(
            rollouts,
            teacher_clients=self._teacher_clients,
            teacher_groups=self.teacher_groups,
            config=self.args,
            model_input_factory=trio.ModelInput.from_ints,
        )
        referenced = time.perf_counter()
        return await self._optimize_scored_async(
            scored,
            prompt_count=prompt_count,
            behavior_policy_version=version,
            sample_input_tokens=sum(len(item.prompt_tokens) for item in rollouts),
            sample_output_tokens=sum(len(item.completion_tokens) for item in rollouts),
            started=started,
            prepared=prepared,
            snapshotted=snapshotted,
            referenced=referenced,
            completed_epochs=completed_epochs,
        )

    @first_update_step("Preparing the first OPD training update")
    async def step_rollouts_async(
        self,
        rollouts: Sequence[OPDRollout],
        *,
        prompt_count: int,
        _completed_epochs: int | None = None,
    ) -> OPDResult:
        """Public update entry point for turns collected by AgentRL."""

        self._ensure_run_started()
        self._enter()
        try:
            result = await self._step_rollouts_async(
                rollouts,
                prompt_count=prompt_count,
                completed_epochs=_completed_epochs,
            )
            self._artifacts.snapshot(
                self.state, metrics_path=self._metrics_api.history_path
            )
            if not str(self._artifacts.run_algorithm).startswith("agent-"):
                self._run_reporter.log_step(
                    step=self.state.global_step,
                    total=self.args.max_steps,
                    metrics=result.metrics,
                )
            return result
        finally:
            self._busy = False

    async def publish_metrics(self, metrics: Mapping[str, float]) -> dict[str, float]:
        """Publish agent execution metrics beside trainer-owned OPD metrics."""

        payload = {str(name): float(value) for name, value in metrics.items()}
        self.state.metrics.update(payload)
        self._metrics_api.publish(payload, step=self.state.global_step)
        return payload

    async def save_sampler_checkpoint_async(self, *, final: bool = False) -> str | None:
        """Export student weights for Playground if explicitly enabled."""
        self._enter()
        try:
            self._checkpoint.publish(self)
            path = await self._sampler_checkpoint.save_async(
                self._training_client, self.state, self._metrics_api, final=final
            )
            self._checkpoint.publish(self)
            return path
        finally:
            self._busy = False

    async def save_checkpoint_async(self, *, final: bool = False) -> str:
        """Save the current student and optimizer outside the built-in loop."""

        self._enter()
        try:
            return await self._save_state_async(final=final)
        finally:
            self._busy = False

    async def close(
        self,
        *,
        state: str = "success",
        error: str | None = None,
        flush: bool = True,
        finalize_artifacts: bool = True,
    ) -> None:
        """Finalize the reporter owned by an external AgentRL training loop."""

        self._artifacts.release_reservation()
        if flush:
            self._flush_log()
        self._finish_run(state, error, flush=False)
        if not finalize_artifacts:
            return
        if state == "success":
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

    # ------------------------------------------------------------------
    # Validation: sampled student versus fixed teacher
    # ------------------------------------------------------------------

    def _evaluation_batches(
        self, dataset: Iterable[Mapping[str, Any]]
    ) -> Iterable[list[Mapping[str, Any]]]:
        """Yield prompt batches using OPD evaluation limits."""

        config = self.args
        batch_size = config.eval_batch_size or config.batch_size
        yield from iter_batches(
            dataset, batch_size, max_batches=config.eval_max_batches
        )

    def _publish_evaluation(self, metrics: Mapping[str, float]) -> dict[str, float]:
        """Store sampled distillation metrics without changing policy version."""

        values = {str(name): float(value) for name, value in metrics.items()}
        self._last_eval_step = self.state.global_step
        self.state.metrics.update(values)
        self._metrics_api.publish(values, step=self.state.global_step)
        return values

    async def _evaluate_async(
        self,
        dataset: Iterable[Mapping[str, Any]],
    ) -> dict[str, float]:
        """Measure sampled student/teacher divergence without an optimizer update."""

        sampler = await call_async(
            self._training_client, "save_weights_and_get_sampling_client"
        )
        totals = _OPDMetricTotals()
        batch_size = self.args.eval_batch_size or self.args.batch_size
        progress = tqdm(
            self._evaluation_batches(dataset),
            total=num_batches(
                dataset,
                batch_size,
                max_batches=self.args.eval_max_batches,
            ),
            desc="OPD eval",
            unit="batch",
            dynamic_ncols=True,
        )
        for rows in progress:
            prompts = await asyncio.to_thread(self._prompts, rows)
            scored = await self._rollout_and_score(prompts, sampler)
            totals.add(scored, prompt_count=len(prompts))
        if totals.prompt_count == 0 or totals.token_count == 0:
            raise ValueError("eval_dataset must contain trainable OPD prompts.")
        metrics = self._metric_reducer.evaluation_totals(totals)
        write_progress_metrics(progress, metrics, OPD_EVAL_FIELDS)
        return self._publish_evaluation(metrics)

    async def evaluate_async(
        self,
        eval_dataset: Iterable[Mapping[str, Any]] | None = None,
    ) -> dict[str, float]:
        """Evaluate the current student against the fixed teacher."""

        dataset = eval_dataset if eval_dataset is not None else self.eval_dataset
        if dataset is None:
            raise ValueError("eval_dataset is required for evaluate_async().")
        self._ensure_run_started()
        self._enter()
        try:
            return await self._evaluate_async(dataset)
        finally:
            self._busy = False

    def evaluate(
        self,
        eval_dataset: Iterable[Mapping[str, Any]] | None = None,
    ) -> dict[str, float]:
        """Synchronous entry point for :meth:`evaluate_async`."""

        return self._run_sync(self.evaluate_async, eval_dataset)

    # ------------------------------------------------------------------
    # Full dataset training and synchronous facades
    # ------------------------------------------------------------------

    async def train_async(self, *, stop_after_step: int | None = None) -> OPDState:
        """Train through the configured target with fresh rollouts per update."""
        with self._artifacts.preparing():
            if self.train_dataset is None:
                raise ValueError("train_dataset is required for train_async().")
            if (
                hasattr(self.train_dataset, "__len__")
                and len(self.train_dataset) == 0
                and (self.args.epochs is not None or self.args.max_steps is not None)
            ):
                raise ValueError("OPD training dataset is empty.")
            stream_replay = validate_iterable_replay(
                self.train_dataset,
                epochs=self.args.epochs,
                max_steps=self.args.max_steps,
                state=self.state,
                checkpoint_enabled=self._checkpoint.enabled,
                stop_after_step=stop_after_step,
                algorithm="OPD",
            )
            limit, paused = training_limit(
                self.args, self.state.global_step, stop_after_step
            )
            self._ensure_run_started()
        self._run_reporter.start(
            state_dir=self._checkpoint.directory if self._checkpoint.enabled else None,
            metrics_path=self._metrics_api.history_path,
            artifact_paths=self._artifacts.display_paths(include_result=False),
        )
        self._checkpoint.begin()
        self._checkpoint.in_train_loop = True
        self._enter()
        started = time.perf_counter()
        initial_step, initial_tokens = self.state.global_step, self._total_tokens
        first_update = FirstUpdateStatus(
            self._run_reporter, lambda: self.state.global_step, initial_step
        )
        progress = tqdm(
            total=planned_update_total(self.args, self.train_dataset),
            initial=initial_step,
            desc="OPD train",
            unit="step",
            dynamic_ncols=True,
            leave=False,
        )
        try:
            if self.train_dataset is None:
                raise ValueError("train_dataset is required for train_async().")
            if self._checkpoint.evaluation_due(self, self._last_eval_step):
                await self._evaluate_async(self.eval_dataset)
            if is_sized_random_access(self.train_dataset) and len(self.train_dataset) > 0:
                batches = iter_training_batches(self.train_dataset, self.args.batch_size, self.state.data_cursor)
            elif stream_replay:
                batches = iter_replayable_batches(
                    self.train_dataset, self.args.batch_size, epochs=self.args.epochs
                )
            else:
                batches = iter_batches(self._checkpoint.rows(self), self.args.batch_size)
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
                first_update.start("Preparing the first OPD rollout and training update")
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
                    result = await self._step_async(
                        rows, completed_epochs=completed_epochs
                    )
                except BaseException:
                    if previous_cursor is not None:
                        self.state.data_cursor = previous_cursor
                    raise
                progress.update(1)
                write_step_progress(
                    progress,
                    result.metrics,
                    OPD_TRAIN_FIELDS,
                    log_callback=self._run_reporter.log_step,
                )
                if (
                    self.eval_dataset is not None
                    and self.args.eval_steps > 0
                    and self.state.global_step % self.args.eval_steps == 0
                    and self._last_eval_step != self.state.global_step
                ):
                    await self._evaluate_async(self.eval_dataset)
                    self._checkpoint.publish(self)
            if (
                not stream_replay
                and not hasattr(self.train_dataset, "__getitem__")
                and self.args.epochs is None
                and self.args.max_steps is not None
                and self.state.global_step < self.args.max_steps
            ):
                raise ValueError(
                    "OPD reached the end of a non-indexed dataset before max_steps: "
                    f"target {self.args.max_steps}, completed {self.state.global_step}. "
                    "Use a replayable sized dataset to cycle training rows."
                )
            if stream_replay and self.args.epochs is not None and self.state.metrics.get("train/epoch", 0) >= self.args.epochs:
                paused = False
            elif not stream_replay and self.args.epochs is not None and self.state.data_cursor >= self.args.epochs * len(self.train_dataset):
                paused = False
            if self.state.global_step > initial_step:
                if self._checkpoint.needs_train_save(self.state.global_step):
                    await self._save_state_async(final=not paused)
                elapsed = time.perf_counter() - started
                summary = {
                    "time/train_runtime": elapsed,
                    "time/train_steps_per_second": (
                        self.state.global_step - initial_step
                    )
                    / elapsed,
                    "time/train_tokens_per_second": (
                        self._total_tokens - initial_tokens
                    )
                    / elapsed,
                    "usage/train_tokens_total": float(self._total_tokens),
                    "usage/sample_input_tokens_total": float(self._sample_input_tokens),
                    "usage/sample_output_tokens_total": float(
                        self._sample_output_tokens
                    ),
                }
                self.state.metrics.update(summary)
                if not paused:
                    self._flush_log()
                self._metrics_api.publish(summary, step=self.state.global_step)
                self._metrics_api.log_text(
                    key="checkpoint/path",
                    data=self.state.checkpoint_path,
                    step=self.state.global_step,
                )
            if (
                self.eval_dataset is not None
                and not paused
                and self.args.eval_after_train
                and self._last_eval_step != self.state.global_step
            ):
                await self._evaluate_async(self.eval_dataset)
            if not paused and self._checkpoint.needs_final_export(self):
                self._checkpoint.publish(self)
                await self._sampler_checkpoint.save_async(
                    self._training_client, self.state, self._metrics_api, final=True
                )
            if self.state.checkpoint_path is not None:
                self._checkpoint.publish(self)
        except BaseException as error:
            first_update.cancel()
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
            if not paused:
                self._flush_log()
            self._finish_run("success", flush=not paused)
        finally:
            await first_update.close()
            self._busy = False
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

    def _run_sync(self, method: Any, *args: Any, **kwargs: Any) -> Any:
        """Run an async public entry point when no event loop is active."""

        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(method(*args, **kwargs))
        raise RuntimeError(
            "Use await step_async()/train_async()/evaluate_async() inside an existing event loop."
        )

    def step(self, rows: Sequence[Mapping[str, Any]]) -> OPDResult:
        """Synchronous entry point for step_async()."""
        return self._run_sync(self.step_async, rows)

    def train(self, *, stop_after_step: int | None = None) -> OPDState:
        """Synchronous entry point for train_async()."""
        return self._run_sync(self.train_async, stop_after_step=stop_after_step)


# ---------------------------------------------------------------------------
# OPSD trainer state and staged lifecycle
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class OPSDState:
    """Track update and on-policy behavior-version counters."""

    global_step: int = 0
    optimizer_steps: int = 0
    behavior_policy_version: int = 0
    data_cursor: int = 0
    metrics: dict[str, float] = dataclass_field(default_factory=dict)
    checkpoint_path: str | None = None
    checkpoint_manifest_path: str | None = None
    sampler_checkpoint_path: str | None = None


class OPSDTrainer:
    """Train a student with sampled-token OPSD and a frozen step-zero teacher.

    The teacher sampling client is created once from the base model and is
    never replaced. Student sampling clients are exported after initialization
    and after every successful optimizer step, ensuring each rollout batch is
    on-policy for one immutable student version.
    """

    # The trainer keeps the same high-level lifecycle as OPD while replacing
    # routed teacher groups with one fixed teacher and two prompt contexts.

    def _ensure_run_started(self) -> None:
        """Start OPSD artifacts and metrics lazily at the first public call."""
        if self._artifacts.started:
            return
        paths = self._artifacts.start(algorithm="opsd", create_episodes=False)
        self._checkpoint.bind_run_directory(
            paths.run_dir if paths is not None else None,
            state_dir=paths.state if paths is not None else None,
        )
        self._metrics_api.start(log_dir=str(paths.logs) if paths is not None else None)
        self._run_reporter.start(
            state_dir=self._checkpoint.directory if self._checkpoint.enabled else None,
            metrics_path=self._metrics_api.history_path,
            artifact_paths=self._artifacts.display_paths(include_result=False),
        )

    def __init__(self, *, args: OPSDConfig | None = None,
                 train_dataset: Iterable[Mapping[str, Any]] | None = None,
                 eval_dataset: Iterable[Mapping[str, Any]] | None = None,
                 execution_plan: OPSDExecutionPlan | None = None) -> None:
        self.args = _resolve_media_config_context(args or OPSDConfig())
        if self.args.model is None or not self.args.model.name:
            raise ValueError("OPSD requires model.name.")
        self.model = self.args.model.name
        if (
            not self.args.teacher.fixed
            or self.args.teacher.dynamic
            or self.args.teacher.ema_decay is not None
        ):
            raise ValueError("OPSDTrainer currently requires a fixed step-zero teacher.")
        # Phase 1: bind local datasets and the immutable execution plan.
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        self.execution_plan = execution_plan or OPSDExecutionPlan()
        self.state = OPSDState()
        self._last_eval_step: int | None = None
        self._total_tokens = 0
        self._sampling_seed_offset = 0
        self._sample_input_tokens = 0
        self._sample_output_tokens = 0
        # Use the shared manifest and sampler formats with an explicit OPSD
        # algorithm identity so OPD checkpoints cannot resume this objective.
        self._checkpoint = TrainingCheckpoint(
            self.args,
            "opsd",
            train_dataset,
            eval_dataset,
            identity={
                "model": self.model,
                "lora_rank": self.args.model.lora_rank,
                "problem_key": self.args.problem_key,
                "solution_key": self.args.solution_key,
                "student_prompt_template": self.args.student_prompt_template,
                "teacher_prompt_template": self.args.teacher_prompt_template,
                "teacher": asdict(self.args.teacher),
                "objective": asdict(self.args.objective),
                "rollout": asdict(self.args.rollout),
            },
        )
        if self._checkpoint.enabled:
            self._checkpoint.bind_loop()
        self._sampler_checkpoint = SamplerCheckpoint.from_config(
            self._checkpoint.config, "opsd"
        )
        self._artifacts = RunArtifacts(
            "opsd", self.args, model=self.model,
            lora_rank=self.args.model.lora_rank,
            train_dataset=train_dataset, eval_dataset=eval_dataset,
            metadata={
                "teacher_strategy": "fixed_step_zero",
                "problem_key": self.args.problem_key,
                "solution_key": self.args.solution_key,
                "kl_coef": self.args.objective.kl_coef,
                "loss_type": self.args.objective.loss_type,
            },
        )
        # Phase 2: create the trainable student client and its tokenizer.
        session = self._checkpoint.config.session_kwargs()
        self._service_client = trio.ServiceClient(**session)
        rank = self.args.model.lora_rank
        training_kwargs = {"base_model": self.model, "rank": rank}
        if self.args.training.seed is not None:
            training_kwargs["seed"] = self.args.training.seed
        self._training_client = self._checkpoint.create_client(
            self._service_client, **training_kwargs
        )
        trust_remote_code = getattr(self.args.model, "trust_remote_code", None)
        self._tokenizer = load_tokenizer(self._training_client, trust_remote_code)
        # Phase 3: create the fixed step-zero teacher sampling resource once.
        teacher = self.args.teacher
        teacher_model_path = (
            teacher.model_path if teacher.weight_source == "checkpoint" else None
        )
        # This client is intentionally independent of the trainable client and
        # is created once, preserving the fixed step-zero teacher contract.
        self._teacher_client = self._service_client.create_sampling_client(
            base_model=self.model, model_path=teacher_model_path,
        )
        teacher_tokenizer = load_tokenizer(self._teacher_client, trust_remote_code)
        if self._tokenizer.get_vocab() != teacher_tokenizer.get_vocab():
            raise ValueError("OPSD student and teacher token-to-ID vocabularies must match.")
        self._metrics_api = MetricsAPI.from_config(
            self.args,
            default_name=f"{self.model.rsplit('/', 1)[-1]}-opsd",
            metadata={
                "algorithm": "opsd",
                "model": self.model,
                "teacher_strategy": "fixed_step_zero",
                "problem_key": self.args.problem_key,
                "solution_key": self.args.solution_key,
                "kl_coef": self.args.objective.kl_coef,
                "loss_type": self.args.objective.loss_type,
                "sampling_temperature": self.args.rollout.temperature,
                "sampling_top_p": self.args.rollout.top_p,
                "sampling_top_k": self.args.rollout.top_k,
                "dataset_provenance": dataset_provenance_metadata(
                    self.train_dataset, self.eval_dataset
                ),
            },
            logging_steps=self.args.logging_steps,
            defer_start=True,
        )
        self._run_reporter = RunReporter(
            "opsd", self.args, model=self.model,
            lora_rank=self.args.model.lora_rank,
            train_dataset=train_dataset, eval_dataset=eval_dataset,
            teacher_models=[self.model], artifacts=self._artifacts,
        )
        self._student_sampler: Any = None
        self._busy = False
        self._requires_restart = False
        self._checkpoint.restore(self)

    def _enter(self) -> None:
        """Reject overlapping calls and reuse after a failed remote update."""
        if self._busy:
            raise RuntimeError("Calls on one OPSDTrainer must not overlap.")
        if self._requires_restart:
            raise RuntimeError(
                "An OPSD update failed or was cancelled. Recreate the trainer."
            )
        self._busy = True

    async def _refresh_student_sampler(self) -> Any:
        """Export a sampler for the current student policy version.

        This export is deliberately performed after the previous optimizer
        step has completed, so every rollout in the next batch shares one
        immutable behavior-policy version.
        """
        self._student_sampler = await call_async(
            self._training_client, "save_weights_and_get_sampling_client",
        )
        return self._student_sampler

    async def _save_state_async(self, *, final: bool = False) -> str:
        """Save the OPSD student optimizer state through the shared checkpoint API."""
        path = await save_checkpoint_async(
            self._training_client,
            "opsd",
            self.state.global_step,
            error_method="save_state",
            config=self._checkpoint.config,
            final=final,
        )
        self.state.checkpoint_path = path
        self._checkpoint.remote_saved(self, publish=False)
        return path

    async def evaluate_async(
        self, eval_dataset: Iterable[Mapping[str, Any]] | None = None
    ) -> dict[str, float]:
        """Evaluate sampled reverse-KL without applying an optimizer update."""
        dataset = eval_dataset if eval_dataset is not None else self.eval_dataset
        if dataset is None:
            raise ValueError("eval_dataset is required for evaluate_async().")
        self._enter()
        try:
            sampler = await self._refresh_student_sampler()
            token_count = 0
            reverse_kl_sum = 0.0
            sample_count = 0
            for rows in iter_batches(
                dataset,
                self.args.evaluation.batch_size or self.args.training.batch_size,
                max_batches=self.args.evaluation.max_batches,
            ):
                prompts = await asyncio.to_thread(self._prompts, rows)
                samples = await self.execution_plan.materialize(
                    prompts,
                    sampler=sampler,
                    teacher_client=self._teacher_client,
                    config=self.args,
                    behavior_policy_version=self.state.behavior_policy_version,
                    seed_offset=self._sampling_seed_offset,
                    sampling_params_factory=trio.SamplingParams,
                    model_input_factory=trio.ModelInput.from_ints,
                )
                for sample in samples:
                    token_count += len(sample.rollout.completion_tokens)
                    reverse_kl_sum += sum(
                        student - teacher
                        for student, teacher in zip(
                            sample.rollout.behavior_logprobs,
                            sample.teacher_logprobs,
                            strict=True,
                        )
                    )
                    sample_count += 1
            if token_count == 0:
                raise ValueError("eval_dataset must contain trainable OPSD prompts.")
            metrics = {
                "eval/reverse_kl_sampled": reverse_kl_sum / token_count,
                "eval/completion_tokens": float(token_count),
                "eval/valid_samples": float(sample_count),
            }
            self._last_eval_step = self.state.global_step
            self.state.metrics.update(metrics)
            self._metrics_api.publish(metrics, step=self.state.global_step)
            return metrics
        finally:
            self._busy = False
            self._student_sampler = None

    def evaluate(self, eval_dataset: Iterable[Mapping[str, Any]] | None = None):
        """Synchronous facade for sampled-token OPSD evaluation."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.evaluate_async(eval_dataset))
        raise RuntimeError(
            "Use await evaluate_async() inside an existing event loop."
        )

    def _prompts(self, rows: Sequence[Mapping[str, Any]]):
        """Render separate student and privileged teacher prompt tokens."""
        return [
            prepare_opsd_prompt(
                row, self._tokenizer, config=self.args, row_index=index
            )
            for index, row in enumerate(rows)
        ]

    async def step_async(self, rows: Sequence[Mapping[str, Any]]):
        """Run prompt, rollout, scoring, advantage, and optimizer phases."""
        self._ensure_run_started()
        self._enter()
        self._requires_restart = True
        try:
            # Phase 4: render independent student and privileged teacher prompts.
            prompts = await asyncio.to_thread(self._prompts, rows)
            if self._student_sampler is None:
                await self._refresh_student_sampler()
            # Phase 5: sample on-policy completions, score them, and build Datums.
            samples = await self.execution_plan.materialize(
                prompts, sampler=self._student_sampler,
                teacher_client=self._teacher_client, config=self.args,
                behavior_policy_version=self.state.behavior_policy_version,
                seed_offset=self.state.global_step,
                sampling_params_factory=trio.SamplingParams,
                model_input_factory=trio.ModelInput.from_ints,
            )
            adam = optimizer_params(
                self.args,
                trio.AdamParams,
                step=self.state.optimizer_steps + 1,
                total_steps=planned_update_total(
                    self.args, self.train_dataset
                ),
            )
            # Phase 6: submit the selected PyTRIO objective and optimizer step.
            update = await self.execution_plan.update(
                self._training_client, samples, config=self.args,
                optimizer_params=adam,
            )
            self.state.global_step += 1
            self.state.optimizer_steps += 1
            self.state.behavior_policy_version += 1
            self._sampling_seed_offset += len(prompts)
            input_tokens = sum(len(prompt.student_tokens) for prompt in prompts)
            output_tokens = sum(len(sample.rollout.completion_tokens) for sample in samples)
            train_tokens = compute_train_tokens([sample.datum for sample in samples])
            self._sample_input_tokens += input_tokens
            self._sample_output_tokens += output_tokens
            self._total_tokens += train_tokens
            remote_metrics = _remote_metrics(update.forward, update.optimizer)
            reverse_kl = sum(
                student - teacher
                for sample in samples
                for student, teacher in zip(
                    sample.rollout.behavior_logprobs,
                    sample.teacher_logprobs,
                    strict=True,
                )
            ) / max(1, output_tokens)
            metrics = {
                **remote_metrics,
                "distill/reverse_kl_sampled": reverse_kl,
                "optim/lr": adam.learning_rate,
                "data/input_tokens": float(train_tokens),
                "data/prompts": float(len(prompts)),
                "data/completions": float(len(samples)),
                "data/completion_tokens": float(output_tokens),
                "usage/train_tokens": float(train_tokens),
                "usage/train_tokens_total": float(self._total_tokens),
                "usage/sample_input_tokens": float(input_tokens),
                "usage/sample_output_tokens": float(output_tokens),
                "usage/sample_input_tokens_total": float(self._sample_input_tokens),
                "usage/sample_output_tokens_total": float(self._sample_output_tokens),
            }
            if self.train_dataset is not None and hasattr(self.train_dataset, "__len__"):
                metrics["train/epoch"] = self.state.data_cursor / max(
                    1, len(self.train_dataset)
                )
            self.state.metrics = metrics
            self._metrics_api.record(
                metrics,
                step=self.state.global_step,
                weights={
                    "distill/reverse_kl_sampled": max(1, output_tokens),
                    "train/loss": max(1, train_tokens),
                },
            )
            if self.args.checkpoint.save_every and (
                self.state.global_step % self.args.checkpoint.save_every == 0
            ):
                await self._save_state_async()
            if self._checkpoint.enabled and self.state.checkpoint_path:
                self._checkpoint.publish(self)
            if self._sampler_checkpoint.due(self.state.global_step):
                await self._sampler_checkpoint.save_async(
                    self._training_client, self.state, self._metrics_api
                )
                if self._checkpoint.enabled and self.state.checkpoint_path:
                    self._checkpoint.publish(self)
            # Phase 7: invalidate the old sampler before the next rollout batch.
            self._student_sampler = None
            self._requires_restart = False
            return metrics
        finally:
            self._busy = False

    async def train_async(self, *, stop_after_step: int | None = None):
        """Consume training rows in batches until the configured step limit."""
        progress = None
        train_started = time.perf_counter()
        initial_step = self.state.global_step
        initial_tokens = self._total_tokens
        try:
            self._ensure_run_started()
            if self.train_dataset is None:
                raise ValueError("train_dataset is required for train_async().")
            limit, _ = training_limit(self.args, self.state.global_step, stop_after_step)
            if limit is None and self.args.training.epochs is not None:
                limit = planned_update_total(self.args, self.train_dataset)
            if self.args.training.epochs is not None or self.args.training.max_steps is not None:
                if hasattr(self.train_dataset, "__len__") and hasattr(
                    self.train_dataset, "__getitem__"
                ):
                    batches = iter_training_batches(
                        self.train_dataset,
                        self.args.training.batch_size,
                        self.state.data_cursor,
                    )
                else:
                    if self.args.training.epochs is not None:
                        raise ValueError("OPSD epoch training requires a replayable dataset.")
                    batches = iter_batches(self.train_dataset, self.args.training.batch_size)
            else:
                batches = iter_batches(self.train_dataset, self.args.training.batch_size)
            if self.args.evaluation.before_train and self.eval_dataset is not None and self._last_eval_step is None:
                await self.evaluate_async(self.eval_dataset)
            progress = tqdm(
                total=planned_update_total(self.args, self.train_dataset),
                initial=self.state.global_step,
                desc="OPSD train",
                unit="step",
                dynamic_ncols=True,
                leave=False,
            )
            for batch in batches:
                if limit is not None and self.state.global_step >= limit:
                    break
                if hasattr(batch, "rows") and hasattr(batch, "end_cursor"):
                    rows = batch.rows
                    end_cursor = batch.end_cursor
                elif isinstance(batch, tuple) and len(batch) == 3:
                    rows, end_cursor, _ = batch
                else:
                    rows = batch
                    end_cursor = self.state.data_cursor + len(rows)
                previous_cursor = self.state.data_cursor
                self.state.data_cursor = end_cursor
                try:
                    await self.step_async(rows)
                except BaseException:
                    self.state.data_cursor = previous_cursor
                    raise
                progress.update(1)
                write_step_progress(
                    progress,
                    self.state.metrics,
                    OPD_TRAIN_FIELDS,
                    log_callback=self._run_reporter.log_step,
                )
            if self.eval_dataset is not None and self.args.evaluation.after_train:
                await self.evaluate_async(self.eval_dataset)
            if self.state.global_step > 0 and self._sampler_checkpoint.due(
                self.state.global_step, final=True
            ):
                await self._sampler_checkpoint.save_async(
                    self._training_client, self.state, self._metrics_api, final=True
                )
            if self._checkpoint.enabled and self.state.global_step > 0 and not self.state.checkpoint_path:
                await self._save_state_async(final=True)
            if self._checkpoint.enabled and self.state.checkpoint_path:
                self._checkpoint.publish(self)
            if self.state.global_step > 0:
                elapsed = time.perf_counter() - train_started
                summary = {
                    "time/train_runtime": elapsed,
                    "time/train_steps_per_second": (
                        self.state.global_step - initial_step
                    ) / elapsed,
                    "time/train_tokens_per_second": (
                        self._total_tokens - initial_tokens
                    ) / elapsed,
                    "usage/train_tokens_total": float(self._total_tokens),
                    "usage/sample_input_tokens_total": float(
                        self._sample_input_tokens
                    ),
                    "usage/sample_output_tokens_total": float(
                        self._sample_output_tokens
                    ),
                }
                self.state.metrics.update(summary)
                self._metrics_api.publish(
                    summary,
                    step=self.state.global_step,
                )
            self._metrics_api.flush(step=self.state.global_step)
        finally:
            if progress is not None:
                progress.close()
            await self.close()
        return self.state

    async def close(self) -> None:
        """Close the owned student and fixed-teacher clients."""
        self._student_sampler = None
        self._metrics_api.finish(state="success", flush=False)
        self._artifacts.release_reservation()
        if self._artifacts.started:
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
        for client in (self._training_client, self._teacher_client, self._service_client):
            close = getattr(client, "close", None)
            if callable(close):
                result = close()
                if hasattr(result, "__await__"):
                    await result

    def step(self, rows: Sequence[Mapping[str, Any]]):
        """Synchronous facade for one OPSD update."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.step_async(rows))
        raise RuntimeError("Use await step_async() inside an existing event loop.")

    def train(self, *, stop_after_step: int | None = None):
        """Synchronous facade for OPSD dataset training."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.train_async(stop_after_step=stop_after_step))
        raise RuntimeError("Use await train_async() inside an existing event loop.")
