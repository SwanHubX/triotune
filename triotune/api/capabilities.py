"""Best-effort PyTRIO capability lookup and conservative request validation.

Capability discovery is advisory: unavailable/partial responses never turn into
false claims that a model or operation is unsupported. Explicit negative
availability and known local request bounds can still fail before submission.
"""

from __future__ import annotations

import asyncio
import inspect
import math
import re
import threading
import time
import weakref
from dataclasses import dataclass, field, replace
from typing import Any, Literal


CAPABILITY_TTL_SECONDS = 60.0
DEPLOYMENT_RANK_MANIFEST_VERSION = "pytrio-0.2.13-deployment-reference-v1"
MAX_SAMPLES_PER_PROMPT = 32
DEFAULT_MAX_REQUEST_BYTES = 128 * 1024 * 1024

# Versioned facts confirmed against the PyTRIO 0.2.13 workspace deployment.
# Exact IDs only: custom IDs are never classified by a family-name substring.
DEPLOYMENT_RANK_LIMITS = {
    "qwen/qwen3.5-4b": 128,
    "qwen/qwen3.5-4b:peft:256k": 128,
    "qwen/qwen3.8-27b": 128,
    "qwen/qwen4-35b-a3b": 64,
}
DEPLOYMENT_CONTEXT_LIMITS = {
    "qwen/qwen3.5-4b": 65536,
    "qwen/qwen3.5-4b:peft:256k": 262144,
    "qwen/qwen3.8-27b": 65536,
    "qwen/qwen4-35b-a3b": 65536,
}


@dataclass(frozen=True)
class OperationCapability:
    available: bool | None = None
    max_batch_size: int | None = None
    max_tokens_per_request: int | None = None
    max_seq_len: int | None = None
    max_output_tokens: int | None = None
    max_request_bytes: int | None = None


@dataclass(frozen=True)
class ImageCapability:
    """Independent image-operation evidence; no service fields are invented.

    PyTRIO 0.2.13 exposes no modality fields. A caller may attach reviewed
    deployment documentation or a real validation record via the registry.
    ``expires_at`` is a UTC Unix timestamp, unlike snapshot monotonic time.
    """

    status: Literal["supported", "unsupported", "unknown"] = "unknown"
    source: str | None = None
    source_ref: str | None = None
    expires_at: float | None = None
    version: str | None = None

    def __post_init__(self):
        if self.status not in {"supported", "unsupported", "unknown"}:
            raise ValueError("Invalid image capability status.")
        if self.status != "unknown" and (not self.source or not self.source_ref):
            raise ValueError("Image capability evidence requires source and source_ref.")
        if self.expires_at is not None and (
            isinstance(self.expires_at, bool) or not isinstance(self.expires_at, (int, float))
            or not math.isfinite(self.expires_at)
        ):
            raise ValueError("Image capability expires_at must be a finite timestamp.")

    @property
    def effective_status(self):
        if self.expires_at is not None and self.expires_at <= time.time():
            return "unknown"
        return self.status


@dataclass(frozen=True)
class ImageCapabilityEvidence:
    """An operation fact bound to one service session and explicit deployment."""

    model_id: str
    operation: Literal["training", "sampling", "scoring"]
    capability: ImageCapability
    workspace_id: str | None = None
    deployment_id: str | None = None
    service_version: str | None = None

    def __post_init__(self):
        if not isinstance(self.model_id, str) or not self.model_id.strip():
            raise ValueError("Image evidence model_id must be non-empty.")
        if self.operation not in {"training", "sampling", "scoring"}:
            raise ValueError("Invalid image evidence operation.")
        if not isinstance(self.capability, ImageCapability):
            raise TypeError("Image evidence requires ImageCapability.")
        if self.capability.source not in {"server", "deployment_doc", "validation"}:
            raise ValueError("Image evidence source must be server, deployment_doc or validation.")
        if self.capability.expires_at is None or not self.capability.version:
            raise ValueError("Image evidence requires expiry and an evidence version.")


@dataclass(frozen=True)
class ModelCapability:
    model_id: str
    max_context_length: int | None = None
    training: OperationCapability | None = None
    sampling: OperationCapability | None = None
    image_training: ImageCapability = field(default_factory=ImageCapability)
    image_sampling: ImageCapability = field(default_factory=ImageCapability)
    image_scoring: ImageCapability = field(default_factory=ImageCapability)


@dataclass(frozen=True)
class CapabilitySnapshot:
    models: dict[str, ModelCapability]
    fetched_at: float
    workspace_id: str | None = None
    deployment_id: str | None = None
    service_version: str | None = None

    def model(self, model_id: str) -> ModelCapability | None:
        return self.models.get(normalize_model_id(model_id))


def normalize_model_id(model_id: Any) -> str:
    """Normalize harmless whitespace/case variation for capability matching."""
    return model_id.strip().casefold() if isinstance(model_id, str) else ""


def _get(value: Any, name: str, default=None):
    return value.get(name, default) if isinstance(value, dict) else getattr(value, name, default)


def _positive_limit(value: Any) -> int | None:
    return value if type(value) is int and value > 0 else None


def _operation(value: Any) -> OperationCapability | None:
    if value is None:
        return None
    available = _get(value, "available")
    return OperationCapability(
        available=available if type(available) is bool else None,
        max_batch_size=_positive_limit(_get(value, "max_batch_size")),
        max_tokens_per_request=_positive_limit(_get(value, "max_tokens_per_request")),
        max_seq_len=_positive_limit(_get(value, "max_seq_len")),
        max_output_tokens=_positive_limit(_get(value, "max_output_tokens")),
        max_request_bytes=_positive_limit(_get(value, "max_request_bytes")),
    )


def normalize_capabilities(response: Any) -> CapabilitySnapshot:
    """Normalize SDK models/objects while treating empty fields as unknown."""
    items = _get(response, "supported_models", None)
    models = {}
    if isinstance(items, (list, tuple)):
        for item in items:
            model_id = _get(item, "model_name")
            key = normalize_model_id(model_id)
            if not key:
                continue
            models[key] = ModelCapability(
                model_id=model_id.strip(),
                max_context_length=_positive_limit(_get(item, "max_context_length")),
                training=_operation(_get(item, "training")),
                sampling=_operation(_get(item, "sampling")),
            )
    return CapabilitySnapshot(
        models, time.monotonic(),
        *(_identity_field(response, name) for name in _SCOPE_FIELDS),
    )


_SCOPE_FIELDS = ("workspace_id", "deployment_id", "service_version")


def _identity_field(value, name):
    result = _get(value, name)
    return result if isinstance(result, str) and result else None


def _service_scope(service):
    # PyTRIO exposes the workspace identity as ``workspace_cuid``. Keep the
    # normalized snapshot/evidence name as workspace_id, but read the SDK's
    # actual field when deciding whether a service cache is still in scope.
    workspace_id = _identity_field(service, "workspace_cuid") or _identity_field(service, "workspace_id")
    return (workspace_id, *(_identity_field(service, name) for name in _SCOPE_FIELDS[1:]),
            _identity_field(service, "base_url"))


def _service_scope_field(service, name):
    if name == "workspace_id":
        return _identity_field(service, "workspace_cuid") or _identity_field(service, "workspace_id")
    return _identity_field(service, name)


def validate_image_operation(model, operation, *, component):
    """Reject explicit negatives only; return unknown without trying a request."""
    if operation not in {"training", "sampling", "scoring"}:
        raise ValueError(f"Invalid image operation {operation!r}.")
    capability = getattr(model, "image_" + operation, ImageCapability())
    status = capability.effective_status
    if status == "unsupported":
        raise ValueError(
            f"{component} model {model.model_id!r} image_{operation}=unsupported; "
            f"source={capability.source}:{capability.source_ref}."
        )
    return status


def validate_image_config_capability(args, model, *, component, operations):
    """Check each actual component operation when image input is enabled."""
    if not getattr(getattr(getattr(args, "data", None), "media", None), "enabled", False):
        return {}
    return {operation: validate_image_operation(model, operation, component=component)
            for operation in operations}


class CapabilityRegistry:
    """TTL cache keyed by client identity, with explicit invalidation support."""

    def __init__(self, ttl_seconds: float = CAPABILITY_TTL_SECONDS):
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive.")
        self.ttl_seconds = ttl_seconds
        self._cache: dict[int, tuple[Any, CapabilitySnapshot]] = {}
        self._lock = threading.RLock()
        self._scopes = {}
        self._image_evidence = {}

    def set_image_evidence(self, service, evidence):
        """Attach reviewed facts to this exact session, never to a global ID.

        Records expire independently of the 60-second discovery cache. Current
        SDK responses carry no image fields; future explicit service fields
        must first be converted to records by a verified schema adapter.
        """
        records = tuple(evidence)
        if any(not isinstance(item, ImageCapabilityEvidence) for item in records):
            raise TypeError("Expected ImageCapabilityEvidence records.")
        with self._lock:
            cached = self._cache.get(id(service))
            response_scope = (
                tuple(getattr(cached[1], name) for name in _SCOPE_FIELDS)
                if cached is not None and cached[0]() is service else None
            )
            self._image_evidence[id(service)] = (
                self._ref(service), _service_scope(service), records, response_scope,
            )
            self._prune()

    def _with_image_evidence(self, service, snapshot):
        with self._lock:
            entry = self._image_evidence.get(id(service))
            response_scope = tuple(getattr(snapshot, name) for name in _SCOPE_FIELDS)
            if entry is not None and entry[0]() is service and entry[3] is None:
                entry = (*entry[:3], response_scope)
                self._image_evidence[id(service)] = entry
        if entry is None or entry[0]() is not service or entry[1] != _service_scope(service):
            return snapshot
        if entry[3] != response_scope:
            return snapshot
        models = dict(snapshot.models)
        groups = {}
        for record in entry[2]:
            if record.capability.effective_status == "unknown":
                continue
            if any(getattr(record, name) is not None and getattr(record, name) != (
                getattr(snapshot, name) or _service_scope_field(service, name)
            ) for name in _SCOPE_FIELDS):
                continue
            key = normalize_model_id(record.model_id)
            groups.setdefault((key, record.operation), []).append(record.capability)
        for (key, operation), facts in groups.items():
            # A current service declaration outranks supplemental records.
            candidates = [fact for fact in facts if fact.source == "server"] or facts
            states = {fact.status for fact in candidates}
            capability = candidates[-1] if len(states) == 1 else ImageCapability(
                source="conflicting_evidence", source_ref=", ".join(f.source_ref for f in candidates)
            )
            model = models.get(key, ModelCapability(key))
            models[key] = replace(model, **{"image_" + operation: capability})
        return replace(snapshot, models=models)

    @staticmethod
    def _ref(value):
        try:
            return weakref.ref(value)
        except TypeError:
            return lambda: value

    async def get(self, service: Any, *, refresh: bool = False) -> CapabilitySnapshot | None:
        key = id(service)
        now = time.monotonic()
        with self._lock:
            cached = self._cache.get(key)
            if (not refresh and cached is not None and cached[0]() is service
                    and self._scopes.get(key) == _service_scope(service)):
                snapshot = cached[1]
                if now - snapshot.fetched_at < self.ttl_seconds:
                    return self._with_image_evidence(service, snapshot)
        method = getattr(service, "get_server_capabilities_async", None)
        is_async = callable(method)
        if not is_async:
            method = getattr(service, "get_server_capabilities", None)
        if not callable(method):
            return None
        try:
            value = method() if is_async else await asyncio.to_thread(method)
            if inspect.isawaitable(value):
                value = await value
            result_async = getattr(value, "result_async", None)
            if callable(result_async):
                value = result_async()
                if asyncio.iscoroutine(value):
                    value = await value
            else:
                result = getattr(value, "result", None)
                if callable(result):
                    value = await asyncio.to_thread(result)
            snapshot = normalize_capabilities(value)
        except Exception:
            # Capability endpoints may be absent, permission-gated or briefly
            # unavailable. Callers continue with SDK/server-side validation.
            return None
        with self._lock:
            self._cache[key] = (self._ref(service), snapshot)
            self._scopes[key] = _service_scope(service)
            self._prune()
        return self._with_image_evidence(service, snapshot)

    def invalidate(self, service: Any) -> None:
        with self._lock:
            entry = self._cache.get(id(service))
            if entry is not None and entry[0]() is service:
                del self._cache[id(service)]
                self._scopes.pop(id(service), None)
            self._image_evidence.pop(id(service), None)

    def get_sync(self, service: Any, *, refresh: bool = False) -> CapabilitySnapshot | None:
        """Synchronous counterpart for existing synchronous trainer creation."""
        key = id(service)
        now = time.monotonic()
        with self._lock:
            cached = self._cache.get(key)
            if (not refresh and cached is not None and cached[0]() is service
                    and self._scopes.get(key) == _service_scope(service)):
                if now - cached[1].fetched_at < self.ttl_seconds:
                    return self._with_image_evidence(service, cached[1])
        method = getattr(service, "get_server_capabilities", None)
        if not callable(method):
            return None
        try:
            value = method()
            if asyncio.iscoroutine(value) or hasattr(value, "__await__"):
                return None
            result = getattr(value, "result", None)
            if callable(result):
                value = result()
            snapshot = normalize_capabilities(value)
        except Exception:
            return None
        with self._lock:
            self._cache[key] = (self._ref(service), snapshot)
            self._scopes[key] = _service_scope(service)
            self._prune()
        return self._with_image_evidence(service, snapshot)

    def _prune(self):
        for key in [key for key, (ref, _) in self._cache.items() if ref() is None]:
            self._cache.pop(key, None)
            self._scopes.pop(key, None)
        while len(self._cache) > 128:
            key = next(iter(self._cache))
            self._cache.pop(key)
            self._scopes.pop(key, None)
        for key in [key for key, (ref, *_) in self._image_evidence.items() if ref() is None]:
            self._image_evidence.pop(key, None)
        while len(self._image_evidence) > 128:
            self._image_evidence.pop(next(iter(self._image_evidence)))


CAPABILITIES = CapabilityRegistry()
_CLIENT_BINDINGS: dict[int, tuple[Any, Any, str, str]] = {}
_CLIENT_BINDINGS_LOCK = threading.Lock()
_SNAPSHOT_UNSET = object()


def _client_ref(value):
    try:
        return weakref.ref(value)
    except TypeError:
        return lambda: value


def bind_client(client: Any, service: Any, model_id: str, operation: str) -> Any:
    """Associate a PyTRIO client with the service capability snapshot it uses."""
    with _CLIENT_BINDINGS_LOCK:
        _CLIENT_BINDINGS[id(client)] = (
            _client_ref(client), _client_ref(service), model_id, operation
        )
        for key in [key for key, (ref, _, _, _) in _CLIENT_BINDINGS.items() if ref() is None]:
            _CLIENT_BINDINGS.pop(key, None)
        while len(_CLIENT_BINDINGS) > 256:
            _CLIENT_BINDINGS.pop(next(iter(_CLIENT_BINDINGS)))
    return client


def bind_service(service: Any, service_factory=None) -> Any:
    """Register a ServiceClient as its own capability query source."""
    bind_client(service, service, "", "service")
    return service


def _client_binding(client: Any):
    with _CLIENT_BINDINGS_LOCK:
        entry = _CLIENT_BINDINGS.get(id(client))
        if entry is None or entry[0]() is not client:
            return None
        service = entry[1]()
        return (client, service, entry[2], entry[3]) if service is not None else None


def _request_values(args, kwargs):
    prompt = kwargs.get("prompt", args[0] if args else None)
    params = kwargs.get("sampling_params", args[2] if len(args) > 2 else None)
    count = kwargs.get("num_samples", args[1] if len(args) > 1 else 1)
    return prompt, params, count


async def validate_client_request(client: Any, method: str, args, kwargs) -> None:
    """Shared preflight for every sampler call routed through client_api."""
    if method == "create_sampling_client":
        model_id = kwargs.get("base_model")
        if isinstance(model_id, str):
            capability = await validate_operation(client, model_id, "sampling")
            return capability
        return
    binding = _client_binding(client)
    snapshot = None
    if binding is not None and method in {"forward_backward", "forward_backward_custom", "forward"}:
        _, service, _, _ = binding
        snapshot = await CAPABILITIES.get(service)
    validate_training_data(client, method, args, kwargs, snapshot=snapshot)
    if method != "sample":
        return
    prompt, params, count = _request_values(args, kwargs)
    binding = _client_binding(client)
    model_id = None
    if binding is not None:
        _, service, model_id, _ = binding
        await validate_operation(service, model_id, "sampling")
    validate_samples_per_prompt(count, model_id=model_id)
    if prompt is not None and params is not None:
        if binding is not None:
            snapshot = await CAPABILITIES.get(service)
            model = snapshot.model(model_id) if snapshot is not None else None
        else:
            model = None
        request_limit = (
            model.sampling.max_request_bytes
            if model is not None and model.sampling is not None
            else None
        )
        validate_sampling_request(
            prompt, params, count, model_id=model_id,
            max_request_bytes=request_limit,
        )
        validate_sampling_budget(model, prompt, params)


def validate_client_request_sync(client: Any, method: str, args, kwargs) -> None:
    """Synchronous counterpart for direct calls through :func:`client_api.call`."""
    if method == "create_sampling_client":
        model_id = kwargs.get("base_model")
        if isinstance(model_id, str):
            validate_operation_sync(client, model_id, "sampling")
        return
    binding = _client_binding(client)
    snapshot = None
    model_id = None
    if binding is not None:
        _, service, model_id, _ = binding
        if method in {"forward_backward", "forward_backward_custom", "forward"}:
            snapshot = CAPABILITIES.get_sync(service)
    validate_training_data(client, method, args, kwargs, snapshot=snapshot)
    if method != "sample":
        return
    prompt, params, count = _request_values(args, kwargs)
    if binding is not None:
        _, service, model_id, _ = binding
        model = validate_operation_sync(service, model_id, "sampling")
    else:
        model = None
    validate_samples_per_prompt(count, model_id=model_id)
    if prompt is not None and params is not None:
        request_limit = (
            model.sampling.max_request_bytes
            if model is not None and model.sampling is not None
            else None
        )
        validate_sampling_request(
            prompt, params, count, model_id=model_id,
            max_request_bytes=request_limit,
        )
        validate_sampling_budget(model, prompt, params)


def bind_created_client(service: Any, method: str, result: Any, kwargs) -> Any:
    """Track clients returned by public PyTRIO factories and snapshot exports."""
    parent = _client_binding(service)
    if method in {"create_sampling_client", "create_lora_training_client"}:
        model_id = kwargs.get("base_model")
        if isinstance(model_id, str):
            bind_client(result, service, model_id, "sampling" if method == "create_sampling_client" else "training")
    elif method == "save_weights_and_get_sampling_client" and parent is not None:
        _, capability_service, model_id, _ = parent
        bind_client(result, capability_service, model_id, "sampling")
    return result


async def validate_operation(service: Any, model_id: str, operation: str) -> ModelCapability | None:
    """Reject only an explicit unsupported result; unknown stays unknown."""
    snapshot = await CAPABILITIES.get(service)
    model = snapshot.model(model_id) if snapshot is not None else None
    if model is None:
        return None
    capability = getattr(model, operation, None)
    if capability is not None and capability.available is False:
        raise ValueError(
            f"PyTRIO model {model_id!r} explicitly reports {operation} unavailable."
        )
    return model


def validate_trainer_config_capability(args: Any, model: ModelCapability | None, model_id: str, *, component="actor") -> None:
    """Validate configured sequence/generation budgets against live context."""
    validate_image_config_capability(args, model, component=component, operations=("training",))
    if model is None:
        return
    data = getattr(args, "data", None)
    data_budget = getattr(data, "max_length", None)
    training_context = (
        (model.training.max_seq_len if model.training is not None else None)
        or model.max_context_length
    )
    if (
        type(data_budget) is int
        and training_context is not None
        and data_budget > training_context
    ):
        raise ValueError(
            f"data.max_length={data_budget} exceeds the known {training_context}-token "
            f"training sequence limit for model {model_id!r}."
        )
    rollout = getattr(args, "rollout", None)
    sampling_context = (
        (model.sampling.max_seq_len if model.sampling is not None else None)
        or model.max_context_length
    )
    if rollout is not None:
        for name in ("max_tokens", "max_length", "max_completion_length"):
            budget = getattr(rollout, name, None)
            if (
                type(budget) is int
                and sampling_context is not None
                and budget > sampling_context
            ):
                raise ValueError(
                    f"rollout.{name}={budget} exceeds the known {sampling_context}-token context "
                    f"for model {model_id!r}."
            )


def validate_policy_config_capability(config: Any, model: ModelCapability | None) -> None:
    """Check standalone infer/eval/Agent generation budgets after discovery."""
    if model is None:
        return
    context = (
        (model.sampling.max_seq_len if model.sampling is not None else None)
        or model.max_context_length
    )
    if context is None:
        return
    task_type = getattr(config, "task_type", "text")
    if task_type == "agent":
        agent = getattr(config, "agent", None)
        budget = getattr(getattr(agent, "limits", None), "max_context_tokens", None)
        if type(budget) is int and budget > context:
            raise ValueError(
                f"agent.max_context_tokens={budget} exceeds the known "
                f"{context}-token context for model {model.model_id!r}."
            )
        return
    sampling = getattr(config, "sampling", None)
    budget = getattr(sampling, "max_tokens", None)
    if type(budget) is int and budget > context:
        raise ValueError(
            f"sampling.max_tokens={budget} exceeds the known {context}-token "
            f"context for model {model.model_id!r}."
        )


def validate_operation_sync(service: Any, model_id: str, operation: str) -> ModelCapability | None:
    """Synchronous operation preflight with the same fail-open unknown rule."""
    snapshot = CAPABILITIES.get_sync(service)
    model = snapshot.model(model_id) if snapshot is not None else None
    if model is None:
        return None
    capability = getattr(model, operation, None)
    if capability is not None and capability.available is False:
        raise ValueError(
            f"PyTRIO model {model_id!r} explicitly reports {operation} unavailable."
        )
    return model


def validate_sampling_budget(model: ModelCapability | None, prompt: Any, params: Any) -> int | None:
    """Fit a rendered request to known prompt, output, and context limits."""
    operation = model.sampling if model is not None else None
    context_limit = (
        (operation.max_seq_len if operation is not None else None)
        or (model.max_context_length if model is not None else None)
    )
    if context_limit is None:
        return None
    try:
        prompt_tokens = len(prompt)
    except (TypeError, ValueError):
        # Image token estimates may be unavailable or incomplete.
        return None
    max_tokens = (
        params.get("max_tokens")
        if isinstance(params, dict)
        else getattr(params, "max_tokens", None)
    )
    available = context_limit - prompt_tokens
    if available <= 0:
        raise ValueError(
            f"Rendered prompt ({prompt_tokens} tokens) leaves no generation budget; "
            f"context limit is {context_limit} tokens."
        )
    if type(max_tokens) is not int:
        return max_tokens
    output_limit = operation.max_output_tokens if operation is not None else None
    effective = min(max_tokens, available)
    if type(output_limit) is int:
        effective = min(effective, output_limit)
    if effective <= 0:
        raise ValueError(
            f"Rendered prompt ({prompt_tokens} tokens) leaves no generation budget; "
            f"context limit is {context_limit} tokens and output limit is "
            f"{output_limit if output_limit is not None else 'unknown'}."
        )
    if effective < max_tokens:
        if isinstance(params, dict):
            params["max_tokens"] = effective
        else:
            try:
                params.max_tokens = effective
            except (AttributeError, TypeError, ValueError):
                # Immutable compatibility objects retain server-side checks.
                pass
    return effective


def validate_samples_per_prompt(num_samples: int, *, model_id: str | None = None) -> None:
    """Apply the documented inclusive per-prompt candidate limit."""
    if type(num_samples) is not int or num_samples < 1:
        raise ValueError("num_samples must be a positive integer.")
    if num_samples > MAX_SAMPLES_PER_PROMPT:
        suffix = f" for model {model_id!r}" if model_id else ""
        raise ValueError(
            f"num_samples={num_samples} exceeds the per-prompt limit "
            f"{MAX_SAMPLES_PER_PROMPT}{suffix}."
        )


def validate_training_rank(model_id: str, rank: int) -> None:
    """Validate positivity and only enforce exact, versioned deployment facts."""
    if type(rank) is not int or rank < 1:
        raise ValueError("LoRA rank must be a positive integer.")
    maximum = DEPLOYMENT_RANK_LIMITS.get(normalize_model_id(model_id))
    if maximum is not None and rank > maximum:
        raise ValueError(
            f"LoRA rank {rank} exceeds the known deployment limit {maximum} "
            f"for model {model_id!r}."
        )


def sampling_request_bytes(prompt: Any, sampling_params: Any, num_samples: int) -> int | None:
    """Estimate the serialized PyTRIO request body, excluding generated output."""
    try:
        from pytrio.client.sampling import build_sample_request

        request = build_sample_request(
            prompt,
            num_samples=num_samples,
            sampling_params=sampling_params,
            include_prompt_logprobs=False,
            topk_prompt_logprobs=0,
            return_text=True,
            return_token_logprobs=True,
        )
        return len(request.model_dump_json(exclude_none=True).encode("utf-8"))
    except Exception:
        # A prompt-only estimate would omit sampling parameters and request
        # metadata, so it is not a safe upper bound for the wire body.
        return None


def validate_sampling_request(
    prompt: Any,
    sampling_params: Any,
    num_samples: int,
    *,
    model_id=None,
    max_request_bytes: int | None = DEFAULT_MAX_REQUEST_BYTES,
) -> int | None:
    """Check the per-prompt candidate cap and known serialized request bytes."""
    validate_samples_per_prompt(num_samples, model_id=model_id)
    size = sampling_request_bytes(prompt, sampling_params, num_samples)
    if max_request_bytes is not None and size is not None and size > max_request_bytes:
        raise ValueError(
            f"Serialized sampling request is {size} bytes; the known deployment "
            f"request limit is {max_request_bytes} bytes."
        )
    return size


@dataclass(frozen=True)
class SamplingRequestSummary:
    prompt_count: int
    candidate_count: int
    request_bytes: int | None
    max_candidates_per_prompt: int


def summarize_sampling_requests(requests) -> SamplingRequestSummary:
    """Aggregate prompt, candidate and serialized byte counts for one call group."""
    prompt_count = candidate_count = max_candidates = 0
    request_bytes = 0
    complete_size = True
    for prompt, params, num_samples in requests:
        validate_samples_per_prompt(num_samples)
        size = sampling_request_bytes(prompt, params, num_samples)
        if size is None:
            complete_size = False
        else:
            request_bytes += size
        prompt_count += 1
        candidate_count += num_samples
        max_candidates = max(max_candidates, num_samples)
    return SamplingRequestSummary(
        prompt_count,
        candidate_count,
        request_bytes if complete_size else None,
        max_candidates,
    )


def validate_sampling_batch(requests, *, max_request_bytes: int = DEFAULT_MAX_REQUEST_BYTES):
    """Validate one logical multi-prompt request against its aggregate wire size.

    PyTRIO 0.2.13's public sampler currently sends one prompt per request. The
    helper also supports callers that assemble a multi-prompt request and
    checks the aggregate body without applying byte limits per prompt.
    """
    summary = summarize_sampling_requests(requests)
    if summary.request_bytes is not None and summary.request_bytes > max_request_bytes:
        raise ValueError(
            f"Sampling request contains {summary.prompt_count} prompts and "
            f"{summary.candidate_count} candidates across {summary.request_bytes} "
            f"serialized bytes; the request limit is {max_request_bytes} bytes."
        )
    return summary


def partition_sampling_requests(requests, *, max_request_bytes: int = DEFAULT_MAX_REQUEST_BYTES):
    """Group independent prompt requests so each aggregate submission stays bounded."""
    groups, current, current_bytes = [], [], 0
    for request in requests:
        prompt, params, count = request
        validate_samples_per_prompt(count)
        size = sampling_request_bytes(prompt, params, count)
        if size is None:
            # Unknown serialization size is preserved as a one-request group;
            # the SDK remains the authority for its final wire representation.
            if current:
                groups.append(current)
                current, current_bytes = [], 0
            groups.append([request])
            continue
        if size > max_request_bytes:
            raise ValueError(
                f"One prompt request is {size} bytes, exceeding the request limit "
                f"{max_request_bytes} bytes."
            )
        if current and current_bytes + size > max_request_bytes:
            groups.append(current)
            current, current_bytes = [], 0
        current.append(request)
        current_bytes += size
    if current:
        groups.append(current)
    return groups


def validate_config_context_budget(model_id: str | None, budget: int, *, name: str) -> None:
    """Catch configured generation/sequence budgets beyond known model context."""
    if type(budget) is not int or budget <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    context = DEPLOYMENT_CONTEXT_LIMITS.get(normalize_model_id(model_id))
    if context is not None and budget > context:
        raise ValueError(
            f"{name}={budget} exceeds the known {context}-token context for model {model_id!r}."
        )


def _datum_model_input(datum: Any):
    return _get(datum, "model_input")


def validate_training_data(
    client: Any,
    method: str,
    args,
    kwargs,
    *,
    snapshot: CapabilitySnapshot | None | object = _SNAPSHOT_UNSET,
) -> None:
    """Reject a single training sample beyond the known per-sequence limit."""
    if method not in {"forward_backward", "forward_backward_custom", "forward"}:
        return
    binding = _client_binding(client)
    if binding is None:
        return
    _, service, model_id, _ = binding
    if snapshot is _SNAPSHOT_UNSET:
        snapshot = CAPABILITIES.get_sync(service)
    model = snapshot.model(model_id) if snapshot is not None else None
    limits = model.training if model is not None else None
    maximum = (limits.max_seq_len if limits is not None else None)
    if maximum is None and model is not None:
        maximum = model.max_context_length
    if maximum is None:
        return
    data = kwargs.get("data", args[0] if args else None)
    if data is None:
        return
    if not isinstance(data, (list, tuple)):
        data = [data]
    oversized = []
    for index, datum in enumerate(data):
        model_input = _datum_model_input(datum)
        if model_input is None:
            continue
        try:
            length = len(model_input)
        except (TypeError, ValueError):
            continue
        if length > maximum:
            oversized.append((index, length))
    if oversized:
        index, length = oversized[0]
        raise ValueError(
            f"Training sample {index} has {length} input tokens, exceeding model "
            f"{model_id!r} max_seq_len {maximum}; shorten that sample or select a "
            "larger-context deployment."
        )


def classify_remote_error(error: Exception) -> dict[str, Any] | None:
    """Return stable category and retry guidance for remote capacity failures."""
    code = str(getattr(error, "code", "")).casefold().replace("-", "_")
    message = str(error).casefold()
    status = getattr(error, "status_code", None)
    details = getattr(error, "details", None)
    if isinstance(details, dict):
        code = f"{code} {str(details.get('code', '')).casefold()}"
        status = status or details.get("status_code") or details.get("status")
    try:
        status = int(status)
    except (TypeError, ValueError):
        status = None
    capacity = bool(
        status == 429
        or re.search(
            r"rate.?limit|too.?many|capacity|active.?run|overload|resource.?exhaust|resource_exhausted|throttl",
            code + " " + message,
        )
    )
    if not capacity:
        return None
    retryable = (
        getattr(error, "retryable", False) is True
        or status in {429, 503}
        or bool(re.search(r"rate.?limit|too.?many|capacity.?exhaust|overload|resource.?exhaust|throttl", code))
    )
    action = (
        "retry_with_backoff"
        if retryable
        else "reduce_local_concurrency_or_contact_service_admin"
    )
    return {"category": "service_capacity", "retryable": retryable, "action": action}


def annotate_remote_error(error: Exception) -> Exception:
    """Attach actionable retry/terminal capacity classification to SDK errors."""
    classification = classify_remote_error(error)
    if classification is None:
        return error
    retryable = classification["retryable"]
    details = getattr(error, "details", None)
    if isinstance(details, dict):
        details = dict(details)
        existing = details.get("triotune")
        details["triotune"] = (dict(existing) if isinstance(existing, dict) else {}) | classification
        try:
            error.details = details
        except (AttributeError, TypeError):
            pass
    try:
        error.triotune_category = classification["category"]
        error.triotune_classification = classification
        error.triotune_retryable = retryable
        error.triotune_action = classification["action"]
        if retryable:
            error.retryable = True
    except (AttributeError, TypeError):
        pass
    return error


__all__ = [
    "CAPABILITIES", "DEFAULT_MAX_REQUEST_BYTES", "DEPLOYMENT_RANK_LIMITS",
    "DEPLOYMENT_RANK_MANIFEST_VERSION", "bind_client",
    "bind_service",
    "MAX_SAMPLES_PER_PROMPT", "CapabilityRegistry", "CapabilitySnapshot",
    "ModelCapability", "OperationCapability", "normalize_capabilities",
    "ImageCapability", "ImageCapabilityEvidence", "validate_image_operation",
    "validate_image_config_capability",
    "normalize_model_id", "sampling_request_bytes", "validate_operation",
    "validate_operation_sync", "validate_samples_per_prompt", "validate_sampling_request",
    "validate_training_rank", "validate_client_request", "bind_created_client",
    "validate_sampling_budget",
    "SamplingRequestSummary", "summarize_sampling_requests", "validate_sampling_batch",
    "partition_sampling_requests",
    "validate_config_context_budget", "validate_training_data", "annotate_remote_error",
    "classify_remote_error", "validate_client_request_sync",
    "DEPLOYMENT_CONTEXT_LIMITS",
]
