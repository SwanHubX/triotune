"""Scoped processor mappings and small SDK component adapters."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any


def _normal(value: Any) -> str | None:
    return value.strip().casefold() if isinstance(value, str) and value.strip() else None


@dataclass(frozen=True, slots=True)
class ProcessorIdentity:
    """Runtime identity used to select one reviewed processor mapping."""

    model_id: str
    workspace_id: str | None = None
    deployment_id: str | None = None
    revision: str | None = None
    sdk_version: str | None = None
    service_version: str | None = None

    def __post_init__(self) -> None:
        if _normal(self.model_id) is None:
            raise ValueError("Processor identity model_id must be non-empty.")


@dataclass(frozen=True, slots=True)
class ProcessorAdapterMapping:
    """A scoped adapter factory; catch-all mappings are deliberately rejected."""

    name: str
    adapter_factory: Callable[[Any, Any], Any]
    model_ids: tuple[str, ...] = ()
    workspace_ids: tuple[str, ...] = ()
    deployment_ids: tuple[str, ...] = ()
    revisions: tuple[str, ...] = ()
    sdk_versions: tuple[str, ...] = ()
    service_versions: tuple[str, ...] = ()
    processor_source: str = "sdk.get_image_processor"
    tokenizer_source: str = "client.tokenizer"
    template_name: str | None = None
    revision: str | None = None

    _SCOPE_FIELDS = (
        "model_ids", "workspace_ids", "deployment_ids", "revisions",
        "sdk_versions", "service_versions",
    )

    def __post_init__(self) -> None:
        if _normal(self.name) is None:
            raise ValueError("Processor adapter mapping name must be non-empty.")
        if not callable(self.adapter_factory):
            raise TypeError("Processor adapter mapping factory must be callable.")
        if not any(getattr(self, field_name) for field_name in self._SCOPE_FIELDS):
            raise ValueError("Processor adapter mapping must declare at least one scope.")
        for field_name in self._SCOPE_FIELDS:
            values = getattr(self, field_name)
            if not isinstance(values, tuple) or any(_normal(item) is None for item in values):
                raise TypeError(f"Processor adapter mapping {field_name} must contain strings.")
        for field_name in ("processor_source", "tokenizer_source"):
            if _normal(getattr(self, field_name)) is None:
                raise ValueError(f"Processor adapter mapping {field_name} must be non-empty.")

    def matches(self, identity: ProcessorIdentity) -> bool:
        """Match only explicitly scoped identity fields."""
        if not isinstance(identity, ProcessorIdentity):
            raise TypeError("Processor mapping resolution requires ProcessorIdentity.")
        for field_name, identity_name in (
            ("model_ids", "model_id"), ("workspace_ids", "workspace_id"),
            ("deployment_ids", "deployment_id"), ("revisions", "revision"),
            ("sdk_versions", "sdk_version"), ("service_versions", "service_version"),
        ):
            choices = getattr(self, field_name)
            if choices and _normal(getattr(identity, identity_name)) not in {
                _normal(item) for item in choices
            }:
                return False
        return True

    def specificity(self) -> int:
        return sum(bool(getattr(self, field_name)) for field_name in self._SCOPE_FIELDS)


class ProcessorAdapterRegistry:
    """Immutable-after-registration-by-name registry for reviewed mappings."""

    def __init__(self, mappings: Iterable[ProcessorAdapterMapping] = ()) -> None:
        self._mappings: tuple[ProcessorAdapterMapping, ...] = ()
        for mapping in mappings:
            self.register(mapping)

    def register(self, mapping: ProcessorAdapterMapping) -> ProcessorAdapterMapping:
        if not isinstance(mapping, ProcessorAdapterMapping):
            raise TypeError("register() requires a ProcessorAdapterMapping.")
        if any(item.name == mapping.name for item in self._mappings):
            raise ValueError(f"Processor adapter mapping {mapping.name!r} is already registered.")
        self._mappings = (*self._mappings, mapping)
        return mapping

    def resolve(self, identity: ProcessorIdentity) -> ProcessorAdapterMapping | None:
        matches = [item for item in self._mappings if item.matches(identity)]
        if not matches:
            return None
        return max(matches, key=lambda item: item.specificity())

    @property
    def mappings(self) -> tuple[ProcessorAdapterMapping, ...]:
        """Expose a read-only snapshot for diagnostics and tests."""
        return self._mappings


class _SDKImageProcessorAdapter:
    """Combine SDK image sizing with the client's existing chat tokenizer."""

    def __init__(self, component: Any, tokenizer: Any) -> None:
        self.component = component
        self.tokenizer = tokenizer
        self.image_token = getattr(component, "image_token", None) or getattr(tokenizer, "image_token", None)
        self.chat_template = getattr(tokenizer, "chat_template", None)
        if not isinstance(self.image_token, str) or not self.image_token:
            raise ValueError("SDK image processor and client tokenizer expose no image marker.")
        if not callable(getattr(tokenizer, "apply_chat_template", None)):
            raise ValueError("SDK image processor needs the client tokenizer chat-template adapter.")
        estimator = self._resolve_estimator(component)
        if not callable(estimator):
            raise ValueError("SDK image processor exposes no image token length estimator.")
        self._estimator = estimator

    def _resolve_estimator(self, component: Any):
        return (
            getattr(component, "_get_num_multimodal_tokens", None)
            or getattr(component, "get_num_multimodal_tokens", None)
        )

    def apply_chat_template(
        self, messages, *, tokenize=True, return_dict=False,
        return_assistant_tokens_mask=False, add_generation_prompt=False, **kwargs,
    ):
        if not tokenize:
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=add_generation_prompt, **kwargs,
            )
        output = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=return_dict or return_assistant_tokens_mask,
            return_assistant_tokens_mask=return_assistant_tokens_mask,
            add_generation_prompt=add_generation_prompt,
            **kwargs,
        )
        if isinstance(output, Mapping) or hasattr(output, "get"):
            return output
        return {"input_ids": output}

    def _get_num_multimodal_tokens(self, *, image_sizes):
        return self._estimator(image_sizes=image_sizes)


class _QwenSDKImageProcessorAdapter(_SDKImageProcessorAdapter):
    """Use Qwen's native patch estimator and spatial merge configuration."""

    model_name = "Qwen"

    def _resolve_estimator(self, component: Any):
        estimator = super()._resolve_estimator(component)
        if callable(estimator):
            return estimator
        patches = getattr(component, "get_number_of_image_patches", None)
        merge_size = getattr(component, "merge_size", None)
        if not callable(patches) or type(merge_size) is not int or merge_size <= 0:
            raise ValueError(
                f"{self.model_name} SDK image processor needs get_number_of_image_patches() "
                "and a positive integer merge_size."
            )

        def estimate(*, image_sizes):
            counts = []
            for height, width in image_sizes:
                count = patches(height, width)
                if type(count) is not int or count <= 0 or count % merge_size**2:
                    raise ValueError(
                        f"{self.model_name} native image patch count must be positive "
                        "and divisible by merge_size**2."
                    )
                counts.append(count // merge_size**2)
            return {"num_image_tokens": counts}

        return estimate


class _Qwen35SDKImageProcessorAdapter(_QwenSDKImageProcessorAdapter):
    """Adapt the Qwen3.5 SDK image component."""

    model_name = "Qwen3.5"


class _Qwen38SDKImageProcessorAdapter(_QwenSDKImageProcessorAdapter):
    """Adapt the Qwen3.8 SDK image component."""

    model_name = "Qwen3.8"


class _Qwen4SDKImageProcessorAdapter(_QwenSDKImageProcessorAdapter):
    """Adapt Qwen4 patch sizing and its native estimator method aliases."""

    model_name = "Qwen4"

    def _resolve_estimator(self, component: Any):
        estimator = next((getattr(component, name, None) for name in (
            "_get_num_multimodal_tokens", "get_num_multimodal_tokens", "get_num_image_tokens",
        ) if callable(getattr(component, name, None))), None)
        if estimator is not None:
            return estimator
        return super()._resolve_estimator(component)


def _sdk_component_adapter(component: Any, tokenizer: Any) -> Any:
    return _SDKImageProcessorAdapter(component, tokenizer)


def _qwen35_component_adapter(component: Any, tokenizer: Any) -> Any:
    return _Qwen35SDKImageProcessorAdapter(component, tokenizer)


def _qwen4_component_adapter(component: Any, tokenizer: Any) -> Any:
    return _Qwen4SDKImageProcessorAdapter(component, tokenizer)


def _qwen38_component_adapter(component: Any, tokenizer: Any) -> Any:
    return _Qwen38SDKImageProcessorAdapter(component, tokenizer)


BUILTIN_PROCESSOR_MAPPINGS = (
    ProcessorAdapterMapping(
        name="qwen35-sdk-image-component",
        adapter_factory=_qwen35_component_adapter,
        model_ids=("qwen/qwen3.5-4b", "qwen/qwen3.5-4b:peft:256k"),
        template_name="tokenizer.chat_template",
    ),
    ProcessorAdapterMapping(
        name="qwen38-sdk-image-component",
        adapter_factory=_qwen38_component_adapter,
        model_ids=("qwen/qwen3.8-27b",),
        processor_source="sdk.get_image_processor",
        tokenizer_source="client.tokenizer",
        template_name="tokenizer.chat_template",
    ),
    ProcessorAdapterMapping(
        name="qwen4-moe-sdk-image-component",
        adapter_factory=_qwen4_component_adapter,
        model_ids=("qwen/qwen4-35b-a3b",),
        processor_source="sdk.get_image_processor",
        tokenizer_source="client.tokenizer",
        template_name="qwen4_moe",
    ),
)
