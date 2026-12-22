"""Resolve one client's multimodal processor without guessing model assets."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError, version
from typing import Any

from ..api.cli_args import MediaConfig, _coerce_media_config
from .images import ImageLimits, resolve_image_paths
from .vision import MediaContext, has_images


def _field(value: Any, name: str, default: Any = None) -> Any:
    return value.get(name, default) if isinstance(value, Mapping) else getattr(value, name, default)


def _normal(value: Any) -> str | None:
    return value.strip().casefold() if isinstance(value, str) and value.strip() else None


def _sdk_version() -> str | None:
    try:
        return version("pytrio")
    except PackageNotFoundError:
        return None


def _download_revision(client: Any) -> str | None:
    download = getattr(client, "_download_config", None)
    sources = _field(download, "sources", {})
    source = _field(sources, "modelscope")
    return _normal(_field(source, "revision"))


@dataclass(frozen=True, slots=True)
class ProcessorAdapterMapping:
    """A reviewed adapter scope and its lightweight construction callback."""

    name: str
    adapter_factory: Callable[..., Any]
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

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Processor adapter mapping name must be non-empty.")
        if not callable(self.adapter_factory):
            raise TypeError("Processor adapter mapping factory must be callable.")
        for field_name in (
            "model_ids", "workspace_ids", "deployment_ids", "revisions",
            "sdk_versions", "service_versions",
        ):
            values = getattr(self, field_name)
            if not isinstance(values, tuple) or any(_normal(item) is None for item in values):
                raise TypeError(f"Processor adapter mapping {field_name} must contain strings.")

    def matches(self, identity: Mapping[str, str | None]) -> bool:
        """Match only explicitly scoped fields; empty fields mean any value."""
        for field_name, identity_name in (
            ("model_ids", "model_id"), ("workspace_ids", "workspace_id"),
            ("deployment_ids", "deployment_id"), ("revisions", "revision"),
            ("sdk_versions", "sdk_version"), ("service_versions", "service_version"),
        ):
            choices = getattr(self, field_name)
            if choices and _normal(identity.get(identity_name)) not in {_normal(item) for item in choices}:
                return False
        return True

    def specificity(self) -> int:
        return sum(bool(getattr(self, field_name)) for field_name in (
            "model_ids", "workspace_ids", "deployment_ids", "revisions",
            "sdk_versions", "service_versions",
        ))


class ProcessorAdapterRegistry:
    """Framework mappings selected only after SDK default resolution."""

    def __init__(self) -> None:
        self._mappings: list[ProcessorAdapterMapping] = []

    def register(self, mapping: ProcessorAdapterMapping) -> ProcessorAdapterMapping:
        if not isinstance(mapping, ProcessorAdapterMapping):
            raise TypeError("register() requires a ProcessorAdapterMapping.")
        self._mappings = [item for item in self._mappings if item.name != mapping.name]
        self._mappings.append(mapping)
        return mapping

    def resolve(self, identity: Mapping[str, str | None]) -> ProcessorAdapterMapping | None:
        matches = [item for item in self._mappings if item.matches(identity)]
        if not matches:
            return None
        return max(matches, key=lambda item: (item.specificity(), self._mappings.index(item)))

    def clear(self) -> None:
        self._mappings.clear()


PROCESSOR_ADAPTERS = ProcessorAdapterRegistry()


def register_processor_mapping(mapping: ProcessorAdapterMapping) -> ProcessorAdapterMapping:
    """Register a reviewed internal mapping for a service/model scope."""
    return PROCESSOR_ADAPTERS.register(mapping)


class _SDKImageProcessorAdapter:
    """Combine an SDK image component with the client's chat tokenizer.

    ``get_image_processor`` supplies image sizing/token estimation only. The
    adapter deliberately keeps chat rendering and special-token ownership on
    the already loaded client tokenizer.
    """

    def __init__(self, component: Any, tokenizer: Any) -> None:
        self.component = component
        self.tokenizer = tokenizer
        self.image_token = (
            getattr(component, "image_token", None)
            or getattr(tokenizer, "image_token", None)
        )
        self.chat_template = getattr(tokenizer, "chat_template", None)
        if not isinstance(self.image_token, str) or not self.image_token:
            raise ValueError("SDK image processor and client tokenizer expose no image marker.")
        if not callable(getattr(tokenizer, "apply_chat_template", None)):
            raise ValueError("SDK image processor needs the client tokenizer chat-template adapter.")
        estimator = (
            getattr(component, "_get_num_multimodal_tokens", None)
            or getattr(component, "get_num_multimodal_tokens", None)
        )
        if not callable(estimator):
            raise ValueError("SDK image processor exposes no image token length estimator.")
        self._estimator = estimator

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


class _Qwen4SDKImageProcessorAdapter(_SDKImageProcessorAdapter):
    """Small Qwen4 variant accepting its native estimator method aliases."""

    def __init__(self, component: Any, tokenizer: Any) -> None:
        self.component = component
        self.tokenizer = tokenizer
        self.image_token = (
            getattr(component, "image_token", None)
            or getattr(tokenizer, "image_token", None)
        )
        self.chat_template = getattr(tokenizer, "chat_template", None)
        if not isinstance(self.image_token, str) or not self.image_token:
            raise ValueError("Qwen4 adapter has no native image marker.")
        if not callable(getattr(tokenizer, "apply_chat_template", None)):
            raise ValueError("Qwen4 adapter needs the client tokenizer chat-template adapter.")
        estimator = next((getattr(component, name, None) for name in (
            "_get_num_multimodal_tokens", "get_num_multimodal_tokens",
            "get_num_image_tokens",
        ) if callable(getattr(component, name, None))), None)
        if estimator is None:
            raise ValueError("Qwen4 SDK image processor exposes no image token length estimator.")
        self._estimator = estimator


def _sdk_component_adapter(component: Any, tokenizer: Any, **_: Any) -> Any:
    return _SDKImageProcessorAdapter(component, tokenizer)


def _qwen4_component_adapter(component: Any, tokenizer: Any, **_: Any) -> Any:
    return _Qwen4SDKImageProcessorAdapter(component, tokenizer)


register_processor_mapping(ProcessorAdapterMapping(
    name="qwen4-moe-sdk-image-component",
    adapter_factory=_qwen4_component_adapter,
    model_ids=("qwen/qwen4-35b-a3b",),
    deployment_ids=("qwen/qwen4-35b-a3b",),
    processor_source="sdk.get_image_processor",
    tokenizer_source="client.tokenizer",
    template_name="qwen4_moe",
))


@dataclass(slots=True)
class _ResolverContext(MediaContext):
    """Keep resolver-owned contexts from guessing asset repositories."""

    resolver: Any = field(default=None, repr=False)
    bound_tokenizer: Any = field(default=None, repr=False)

    def get_processor(self, tokenizer):
        if tokenizer is not self.bound_tokenizer:
            raise ValueError("ProcessorResolver and prepare must use the same client tokenizer instance.")
        if self.config.enabled is False:
            raise ValueError("Image content is disabled by media.enabled=False (CLI: data.media.enabled).")
        if self.processor is not None:
            processor = self.processor
        elif self.config.processor_model_id is not None:
            processor = MediaContext.get_processor(self, tokenizer)
        else:
            processor = self.resolver.resolve_processor()
            self.processor = processor
        if getattr(processor, "tokenizer", tokenizer) is not tokenizer:
            raise ValueError("The resolved processor must share the client tokenizer instance.")
        if not callable(getattr(processor, "apply_chat_template", None)):
            raise TypeError("The resolved image processor must implement apply_chat_template().")
        return processor


class ProcessorResolver:
    """Bind image preparation to one client and its existing tokenizer.

    The SDK image component is tried first. If it is only a sizing component,
    a scoped framework mapping supplies the small model/template adapter. No
    model weights, user directories, or tokenizer downloads are touched here.
    """

    def __init__(
        self,
        client: Any,
        model_id: str,
        tokenizer: Any,
        *,
        media: MediaConfig | Mapping[str, Any] | None = None,
        processor: Any = None,
        limits: ImageLimits | None = None,
        trust_remote_code: bool | None = None,
        workspace_id: str | None = None,
        deployment_id: str | None = None,
        service_version: str | None = None,
        revision: str | None = None,
    ) -> None:
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("ProcessorResolver model_id must be a non-empty deployment ID.")
        if tokenizer is None:
            raise ValueError("ProcessorResolver requires the client's existing tokenizer.")
        if trust_remote_code is not None and type(trust_remote_code) is not bool:
            raise ValueError("trust_remote_code must be boolean or None.")
        config = _coerce_media_config(media).resolved()
        self.client = client
        self.model_id = model_id.strip()
        self.tokenizer = tokenizer
        self.identity = {
            "model_id": self.model_id,
            "workspace_id": workspace_id or _field(client, "workspace_cuid") or _field(client, "workspace_id"),
            "deployment_id": deployment_id or _field(client, "deployment_id"),
            "service_version": service_version or _field(client, "service_version") or _field(client, "version"),
            "sdk_version": _sdk_version(),
            "revision": revision or _download_revision(client),
        }
        self.context = _ResolverContext(
            config=config, processor=processor, model_id=self.model_id,
            trust_remote_code=trust_remote_code,
            limits=limits if limits is not None else ImageLimits(),
            resolver=self, bound_tokenizer=tokenizer,
        )
        self._resolution: dict[str, Any] | None = None
        self._sdk_component: Any = None
        self._sdk_error: str | None = None

    @property
    def resolution(self) -> dict[str, Any] | None:
        """Return serializable resolution metadata after an image row resolves."""
        return dict(self._resolution) if self._resolution is not None else None

    def _complete_processor(self, candidate: Any) -> bool:
        return (
            callable(getattr(candidate, "apply_chat_template", None))
            and getattr(candidate, "tokenizer", None) is self.tokenizer
            and isinstance(
                getattr(candidate, "image_token", None)
                or getattr(self.tokenizer, "image_token", None), str,
            )
        )

    def _get_sdk_component(self) -> Any:
        getter = getattr(self.client, "get_image_processor", None)
        if not callable(getter):
            self._sdk_error = "client has no get_image_processor()"
            return None
        try:
            component = getter()
        except Exception as error:
            self._sdk_error = f"get_image_processor failed: {type(error).__name__}: {error}"
            return None
        if component is None:
            self._sdk_error = "get_image_processor returned no component"
            return None
        self._sdk_component = component
        return component

    def resolve_processor(self) -> Any:
        """Resolve once, preferring SDK and then the scoped internal mapping."""
        if self._resolution is not None and self.context.processor is not None:
            return self.context.processor
        component = self._get_sdk_component()
        if component is not None and self._complete_processor(component):
            self._resolution = {
                "source": "sdk.get_image_processor",
                "adapter": "native",
                "mapping": None,
                "model_id": self.model_id,
                "revision": self.identity["revision"] or "unknown",
                "template": "native",
            }
            return component
        if component is not None:
            try:
                adapter = _sdk_component_adapter(component, self.tokenizer)
            except (TypeError, ValueError) as error:
                self._sdk_error = str(error)
            else:
                self._resolution = {
                    "source": "sdk.get_image_processor",
                    "adapter": "shared-sdk-component",
                    "mapping": None,
                    "model_id": self.model_id,
                    "revision": self.identity["revision"] or "unknown",
                    "template": "tokenizer.chat_template",
                }
                return adapter
        mapping = PROCESSOR_ADAPTERS.resolve(self.identity)
        if mapping is not None:
            try:
                adapter = mapping.adapter_factory(
                    component=component, tokenizer=self.tokenizer,
                    resolver=self, mapping=mapping,
                )
            except Exception as error:
                raise ValueError(
                    f"Processor mapping {mapping.name!r} for model {self.model_id!r} "
                    f"could not adapt the SDK image component: {error}"
                ) from error
            if not self._complete_processor(adapter):
                raise ValueError(
                    f"Processor mapping {mapping.name!r} returned an incomplete processor."
                )
            self._resolution = {
                "source": mapping.processor_source,
                "adapter": mapping.name,
                "mapping": mapping.name,
                "model_id": self.model_id,
                "revision": mapping.revision or self.identity["revision"] or "unknown",
                "template": mapping.template_name or "unknown",
                "tokenizer_source": mapping.tokenizer_source,
            }
            return adapter
        attempted = self._sdk_error or "SDK component was unavailable"
        raise ValueError(
            f"Unable to resolve an image processor for model {self.model_id!r}. "
            f"Tried PyTRIO client get_image_processor(): {attempted}. "
            "No matching framework processor mapping is registered for "
            f"workspace={self.identity['workspace_id']!r}, "
            f"deployment={self.identity['deployment_id']!r}, "
            f"revision={self.identity['revision']!r}."
        )

    def prepare_row(self, row, *, tokenizer, location="Dataset row 0"):
        """Normalize one row using its source base, leaving image I/O lazy."""
        if tokenizer is not self.tokenizer:
            raise ValueError("ProcessorResolver and prepare must use the same client tokenizer instance.")
        normalized = resolve_image_paths(row, base_dir=self.context.config.base_dir, location=location)
        if self.context.config.enabled is False and any(
            has_images(normalized.get(key))
            for key in ("messages", "prompt", "completion", "chosen", "rejected")
        ):
            raise ValueError(f"{location}: image content is disabled by data.media.enabled=False.")
        return normalized, self.context
