"""Resolve one client's multimodal processor and source policy."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError, version
from typing import Any

from ..api.cli_args import MediaConfig, _coerce_media_config
from .images import ImageLimits, resolve_image_paths
from .processor_adapters import (
    BUILTIN_PROCESSOR_MAPPINGS,
    ProcessorAdapterMapping,
    ProcessorAdapterRegistry,
    ProcessorIdentity,
    _sdk_component_adapter,
)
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
    source = _field(_field(download, "sources", {}), "modelscope")
    return _normal(_field(source, "revision"))


PROCESSOR_ADAPTERS = ProcessorAdapterRegistry(BUILTIN_PROCESSOR_MAPPINGS)


def register_processor_mapping(mapping: ProcessorAdapterMapping) -> ProcessorAdapterMapping:
    """Register one explicitly scoped internal mapping."""
    return PROCESSOR_ADAPTERS.register(mapping)


class ProcessorResolutionError(ValueError):
    """Actionable failure raised before an image request is submitted."""

    def __init__(
        self,
        model_id: str,
        *,
        attempts: tuple[str, ...],
        missing: tuple[str, ...],
        identity: ProcessorIdentity,
    ) -> None:
        self.model_id = model_id
        self.attempts = attempts
        self.missing = missing
        self.identity = identity
        attempted = "; ".join(attempts) if attempts else "none"
        missing_fields = "; ".join(missing) if missing else "unknown processor capability"
        super().__init__(
            f"Unable to resolve an image processor for model {model_id!r}. "
            f"Attempted: {attempted}. Missing or incompatible capabilities: {missing_fields}. "
            "Provide a compatible Python processor injection or set "
            "data.media.processor_model_id for an explicitly cached resource. "
            f"Scope: workspace={identity.workspace_id!r}, "
            f"deployment={identity.deployment_id!r}, revision={identity.revision!r}."
        )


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
            try:
                processor = MediaContext.get_processor(self, tokenizer)
            except Exception as error:
                raise ProcessorResolutionError(
                    self.model_id,
                    attempts=(
                        "explicit data.media.processor_model_id",
                        "Transformers AutoProcessor.from_pretrained(local_files_only=True)",
                    ),
                    missing=(str(error),),
                    identity=self.resolver.identity,
                ) from error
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

    SDK resolution and scoped framework mappings are lazy: text-only rows never
    load an image component, inspect a mapping, or touch image resources.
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
        if _normal(model_id) is None:
            raise ValueError("ProcessorResolver model_id must be a non-empty deployment ID.")
        if tokenizer is None:
            raise ValueError("ProcessorResolver requires the client's existing tokenizer.")
        if trust_remote_code is not None and type(trust_remote_code) is not bool:
            raise ValueError("trust_remote_code must be boolean or None.")
        self.client = client
        self.model_id = model_id.strip()
        self.tokenizer = tokenizer
        self.identity = ProcessorIdentity(
            model_id=self.model_id,
            workspace_id=workspace_id or _field(client, "workspace_cuid") or _field(client, "workspace_id"),
            deployment_id=deployment_id or _field(client, "deployment_id"),
            service_version=service_version or _field(client, "service_version") or _field(client, "version"),
            sdk_version=_sdk_version(),
            revision=revision or _download_revision(client),
        )
        config = _coerce_media_config(media).resolved()
        self.context = _ResolverContext(
            config=config,
            processor=processor,
            model_id=self.model_id,
            trust_remote_code=trust_remote_code,
            limits=limits if limits is not None else ImageLimits(),
            resolver=self,
            bound_tokenizer=tokenizer,
        )
        self._resolution: dict[str, Any] | None = None
        self._sdk_error: str | None = None
        self._attempts: list[str] = []
        self._missing: list[str] = []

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
        self._attempts.append("PyTRIO client.get_image_processor()")
        getter = getattr(self.client, "get_image_processor", None)
        if not callable(getter):
            self._sdk_error = "client has no get_image_processor()"
            self._missing.append(self._sdk_error)
            return None
        try:
            component = getter()
        except Exception as error:
            self._sdk_error = f"get_image_processor failed: {type(error).__name__}: {error}"
            self._missing.append(self._sdk_error)
            return None
        if component is None:
            self._sdk_error = "get_image_processor returned no component"
            self._missing.append(self._sdk_error)
            return None
        return component

    def resolve_processor(self) -> Any:
        """Select a scoped adapter directly; use the SDK default for other models."""
        if self._resolution is not None and self.context.processor is not None:
            return self.context.processor
        mapping = PROCESSOR_ADAPTERS.resolve(self.identity)
        component = self._get_sdk_component()
        if mapping is not None:
            self._attempts.append(f"scoped framework processor mapping: {mapping.name}")
            if component is None:
                raise ValueError(
                    f"Processor mapping {mapping.name!r} for model {self.model_id!r} "
                    f"could not obtain the SDK image component: {self._sdk_error}"
                )
            try:
                adapter = mapping.adapter_factory(component, self.tokenizer)
            except Exception as error:
                self._missing.append(str(error))
                raise ValueError(
                    f"Processor mapping {mapping.name!r} for model {self.model_id!r} "
                    f"could not adapt the SDK image component: {error}"
                ) from error
            if not self._complete_processor(adapter):
                self._missing.append("mapping returned no complete chat/template processor")
                raise ValueError(f"Processor mapping {mapping.name!r} returned an incomplete processor.")
            self._resolution = {
                "source": mapping.processor_source, "adapter": mapping.name,
                "mapping": mapping.name, "model_id": self.model_id,
                "revision": mapping.revision or self.identity.revision or "unknown",
                "template": mapping.template_name or "unknown",
                "tokenizer_source": mapping.tokenizer_source,
            }
            self.context.processor = adapter
            return adapter
        if component is not None and self._complete_processor(component):
            self._resolution = {
                "source": "sdk.get_image_processor", "adapter": "native", "mapping": None,
                "model_id": self.model_id, "revision": self.identity.revision or "unknown",
                "template": "native",
            }
            self.context.processor = component
            return component
        if component is not None:
            self._attempts.append("shared SDK image-component adapter")
            try:
                adapter = _sdk_component_adapter(component, self.tokenizer)
            except (TypeError, ValueError) as error:
                self._sdk_error = str(error)
                self._missing.append(self._sdk_error)
            else:
                self._resolution = {
                    "source": "sdk.get_image_processor", "adapter": "shared-sdk-component",
                    "mapping": None, "model_id": self.model_id,
                    "revision": self.identity.revision or "unknown",
                    "template": "tokenizer.chat_template",
                }
                self.context.processor = adapter
                return adapter
        self._attempts.append("scoped framework processor mapping")
        self._missing.append("no scoped framework mapping matched the deployment identity")
        raise ProcessorResolutionError(
            self.model_id,
            attempts=tuple(self._attempts),
            missing=tuple(dict.fromkeys(self._missing)),
            identity=self.identity,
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


__all__ = [
    "PROCESSOR_ADAPTERS", "ProcessorAdapterMapping", "ProcessorAdapterRegistry",
    "ProcessorIdentity", "ProcessorResolutionError", "ProcessorResolver",
    "register_processor_mapping",
]
