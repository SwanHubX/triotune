"""Bind image preparation to one client's tokenizer and source policy."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from ..api.cli_args import MediaConfig, _coerce_media_config
from .images import ImageLimits, resolve_image_paths
from .vision import MediaContext, has_images


@dataclass(slots=True)
class _ResolverContext(MediaContext):
    """Keep resolver-owned contexts from guessing asset repositories."""

    bound_tokenizer: Any = field(default=None, repr=False)

    def get_processor(self, tokenizer):
        if tokenizer is not self.bound_tokenizer:
            raise ValueError("ProcessorResolver and prepare must use the same client tokenizer instance.")
        if self.config.enabled is not False and self.processor is None and self.config.processor_model_id is None:
            raise ValueError(
                f"No image adapter has been resolved for deployment {self.model_id!r}. "
                "SDK and deployment-map resolution is not available in this implementation yet; "
                "advanced callers can inject a native processor or set processor_model_id."
            )
        # Only an explicitly supplied asset ID reaches the legacy local loader.
        # Neither the deployment ID nor tokenizer.name_or_path is an asset hint.
        processor = MediaContext.get_processor(self, tokenizer)
        if getattr(processor, "tokenizer", tokenizer) is not tokenizer:
            raise ValueError("The resolved processor must share the client tokenizer instance.")
        return processor


class ProcessorResolver:
    """Own the shared preparation context without loading tokenizer or images.

    The client and its already loaded tokenizer are supplied by the caller.
    Native processors and explicit cached asset overrides are supported here;
    SDK component adaptation and deployment mappings are separate stages.
    This object is internal and does not create or close the supplied client.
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
    ) -> None:
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("ProcessorResolver model_id must be a non-empty deployment ID.")
        if tokenizer is None:
            raise ValueError("ProcessorResolver requires the client's existing tokenizer.")
        if trust_remote_code is not None and type(trust_remote_code) is not bool:
            raise ValueError("trust_remote_code must be boolean or None.")
        # Preserve automatic selection and explicit overrides from MediaConfig.
        config = _coerce_media_config(media).resolved()
        self.client = client
        self.model_id = model_id.strip()
        self.tokenizer = tokenizer
        self.context = _ResolverContext(
            config=config, processor=processor, model_id=self.model_id,
            trust_remote_code=trust_remote_code,
            limits=limits if limits is not None else ImageLimits(),
            bound_tokenizer=tokenizer,
        )

    def prepare_row(self, row, *, tokenizer, location="Dataset row 0"):
        """Normalize one row using its source base, leaving image I/O lazy."""
        if tokenizer is not self.tokenizer:
            raise ValueError("ProcessorResolver and prepare must use the same client tokenizer instance.")
        normalized = resolve_image_paths(
            row, base_dir=self.context.config.base_dir, location=location,
        )
        if self.context.config.enabled is False and any(
            has_images(normalized.get(key))
            for key in ("messages", "prompt", "completion", "chosen", "rejected")
        ):
            raise ValueError(f"{location}: image content is disabled by data.media.enabled=False.")
        return normalized, self.context
