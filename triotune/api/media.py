"""Local preflight checks for detected or explicitly enabled image input."""

from __future__ import annotations

from importlib.util import find_spec


_VISION_MODULES = ("PIL", "transformers", "torch", "torchvision")


def require_media_dependencies(*, component: str) -> None:
    """Fail before creating a remote training client when vision extras are absent."""

    missing = [name for name in _VISION_MODULES if find_spec(name) is None]
    if missing:
        raise RuntimeError(
            f"{component} image input needs the vision dependencies "
            f"{', '.join(missing)}. Install triotune[vision]."
        )


def inspect_local_media_adapter(
    model_id: str,
    *,
    component: str,
    template_name: str | None,
    processor_model_id: str | None = None,
    trust_remote_code: bool | None = None,
) -> dict[str, str]:
    """Load only a cached image processor and report template uncertainty.

    Transformers' ``local_files_only=True`` guarantees this preflight cannot
    download model assets. This is a structural probe; processor expansion and
    supervision are validated against actual images during preparation, and
    server-side support still requires separate capability evidence.
    """

    require_media_dependencies(component=component)
    if processor_model_id is None:
        return {
            "server": "unknown",
            "dependencies": "available",
            "processor": "unresolved",
            "template": "unresolved",
            "status": "unverified",
            "detail": "The PyTRIO tokenizer resource is resolved when its client is created. "
            "Set data.media.processor_model_id to probe a distinct processor asset locally.",
        }
    try:
        from transformers import AutoProcessor, AutoTokenizer

        options = {"local_files_only": True}
        if trust_remote_code is not None:
            options["trust_remote_code"] = trust_remote_code
        tokenizer = AutoTokenizer.from_pretrained(processor_model_id, **options)
        processor = AutoProcessor.from_pretrained(
            processor_model_id, tokenizer=tokenizer, **options,
        )
    except Exception as error:
        raise ValueError(
            f"{component} processor resource {processor_model_id!r} for deployment "
            f"{model_id!r} has no usable image processor "
            "and tokenizer/template in the local model cache."
        ) from error
    if processor is None or not (
        callable(processor) or callable(getattr(processor, "preprocess", None))
    ):
        raise TypeError(f"{component} local image processor is not callable.")

    apply_chat_template = getattr(processor, "apply_chat_template", None)
    if not callable(apply_chat_template):
        raise ValueError(f"{component} local tokenizer has no chat-template adapter.")
    try:
        rendered = apply_chat_template(
            [{"role": "user", "content": [{"type": "image"}]}],
            tokenize=False,
            add_generation_prompt=False,
        )
    except Exception as error:
        raise ValueError(
            f"{component} local chat template cannot render image content."
        ) from error
    if not isinstance(rendered, str) or not rendered.strip():
        raise ValueError(
            f"{component} local chat template returned no text for image content."
        )

    return {
        "server": "unknown",
        "dependencies": "available",
        "processor": "available_local",
        "template": "image_probe_passed",
        "status": "unverified",
        "detail": "The local template rendered an image message and the processor "
        "is available; actual image expansion and remote execution remain unverified.",
    }
