"""Explicit selection of shared conversation formats, independent of trainers."""

from typing import Any

from .templates.qwen4_moe import Qwen4MoeTemplate

__all__ = ["Qwen4MoeTemplate", "select_template"]


def select_template(tokenizer: Any, template_name: str | None = None) -> Qwen4MoeTemplate | None:
    """Select an explicit format; model-name substrings are never evidence.

    None keeps the caller's existing tokenizer path. Qwen4 requires the native
    Python tokenizer and its segment encoder, already loaded under the caller's
    trust_remote_code policy; selecting a template does not load custom code.
    """
    if template_name is None:
        return None
    if template_name != "qwen4_moe":
        raise ValueError(f"Unknown conversation template: {template_name!r}.")
    return Qwen4MoeTemplate(tokenizer)
