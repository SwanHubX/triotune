"""Apply an experiment's tokenizer code policy without changing global loaders."""

from __future__ import annotations

import inspect
from collections.abc import Mapping, Sized
from typing import Any


def cache_tokenizer_size(client: Any, tokenizer: Any) -> None:
    """Keep legacy SDK request validation from loading the tokenizer again.

    PyTRIO 0.2.9–0.2.12 and 0.2.13.dev0 use this cached property for token-ID
    validation. It must use the tokenizer loaded with the explicit code policy,
    including for the PPO critic, which shares the actor's tokenizer.
    """
    from pytrio import TrainingClient

    if isinstance(client, TrainingClient) and isinstance(tokenizer, Sized):
        size = len(tokenizer)
        if size < 1:
            raise ValueError("Tokenizer vocabulary must not be empty.")
        client.__dict__["_tokenizer_vocab_size"] = size


def _field(value: Any, name: str, default: Any = None) -> Any:
    return value.get(name, default) if isinstance(value, Mapping) else getattr(value, name, default)


def load_tokenizer(client: Any, trust_remote_code: bool | None = None) -> Any:
    """Load using SDK metadata and an optional explicit custom-code decision.

    None preserves the SDK getter, including injected clients. Prefer a getter
    accepting the keyword; released SDKs without it use their Control-provided
    ModelScope repository and revision. PyTRIO 0.2.9 uses its canonical model ID.
    """
    if trust_remote_code is not None and type(trust_remote_code) is not bool:
        raise ValueError("trust_remote_code must be boolean or None.")
    getter = client.get_tokenizer
    if trust_remote_code is None:
        return getter()
    try:
        inspect.signature(getter).bind(trust_remote_code=trust_remote_code)
    except (TypeError, ValueError):
        tokenizer = _load_legacy(client, trust_remote_code)
    else:
        tokenizer = getter(trust_remote_code=trust_remote_code)
    cache_tokenizer_size(client, tokenizer)
    return tokenizer


def _load_legacy(client: Any, trust_remote_code: bool) -> Any:
    from modelscope_hub.errors import CacheNotFound

    # Keep server-selected sources authoritative: aliases such as qwen4-35b-a3b
    # are training IDs, not necessarily tokenizer repositories.
    missing = object()
    download = getattr(client, "_download_config", missing)
    if download is missing:
        repo = getattr(client, "model_id", None)
        revision = None
    else:
        source = _field(download, "sources", {}).get("modelscope")
        repo = _field(source, "repo")
        revision = _field(source, "revision")
    if not isinstance(repo, str) or not repo.strip():
        raise ValueError(
            "Cannot apply trust_remote_code: this client must expose a tokenizer "
            "getter accepting the keyword or PyTRIO tokenizer source metadata."
        )
    try:
        from modelscope import AutoTokenizer
    except ImportError:
        if download is not missing:
            raise
        # PyTRIO 0.2.9 also supports a Transformers-only installation.
        from transformers import AutoTokenizer
    kwargs = {"trust_remote_code": trust_remote_code}
    if revision is not None:
        kwargs["revision"] = revision
    try:
        return AutoTokenizer.from_pretrained(repo, local_files_only=True, **kwargs)
    except (OSError, CacheNotFound):
        # Only a missing local asset permits a download retry. Dependency and
        # code-policy failures propagate; downloading cannot fix those errors.
        return AutoTokenizer.from_pretrained(repo, local_files_only=False, **kwargs)
