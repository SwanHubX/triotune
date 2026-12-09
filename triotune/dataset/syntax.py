"""Parse compact local, Hugging Face and ModelScope dataset references."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

HubName = Literal["huggingface", "modelscope", "local"]


@dataclass(frozen=True, slots=True)
class DatasetReference:
    """One parsed source before registry defaults are applied."""

    source: str
    hub: HubName
    subset: str | None = None
    sample: int | None = None


def parse_dataset_reference(
    value: str,
    *,
    default_hub: Literal["huggingface", "modelscope"] = "huggingface",
) -> DatasetReference:
    """Parse ``[hf::|ms::]source[:subset][#sample]`` deterministically."""

    if not isinstance(value, str) or not value.strip():
        raise ValueError("A dataset source must be a non-empty string.")
    raw = value.strip()
    local = Path(raw).expanduser()
    if local.exists():
        return DatasetReference(str(local), "local")

    hub: HubName = default_hub
    source = raw
    if "::" in source:
        prefix, source = source.split("::", 1)
        normalized = prefix.strip().lower()
        if normalized not in {"hf", "ms"}:
            raise ValueError("Dataset prefixes must be 'hf::' or 'ms::'.")
        hub = "huggingface" if normalized == "hf" else "modelscope"

    sample = None
    if "#" in source:
        source, count = source.rsplit("#", 1)
        try:
            sample = int(count)
        except ValueError as error:
            raise ValueError(f"Invalid dataset sample count: {count!r}.") from error
        if sample < 1:
            raise ValueError("Dataset sample count must be positive.")

    local_without_sample = Path(source).expanduser()
    if local_without_sample.exists():
        return DatasetReference(str(local_without_sample), "local", sample=sample)

    subset = None
    if ":" in source:
        source, subset = source.split(":", 1)
        subset = subset.strip() or None
    source = source.strip()
    if not source:
        raise ValueError("Dataset source is missing before subset/sample syntax.")
    return DatasetReference(source, hub, subset, sample)


__all__ = ["DatasetReference", "HubName", "parse_dataset_reference"]
