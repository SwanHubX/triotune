"""Platform-neutral model-card metadata and Markdown generation."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class ModelCardConfig:
    """Metadata shared by generated Hugging Face and ModelScope model cards."""

    base_model: str
    datasets: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    license: str | None = None
    language: list[str] = field(default_factory=list)
    pipeline_tag: str = "text-generation"
    description: str | None = None


def generate_model_card(
    *, config: ModelCardConfig, repo_id: str | None = None,
    model_path: str | os.PathLike[str] | None = None,
) -> str:
    """Render a previewable Markdown card without network or filesystem writes."""

    metadata = {
        "base_model": config.base_model,
        "datasets": list(config.datasets),
        "language": list(config.language),
        "license": config.license,
        "pipeline_tag": config.pipeline_tag,
        "tags": list(dict.fromkeys(["triotune", "pytrio", *config.tags])),
    }
    # JSON string/list syntax is valid YAML and safely quotes user-provided text.
    front_matter = "\n".join(
        f"{key}: {json.dumps(value, ensure_ascii=False)}"
        for key, value in metadata.items()
        if value not in (None, [], "")
    )
    sections = ["---", front_matter, "---", "", f"# {repo_id or 'Model'}", ""]
    if config.description:
        sections.extend([config.description.strip(), ""])
    sections.extend([f"Base model: [{config.base_model}](https://huggingface.co/{config.base_model})", ""])

    is_adapter = False
    if model_path is not None:
        path = Path(model_path)
        is_adapter = (path / "adapter_config.json").is_file()
    if is_adapter:
        sections.extend(
            [
                "## Usage",
                "",
                "```python",
                "from peft import AutoPeftModelForCausalLM",
                "model = AutoPeftModelForCausalLM.from_pretrained(\"REPOSITORY_ID\")",
                "```",
                "",
            ]
        )
    else:
        sections.extend(
            [
                "## Usage",
                "",
                "```python",
                "from transformers import AutoModelForCausalLM, AutoTokenizer",
                "tokenizer = AutoTokenizer.from_pretrained(\"REPOSITORY_ID\")",
                "model = AutoModelForCausalLM.from_pretrained(\"REPOSITORY_ID\")",
                "```",
                "",
            ]
        )
    return "\n".join(sections)
