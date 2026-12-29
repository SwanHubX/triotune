"""Small on-disk PEFT fixtures shared by the weights build tests."""

from __future__ import annotations

import json
from pathlib import Path


def write_adapter(root: Path, tensors: dict[str, object], *, model: str = "Qwen/Qwen3.5-4B") -> None:
    """Create the minimal on-disk PEFT structure used by local fixtures."""

    from safetensors.torch import save_file

    root.mkdir(parents=True, exist_ok=True)
    (root / "adapter_config.json").write_text(
        json.dumps({"r": 2, "lora_alpha": 4, "base_model_name_or_path": model}),
        encoding="utf-8",
    )
    save_file(tensors, str(root / "adapter_model.safetensors"))
