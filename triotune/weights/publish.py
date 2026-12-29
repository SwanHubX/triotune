"""Validated uploads to Hugging Face Hub and ModelScope Hub."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from .artifacts import validate_adapter_directory, validate_model_directory
from .model_card import ModelCardConfig, generate_model_card
from .errors import WeightsArtifactError, WeightsPublishError


def _validate_upload_path(model_path: str | os.PathLike[str]) -> Path:
    """Accept either a complete Transformers model or a standard PEFT adapter."""

    path = Path(model_path).expanduser().resolve()
    if (path / "adapter_config.json").is_file():
        validate_adapter_directory(path)
        return path
    return validate_model_directory(path)


def _prepare_model_card(path: Path, model_card: ModelCardConfig | None) -> bool:
    """Write an optional generated README and report whether it must be removed."""

    if model_card is None:
        return False
    readme = path / "README.md"
    if readme.exists():
        raise WeightsArtifactError(f"Refusing to overwrite existing model card: {readme}")
    readme.write_text(generate_model_card(config=model_card, model_path=path), encoding="utf-8")
    return True


def publish_to_hf_hub(
    *, model_path: str | os.PathLike[str], repo_id: str, private: bool = True,
    token: str | None = None, model_card: ModelCardConfig | None = None,
) -> str:
    """Create a Hugging Face model repository and upload a validated folder."""

    path = _validate_upload_path(model_path)
    if not repo_id or "/" not in repo_id:
        raise ValueError("repo_id must use the 'namespace/name' form.")
    generated_card = _prepare_model_card(path, model_card)
    try:
        from huggingface_hub import HfApi

        api = HfApi(token=token)
        api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
        api.upload_folder(folder_path=str(path), repo_id=repo_id, repo_type="model")
        return f"https://huggingface.co/{repo_id}"
    except Exception as error:
        # SDK exceptions may echo credentials. The stable public error omits
        # remote response details while retaining the original exception cause.
        raise WeightsPublishError(f"Could not publish model to Hugging Face repo {repo_id!r}.") from error
    finally:
        if generated_card:
            (path / "README.md").unlink(missing_ok=True)


def publish_to_ms_hub(
    *, model_path: str | os.PathLike[str], repo_id: str,
    visibility: Literal["private", "public"] = "private", token: str | None = None,
    model_card: ModelCardConfig | None = None,
) -> str:
    """Create a ModelScope model repository and upload a validated folder."""

    path = _validate_upload_path(model_path)
    if not repo_id or "/" not in repo_id:
        raise ValueError("repo_id must use the 'namespace/name' form.")
    if visibility not in {"private", "public"}:
        raise ValueError("visibility must be 'private' or 'public'.")
    generated_card = _prepare_model_card(path, model_card)
    try:
        from modelscope_hub import HubApi

        api = HubApi(token=token)
        api.create_repo(repo_id=repo_id, repo_type="model", visibility=visibility)
        api.upload_folder(repo_id=repo_id, repo_type="model", folder_path=str(path))
        return f"https://www.modelscope.cn/models/{repo_id}"
    except Exception as error:
        raise WeightsPublishError(f"Could not publish model to ModelScope repo {repo_id!r}.") from error
    finally:
        if generated_card:
            (path / "README.md").unlink(missing_ok=True)
