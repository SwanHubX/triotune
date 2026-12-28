"""Validate CLI training and standalone prompts before constructing clients."""

from collections.abc import Mapping

from ...dataset.prompt import _conversation, _is_token_sequence
from ...dataset.sources import load_dataset_bundle


def validate_prompt(value, location, *, allow_tokens=True):
    """Check a prompt's structural contract without creating a tokenizer."""
    try:
        if isinstance(value, str) and value.strip():
            return
        if allow_tokens and _is_token_sequence(value) and all(token >= 0 for token in value):
            return
        if _conversation(value) is not None:
            return
    except (TypeError, ValueError) as error:
        raise ValueError(f"{location}: {error}") from error
    raise ValueError(f"{location} must contain non-empty text or valid chat messages"
                     + (" or token IDs." if allow_tokens else "."))


def load_training_data(config, *, algorithm, agent=False, teacher_groups=None,
                       teacher_group_key=None, require_teacher_group=False):
    """Load normalized rows and validate the schema consumed by the selected trainer."""
    bundle = load_dataset_bundle(config.data, seed=config.training.seed)
    if bundle.train is None:
        raise ValueError("Set data.train_dataset or --train-dataset.")
    for dataset in (bundle.train, bundle.validation):
        if dataset is None:
            continue
        for rows, provenance in zip(dataset.datasets, dataset.provenance, strict=True):
            for index, row in enumerate(rows, start=1):
                location = f"{provenance.dataset_id} row {index}"
                if agent:
                    if not isinstance(row, Mapping) or not row:
                        raise ValueError(f"{location} needs a non-empty workflow task.")
                    if "task_id" in row and (
                        isinstance(row["task_id"], bool)
                        or not isinstance(row["task_id"], (str, int))
                        or not str(row["task_id"]).strip()
                    ):
                        raise ValueError(f"{location}.task_id must be non-empty text or an integer.")
                    if "task" in row and not isinstance(row["task"], Mapping):
                        raise ValueError(f"{location}.task must be a mapping.")
                    continue
                key = config.data.prompt_key if algorithm == "dpo" else config.rollout.prompt_key
                if algorithm == "opsd":
                    # Dataset column mappings have already been applied by the
                    # shared dataset loader, so validate the canonical OPSD keys.
                    for field in (config.problem_key, config.solution_key):
                        value = row.get(field)
                        if not isinstance(value, str) or not value.strip():
                            raise ValueError(f"{location}.{field} must contain non-empty text.")
                else:
                    validate_prompt(row.get(key), f"{location}.{key}")
                if algorithm == "dpo":
                    for completion in ("chosen", "rejected"):
                        validate_prompt(row.get(completion), f"{location}.{completion}")
                if teacher_group_key is not None:
                    group = row.get(teacher_group_key)
                    if group is None and not require_teacher_group:
                        continue
                    if not isinstance(group, str) or group not in teacher_groups:
                        raise ValueError(f"{location}.{teacher_group_key} must name a configured teacher group.")
    return bundle
