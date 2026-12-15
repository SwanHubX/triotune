"""Prepare stable, validated inputs for standalone policy commands."""

from collections.abc import Mapping
from dataclasses import dataclass, replace

from ...dataset.registry import load_dataset_registry
from ...dataset.sources import load_registered_dataset
from .train_data import validate_prompt


@dataclass(frozen=True)
class PolicyRow:
    """A normalized record paired with its original source row and location."""

    id: str
    row: dict
    original: dict
    location: str
    prompt: object = None


def _stable_id(value, *, fallback, location):
    if value is None:
        return fallback
    if isinstance(value, bool) or not isinstance(value, (str, int)) or not str(value).strip():
        raise ValueError(f"{location} must be non-empty text or an integer.")
    return str(value)


def load_policy_rows(config, *, prompt=None, registry=None, adapt_row=None, scoped_ids=False):
    """Load one source and preflight all selected rows before opening a sampler."""
    if prompt is not None:
        validate_prompt(prompt, "--prompt", allow_tokens=False)
        return [PolicyRow("prompt:0", {"prompt": prompt}, {"prompt": prompt}, "--prompt", prompt)], None
    source = config.dataset
    # Generic Agent tasks are opaque to the text dataset normalizers.
    if config.task_type == "agent" and source.format == "auto":
        original_split = source._split_explicit
        source = replace(source, format="native")
        source._split_explicit = original_split
    try:
        loaded = load_registered_dataset(
            source, role="test", registry=registry or load_dataset_registry(config.dataset_info),
            include_source_rows=True,
        )
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as error:
        raise ValueError(f"Dataset {source.source!r}: {error}") from error
    provenance = loaded.provenance
    rows, seen = [], set()
    is_agent = config.task_type == "agent"
    id_key = "task_id" if is_agent else "id"
    for item in loaded.data:
        row = dict(item)
        source_row = row.pop("_triotune_source_row")
        index = source_row["index"]
        location = f"{provenance.dataset_id} [{provenance.split}] row {index}"
        fallback = f"{provenance.dataset_id}:{provenance.split}:{index}"
        if adapt_row is not None:
            row = adapt_row(row | {"_eval_subset": provenance.subset}, location)
            fallback = f"{provenance.dataset_id}:{provenance.subset}:{provenance.split}:{index}"
        identity = _stable_id(
            row.get(id_key), fallback=fallback,
            location=f"{location}.{id_key}",
        )
        if scoped_ids and row.get(id_key) is not None:
            identity = f"{provenance.dataset_id}:{provenance.subset}:{provenance.split}:{identity}"
        if identity in seen:
            raise ValueError(f"{location}: duplicate {id_key} {identity!r}.")
        seen.add(identity)
        raw_prompt = None
        if is_agent:
            if getattr(config, "benchmark", None) == "webshop":
                goal_index = row.get("goal_index")
                if type(goal_index) is not int or not 500 <= goal_index < 1500:
                    raise ValueError(
                        f"{location}.goal_index must be within the official WebShop eval range [500, 1500)."
                    )
            task = row.get("task")
            if "task" in row and (not isinstance(task, Mapping) or not task):
                raise ValueError(f"{location}.task must be a non-empty mapping.")
            if not row or not (set(row) - {"task_id", "id", "metadata"}):
                raise ValueError(f"{location} needs a workflow task payload.")
            row = {**(task or {}), **row, "task_id": identity}
        else:
            field = next((key for key in ("messages", "prompt", "query") if row.get(key) is not None), None)
            if field is None:
                raise ValueError(f"{location} needs a prompt, query or messages field.")
            raw_prompt = row[field]
            validate_prompt(raw_prompt, f"{location}.{field}")
        rows.append(PolicyRow(identity, row, source_row["fields"], location, raw_prompt))
    if not rows:
        raise ValueError(f"Dataset {provenance.dataset_id!r} has no input rows.")
    return rows, provenance


def validate_agent_prompts(rows, config):
    """Check any supplied workflow prompt before creating the policy client."""
    for item in rows:
        if config.prompt_key in item.row:
            validate_prompt(item.row[config.prompt_key], f"{item.location}.{config.prompt_key}", allow_tokens=False)
