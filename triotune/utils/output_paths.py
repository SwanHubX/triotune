"""Shared training-output mapping after normal CLI/YAML path resolution."""

from datetime import datetime
from pathlib import Path
import re
from typing import Any


def allocate_version_directory(parent: Path) -> Path:
    """Atomically allocate a fresh version, retaining all existing contents."""

    if parent.exists() and not parent.is_dir():
        raise FileExistsError(f"Run directory is not a directory: {parent}")
    parent.mkdir(parents=True, exist_ok=True)
    indices = [
        int(match.group(1))
        for child in parent.iterdir()
        if (match := re.match(r"^v(\d+)-", child.name))
    ]
    index = max(indices, default=-1) + 1
    while True:
        started = datetime.now().astimezone()
        candidate = parent / f"v{index}-{started:%Y%m%d-%H%M%S}"
        try:
            candidate.mkdir()
        except FileExistsError:
            index += 1
            continue
        return candidate


def versioned_output(config: Any) -> bool:
    """Whether an explicit output directory is an experiment parent."""

    return bool(
        config.output.enabled
        and config.output.output_dir is not None
        and config.output.add_version
    )


def standalone_state_version(config: Any) -> bool:
    """Whether state needs its own version rather than an output version."""

    return bool(
        config.checkpoint.state_dir is not None
        and config.output.add_version
        and not versioned_output(config)
    )


def run_state_directory(
    config: Any,
    run_dir: Path | None,
    *,
    allocate: bool = False,
) -> Path | None:
    """Map state output into the selected version without changing its source.

    Nested state paths keep their relative layout. External state directories
    receive the same version name. Unconfigured new runs remain remote-only.
    A standalone state directory allocates its own version independently of
    run artifacts. Preview calls show the rule without creating directories.
    """

    state_dir = config.checkpoint.state_dir
    resume = config.checkpoint.resume_from
    if standalone_state_version(config):
        parent = Path(state_dir).expanduser().resolve()
        return (
            allocate_version_directory(parent)
            if allocate
            else parent / "v<index>-<timestamp>"
        )
    if not versioned_output(config):
        if state_dir is not None:
            return Path(state_dir).expanduser().resolve()
        return None
    if run_dir is None:
        raise ValueError("Versioned output requires an allocated run directory.")
    if state_dir is None:
        return run_dir / "state" if resume else None
    state = Path(state_dir).expanduser().resolve()
    parent = Path(config.output.output_dir).expanduser().resolve()
    if state.is_relative_to(parent):
        return run_dir / state.relative_to(parent)
    return state / run_dir.name
