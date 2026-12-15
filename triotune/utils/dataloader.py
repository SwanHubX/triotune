"""Small, algorithm-neutral dataset iteration helpers.

The dataset package defines and validates one sample at a time. This module
owns the next stage of the pipeline: consuming an iterable and grouping its
already prepared rows into finite batches. It deliberately does not tokenize,
pad, shuffle, or construct a PyTRIO ``Datum``.
"""

from __future__ import annotations

import hashlib
import itertools
import json
from collections.abc import Iterable, Iterator
from numbers import Integral
from typing import TypeVar

RowT = TypeVar("RowT")


class EpochAwareRows:
    """Expose base rows with a deterministic row order for each epoch."""

    def __init__(self, rows, row_factory, *, identity):
        if (
            not hasattr(rows, "__len__")
            or not hasattr(rows, "__getitem__")
            or iter(rows) is rows
        ):
            raise ValueError("Epoch-aware rows require a sized, random-access base dataset.")
        if not callable(row_factory):
            raise TypeError("row_factory must be callable.")
        if not isinstance(identity, (str, int, float, bool, tuple, list, dict)):
            raise TypeError("Epoch row identity must be JSON-compatible.")
        self._rows = rows
        self._row_factory = row_factory
        self.epoch_identity = identity
        self._cached_epoch = None
        self._cached_rows = None

    def __len__(self):
        return len(self._rows)

    def __getitem__(self, index):
        return self._rows[index]

    def __iter__(self):
        return iter(self._rows)

    def rows_for_epoch(self, epoch_index: int):
        if type(epoch_index) is not int or epoch_index < 0:
            raise ValueError("epoch_index must be a nonnegative integer.")
        if self._cached_epoch == epoch_index:
            return self._cached_rows
        rows = self._row_factory(epoch_index)
        if (
            not hasattr(rows, "__len__")
            or not hasattr(rows, "__getitem__")
            or len(rows) != len(self)
        ):
            raise ValueError("Each epoch row factory result must match the base dataset length.")
        self._cached_epoch = epoch_index
        self._cached_rows = rows
        return rows


def dataset_identity(rows) -> dict | None:
    """Hash ordered, replayable rows without storing another dataset copy.

    Complete checkpoints support sized, random-access sources only. Iterators,
    generators, shuffled iterable datasets and external cursors cannot prove
    that skipping a saved row count yields the same next input. JSON-compatible
    rows cover the public text/chat/token contracts and Hugging Face Dataset.
    """
    if rows is None:
        return None
    if not hasattr(rows, "__len__") or not hasattr(rows, "__getitem__") or iter(rows) is rows:
        raise ValueError("Complete checkpoints require a sized, random-access dataset.")
    digest = hashlib.sha256()
    for index in range(len(rows)):
        try:
            encoded = json.dumps(rows[index], sort_keys=True, ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError) as error:
            raise ValueError("Resumable dataset rows must be finite JSON-compatible values.") from error
        digest.update(encoded.encode("utf-8") + b"\n")
    identity = {"rows": len(rows), "sha256": digest.hexdigest()}
    epoch_identity = getattr(rows, "epoch_identity", None)
    if epoch_identity is not None:
        try:
            identity["epoch_order"] = json.loads(
                json.dumps(epoch_identity, sort_keys=True, ensure_ascii=False, allow_nan=False)
            )
        except (TypeError, ValueError) as error:
            raise ValueError("Epoch row factory identity must be finite JSON-compatible data.") from error
    return identity


def training_rows(rows, state):
    """Continue at the saved raw-row cursor, including filtered/refill rows.

    The cursor advances when a row is consumed. It becomes durable only after
    the corresponding complete optimizer update is checkpointed. A failed
    attempt must be discarded with its trainer and restarted from the previous
    manifest; speculative/prefetched work is never published as committed work.
    """
    if len(rows) == 0:
        return
    # Absolute cursors cross epoch boundaries. Reduce only the read position,
    # while keeping the committed cursor monotonic for checkpoint/seed state.
    start = state.data_cursor % len(rows)
    for index in range(start, len(rows)):
        row = rows[index]
        state.data_cursor += 1
        yield row


def training_rows_from_cursor(rows, cursor: int):
    """Read indexed training rows without advancing the committed cursor."""

    if len(rows) == 0:
        return
    for index in range(cursor % len(rows), len(rows)):
        yield rows[index]


def _validate_batch_size(batch_size: int) -> int:
    """Validate and normalize a positive batch size."""

    if (
        isinstance(batch_size, bool)
        or not isinstance(batch_size, Integral)
        or batch_size < 1
    ):
        raise ValueError("batch_size must be a positive integer.")
    return int(batch_size)


def num_batches(
    rows: Iterable[RowT],
    batch_size: int,
    *,
    max_batches: int | None = None,
) -> int | None:
    """Return the visible batch total when an iterable exposes its length."""

    size = _validate_batch_size(batch_size)
    if max_batches is not None and (
        isinstance(max_batches, bool)
        or not isinstance(max_batches, Integral)
        or max_batches < 0
    ):
        raise ValueError("max_batches must be a nonnegative integer or None.")
    try:
        total = (len(rows) + size - 1) // size  # type: ignore[arg-type]
    except TypeError:
        return None
    return min(total, int(max_batches)) if max_batches is not None else total


def planned_update_total(config, rows) -> int | None:
    """Return a sized run's expected batch total under its effective target."""

    if config.epochs is not None:
        per_epoch = num_batches(rows, config.batch_size)
        return None if per_epoch is None else config.epochs * per_epoch
    if config.max_steps is not None:
        return config.max_steps
    return num_batches(rows, config.batch_size)


def iter_batches(
    rows: Iterable[RowT],
    batch_size: int,
    *,
    max_batches: int | None = None,
) -> Iterator[list[RowT]]:
    """Yield successive batches from a one-pass or reusable dataset.

    The final batch may be smaller than ``batch_size``. ``max_batches`` limits
    how many batches are consumed and is useful for validation without adding
    a second dataset abstraction. The source iterable is never materialized.
    """

    size = _validate_batch_size(batch_size)
    if max_batches is not None and (
        isinstance(max_batches, bool)
        or not isinstance(max_batches, Integral)
        or max_batches < 0
    ):
        raise ValueError("max_batches must be a nonnegative integer or None.")
    iterator = iter(rows)
    produced = 0
    while max_batches is None or produced < int(max_batches):
        batch = list(itertools.islice(iterator, size))
        if not batch:
            return
        produced += 1
        yield batch


def iter_training_batches(rows, batch_size: int, cursor: int = 0):
    """Yield replayed batches with cumulative row cursors and epoch boundaries.

    A batch is always contained in one pass, including a short tail batch.
    The cumulative cursor remains absolute because checkpoints and sampling
    seed offsets depend on it across epoch boundaries.
    """

    size = _validate_batch_size(batch_size)
    if not hasattr(rows, "__len__") or not hasattr(rows, "__getitem__"):
        raise ValueError("Epoch replay requires a sized, random-access training dataset.")
    if iter(rows) is rows:
        raise ValueError("Epoch replay cannot reuse a one-shot training iterator.")
    row_count = len(rows)
    if row_count == 0:
        raise ValueError("Training dataset is empty.")
    if type(cursor) is not int or cursor < 0:
        raise ValueError("Training row cursor must be a nonnegative integer.")
    while True:
        position = cursor % row_count
        epoch_index = cursor // row_count
        epoch_rows = (
            rows.rows_for_epoch(epoch_index)
            if callable(getattr(rows, "rows_for_epoch", None))
            else rows
        )
        count = min(size, row_count - position)
        batch = [epoch_rows[position + offset] for offset in range(count)]
        cursor += count
        yield batch, cursor, cursor % row_count == 0
