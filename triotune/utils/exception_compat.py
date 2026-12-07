"""Preserve exception diagnostics on every supported Python version."""

from __future__ import annotations


def add_exception_note(error: BaseException, note: str) -> None:
    """Attach a PEP 678-compatible note, including on Python 3.10.

    ``BaseException.add_note`` became public in Python 3.11.  Traceback tools
    read the notes from ``__notes__``, so maintaining that same list on Python
    3.10 preserves diagnostic data without wrapping or replacing the original
    exception.  Keeping the original object is important for cancellation and
    for callers that match application-specific exception classes.
    """

    add_note = getattr(error, "add_note", None)
    if add_note is not None:
        add_note(note)
        return
    notes = getattr(error, "__notes__", None)
    if notes is None:
        notes = []
        error.__notes__ = notes
    notes.append(note)


__all__ = ["add_exception_note"]
