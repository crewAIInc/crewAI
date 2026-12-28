"""The values one crew run fills in with its inputs, kept apart from other runs.

A crew's tasks and agents are shared objects. Two kickoffs of one crew can
overlap, and each fills the same ``{placeholders}`` in with its own inputs.
The run that starts first fills the shared objects in; a run that starts while
it is still going reads its own values from here and leaves the shared objects
to the first run.
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Final


MISSING: Final[Any] = object()

_run_values: ContextVar[dict[int, dict[str, Any]] | None] = ContextVar(
    "crewai_run_values", default=None
)


@dataclass
class KickoffRun:
    """One kickoff's own view of the values its inputs fill in."""

    overlaps: bool = False
    values: dict[int, dict[str, Any]] = field(default_factory=dict)


@contextmanager
def run_values(values: dict[int, dict[str, Any]]) -> Generator[None, Any, None]:
    """Read the fields in ``values`` (keyed by object id) for the current run."""
    token = _run_values.set(values)
    try:
        yield
    finally:
        _run_values.reset(token)


def run_value(obj: object, name: str) -> Any:
    """The current run's value for ``obj.name``, or ``MISSING``."""
    values = _run_values.get()
    if values is not None:
        fields = values.get(id(obj))
        if fields is not None and name in fields:
            return fields[name]
    return MISSING


def set_run_value(obj: object, name: str, value: Any) -> bool:
    """Set the current run's ``obj.name``; False when it keeps no view of ``obj``."""
    values = _run_values.get()
    if values is None:
        return False
    fields = values.get(id(obj))
    if fields is None:
        return False
    fields[name] = value
    return True


def inherit_run_values(source: object, target: object) -> None:
    """Give ``target`` the current run's values kept for ``source``.

    A copy of a shared agent made for an overlapping run reads the copy, so it
    needs its run's values too.
    """
    values = _run_values.get()
    if values is None:
        return
    fields = values.get(id(source))
    if fields:
        values[id(target)] = dict(fields)
