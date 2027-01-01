"""Cooperative stop signal for runs whose caller has already given up.

A worker thread or background task cannot be killed from outside. When its
caller stops waiting (a task timeout or a cancelled async kickoff), the caller
marks the run as abandoned here. Work that belongs to the run checks the mark
just before it would start a model request or a tool call, and stops instead.
A call already in progress is allowed to finish.
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar


class RunAbandonedError(TimeoutError):
    """Raised inside a run that its caller has stopped waiting for."""

    def __init__(self, next_step: str) -> None:
        super().__init__(f"Caller stopped waiting for this run before {next_step}")
        # The flow runtime already got the caller's own TimeoutError/CancelledError;
        # it must not record this as a second failure.
        self._flow_listener_logged = True  # type: ignore[attr-defined]


class _RunScope:
    """Caller-facing state for one guarded block. Child scopes inherit it."""

    __slots__ = ("_abandoned", "_parent")

    def __init__(self, parent: _RunScope | None) -> None:
        self._parent = parent
        self._abandoned = False

    def abandon(self) -> None:
        self._abandoned = True

    def abandoned(self) -> bool:
        return self._abandoned or (
            self._parent is not None and self._parent.abandoned()
        )


_active_scope: ContextVar[_RunScope | None] = ContextVar(
    "crewai_active_run_scope", default=None
)


@contextmanager
def run_scope(
    stop_on: tuple[type[BaseException], ...],
) -> Generator[_RunScope, None, None]:
    """Track a run and abandon it when this block ends with one of ``stop_on``.

    Context is copied for threads and asyncio tasks started inside the block,
    so they see the same scope object and stop once it is abandoned.
    """
    scope = _RunScope(parent=_active_scope.get())
    token = _active_scope.set(scope)
    try:
        yield scope
    except stop_on:
        scope.abandon()
        raise
    finally:
        _active_scope.reset(token)


def check_run_active(next_step: str) -> None:
    """Raise RunAbandonedError if the current run's caller stopped waiting."""
    scope = _active_scope.get()
    if scope is not None and scope.abandoned():
        raise RunAbandonedError(next_step)
