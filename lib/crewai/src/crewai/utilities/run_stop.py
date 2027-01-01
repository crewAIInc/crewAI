"""Stops a run that nobody waits for any more.

A worker thread cannot be stopped from outside. So the caller of a run marks it
as stopped when it gives up, and the run asks before every new model or tool
call. A call already under way finishes.
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar


class _Run:
    """One run. A run started inside it stops with it."""

    def __init__(self, parent: _Run | None) -> None:
        self._parent = parent
        self._stopped = False

    def stop(self) -> None:
        self._stopped = True

    def is_stopped(self) -> bool:
        return self._stopped or (self._parent is not None and self._parent.is_stopped())


_current_run: ContextVar[_Run | None] = ContextVar("current_run", default=None)


@contextmanager
def stop_run_on(*errors: type[BaseException]) -> Generator[None, None, None]:
    """Stop what this block started when it ends with one of ``errors``.

    Threads and tasks started in the block must get a copy of its context.

    Args:
        errors: The exceptions that mean the caller has given up.
    """
    run = _Run(parent=_current_run.get())
    token = _current_run.set(run)
    try:
        yield
    except errors:
        run.stop()
        raise
    finally:
        _current_run.reset(token)


def raise_if_run_stopped(before: str) -> None:
    """Raise TimeoutError when the caller of the current run has given up.

    Args:
        before: The step that is about to start, for the error message.

    Raises:
        TimeoutError: If the run, or one it was started from, is stopped.
    """
    run = _current_run.get()
    if run is not None and run.is_stopped():
        stopped = TimeoutError(
            f"The caller no longer waits for this run; stopped before '{before}'."
        )
        # The caller has its own error, so the flow runtime must not log this
        # stop as a second one.
        stopped._flow_listener_logged = True  # type: ignore[attr-defined]
        raise stopped
