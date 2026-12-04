"""Centralised lock factory.

By default, if ``REDIS_URL`` is set and the ``redis`` package is installed,
locks are distributed via ``portalocker.RedisLock``. Otherwise, falls back to
the standard file-based ``portalocker.Lock`` in the system temp dir.

The backend can be replaced via :func:`set_lock_backend` to plug in a custom
locking strategy (e.g. a different distributed lock service, or an in-process
lock for tests).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from functools import lru_cache
from hashlib import md5
import logging
import os
import tempfile
from typing import TYPE_CHECKING, Final

import portalocker
import portalocker.exceptions


if TYPE_CHECKING:
    import redis


logger = logging.getLogger(__name__)

_REDIS_URL: str | None = os.environ.get("REDIS_URL")

_DEFAULT_TIMEOUT: Final[int] = 120

# A backend is called as ``backend(name, timeout=...)`` and returns a context
# manager that holds the lock while the ``with`` block runs.
LockBackend = Callable[..., AbstractContextManager[None]]

# ``None`` means use the built-in Redis/file selection.
_backend: LockBackend | None = None


def set_lock_backend(backend: LockBackend | None) -> None:
    """Replace the process-wide locking backend used by :func:`lock`.

    Intended for one-time setup at startup. Pass ``None`` to restore the
    built-in Redis/file default. In-flight :func:`lock` calls keep the backend
    they started with, but swapping backends while other threads acquire locks
    is otherwise unsynchronised.
    """
    global _backend
    _backend = backend


def _redis_available() -> bool:
    """Return True if redis is installed and REDIS_URL is set."""
    if not _REDIS_URL:
        return False
    try:
        import redis  # noqa: F401

        return True
    except ImportError:
        return False


@lru_cache(maxsize=1)
def _redis_connection() -> redis.Redis[bytes]:
    """Return a cached Redis connection, creating one on first call."""
    from redis import Redis

    if _REDIS_URL is None:
        raise ValueError("REDIS_URL environment variable is not set")
    return Redis.from_url(_REDIS_URL)


@contextmanager
def lock(name: str, *, timeout: float = _DEFAULT_TIMEOUT) -> Iterator[None]:
    """Acquire a named lock, yielding while it is held.

    Args:
        name: A human-readable lock name (e.g. ``"chromadb_init"``). The
              built-in default namespaces it to avoid collisions; a custom
              backend receives it verbatim.
        timeout: Maximum seconds to wait for the lock before raising.
    """
    # Snapshot the global once: a concurrent set_lock_backend() must not turn
    # the check-then-call into calling ``None``.
    backend = _backend
    if backend is not None:
        with backend(name, timeout=timeout):
            yield
        return

    channel = f"crewai:{md5(name.encode(), usedforsecurity=False).hexdigest()}"

    if _redis_available():
        # Releasing joins a thread that polls every thread_sleep_time (0.1 s by
        # default), which made each release cost about 0.11 s. Polling is a
        # local socket wait, so a shorter interval adds no Redis traffic.
        with portalocker.RedisLock(
            channel=channel,
            connection=_redis_connection(),
            timeout=timeout,
            thread_sleep_time=0.01,
        ):
            yield
    else:
        lock_dir = tempfile.gettempdir()
        # ``channel`` is a Redis key, not a filename: the ``:`` it carries is
        # not a legal Windows filename character, so use a safe name here.
        lock_path = os.path.join(lock_dir, f"{channel.replace(':', '_')}.lock")
        try:
            pl = portalocker.Lock(lock_path, timeout=timeout)
            pl.acquire()
        except portalocker.exceptions.BaseLockException as exc:
            raise portalocker.exceptions.LockException(
                f"Failed to acquire lock '{name}' at {lock_path} "
                f"(timeout={timeout}s). This commonly occurs in "
                f"multi-process environments. "
            ) from exc
        try:
            yield
        finally:
            pl.release()  # type: ignore[no-untyped-call]
