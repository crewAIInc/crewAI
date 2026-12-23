"""Regression tests for the file-based lock path built by ``lock_store.lock()``."""

from __future__ import annotations

import os

from crewai_core import lock_store
import portalocker
import pytest


class _CapturingLock:
    """Stand-in for ``portalocker.Lock`` that records the path it was given."""

    def __init__(self, path: str, timeout: float | None = None) -> None:
        self.path = path

    def acquire(self) -> None:
        pass

    def release(self) -> None:
        pass


def test_file_lock_path_has_no_windows_reserved_characters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(lock_store, "_redis_available", lambda: False)

    captured: dict[str, str] = {}

    def fake_lock(path: str, timeout: float | None = None) -> _CapturingLock:
        captured["path"] = path
        return _CapturingLock(path, timeout)

    monkeypatch.setattr(portalocker, "Lock", fake_lock)

    with lock_store.lock("test-lock"):
        pass

    filename = os.path.basename(captured["path"])
    assert ":" not in filename, f"lock file name is not valid on Windows: {filename!r}"
