"""Tests for ``KickoffTaskOutputsSQLiteStorage`` connection lifecycle."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

import pytest
from crewai.memory.storage import kickoff_task_outputs_storage as storage_module
from crewai.memory.storage.kickoff_task_outputs_storage import (
    KickoffTaskOutputsSQLiteStorage,
)
from crewai.task import Task
from crewai.utilities.errors import DatabaseOperationError


def _make_task() -> Task:
    """Build a minimal task whose id and key are enough for the storage layer."""
    return Task(description="Summarise the report", expected_output="A summary")


def _exercise(storage: KickoffTaskOutputsSQLiteStorage, task: Task) -> None:
    """Run every storage operation once."""
    storage.add(task, {"raw": "done"}, task_index=0, inputs={"topic": "ai"})
    storage.update(0, output={"raw": "updated"})
    assert storage.load()[0]["output"] == {"raw": "updated"}
    storage.delete_all()


def test_every_connection_is_closed_after_use(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each operation closes the connection it opened instead of leaking it.

    ``with sqlite3.connect(...) as conn`` only commits or rolls back; it never
    closes. The connection then survives in a reference cycle until the cyclic
    garbage collector runs, keeping the database file open (and, on Windows,
    locked) long after the call returned.
    """
    opened: list[sqlite3.Connection] = []
    real_connect = sqlite3.connect

    def tracking_connect(*args: object, **kwargs: object) -> sqlite3.Connection:
        conn = real_connect(*args, **kwargs)  # type: ignore[arg-type]
        opened.append(conn)
        return conn

    monkeypatch.setattr(storage_module.sqlite3, "connect", tracking_connect)

    storage = KickoffTaskOutputsSQLiteStorage(db_path=str(tmp_path / "outputs.db"))
    _exercise(storage, _make_task())

    assert len(opened) == 5  # init, add, update, load, delete_all
    for conn in opened:
        with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
            conn.execute("SELECT 1")


def test_database_file_is_not_locked_after_use(tmp_path: Path) -> None:
    """The database file can be removed right after use, without a GC pass.

    This is the user-visible symptom on Windows, where an open handle blocks
    ``os.remove``/``os.replace`` with ``PermissionError`` (WinError 32).
    """
    db_path = tmp_path / "outputs.db"
    storage = KickoffTaskOutputsSQLiteStorage(db_path=str(db_path))
    _exercise(storage, _make_task())
    del storage

    os.remove(db_path)
    assert not db_path.exists()


class _FailingCursor(sqlite3.Cursor):
    """Cursor that fails on INSERT, after the storage has already issued BEGIN."""

    def execute(self, sql: str, *args: object) -> sqlite3.Cursor:  # type: ignore[override]
        if sql.lstrip().upper().startswith("INSERT"):
            raise sqlite3.OperationalError("simulated failure after BEGIN")
        return super().execute(sql, *args)  # type: ignore[arg-type]


class _FailingConnection(sqlite3.Connection):
    """Connection whose ``cursor()`` hands out ``_FailingCursor`` instances."""

    def cursor(self, factory: type[sqlite3.Cursor] = _FailingCursor) -> sqlite3.Cursor:  # type: ignore[override]
        return super().cursor(factory)


def test_failed_write_rolls_back_and_closes_connection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failure between BEGIN and COMMIT rolls back and still closes the connection.

    ``with closing(...) as conn, conn:`` must roll back on the inner context
    manager and close on the outer one even when the operation raises.
    """
    storage = KickoffTaskOutputsSQLiteStorage(db_path=str(tmp_path / "outputs.db"))

    opened: list[sqlite3.Connection] = []
    real_connect = sqlite3.connect

    def failing_connect(*args: object, **kwargs: object) -> sqlite3.Connection:
        kwargs["factory"] = _FailingConnection
        conn = real_connect(*args, **kwargs)  # type: ignore[arg-type]
        opened.append(conn)
        return conn

    monkeypatch.setattr(storage_module.sqlite3, "connect", failing_connect)
    with pytest.raises(DatabaseOperationError):
        storage.add(_make_task(), {"raw": "done"}, task_index=0)
    monkeypatch.undo()

    assert len(opened) == 1
    with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
        opened[0].execute("SELECT 1")
    assert storage.load() == []


def test_overlapping_kickoffs_do_not_mix_rows(tmp_path: Path) -> None:
    """A second kickoff claiming the table supersedes the first run.

    The first run's later writes must be dropped instead of landing next
    to the second run's rows, which previously left a mixed table that
    ``Crew.replay()`` could read as one run's outputs.
    """
    db_path = str(tmp_path / "outputs.db")
    run_a = KickoffTaskOutputsSQLiteStorage(db_path=db_path)
    run_b = KickoffTaskOutputsSQLiteStorage(db_path=db_path)
    tasks_a = [_make_task(), _make_task()]
    tasks_b = [_make_task(), _make_task()]

    run_a.reset("run-a")
    run_a.add(
        tasks_a[0], {"raw": "A0"}, task_index=0,
        inputs={"topic": "topic-A"}, kickoff_id="run-a",
    )
    # B starts while A is still running and claims the table.
    run_b.reset("run-b")
    run_a.add(
        tasks_a[1], {"raw": "A1"}, task_index=1,
        inputs={"topic": "topic-A"}, kickoff_id="run-a",
    )
    run_b.add(
        tasks_b[0], {"raw": "B0"}, task_index=0,
        inputs={"topic": "topic-B"}, kickoff_id="run-b",
    )
    run_b.add(
        tasks_b[1], {"raw": "B1"}, task_index=1,
        inputs={"topic": "topic-B"}, kickoff_id="run-b",
    )

    rows = run_b.load()
    assert [row["inputs"]["topic"] for row in rows] == ["topic-B", "topic-B"]
    assert [row["output"]["raw"] for row in rows] == ["B0", "B1"]


def test_superseded_kickoff_update_does_not_rewrite_current_rows(
    tmp_path: Path,
) -> None:
    """A stale run's index-based update must not touch the current rows."""
    db_path = str(tmp_path / "outputs.db")
    run_a = KickoffTaskOutputsSQLiteStorage(db_path=db_path)
    run_b = KickoffTaskOutputsSQLiteStorage(db_path=db_path)

    run_a.reset("run-a")
    run_b.reset("run-b")
    run_b.add(
        _make_task(), {"raw": "B0"}, task_index=0,
        inputs={"topic": "topic-B"}, kickoff_id="run-b",
    )
    run_a.update(0, kickoff_id="run-a", output={"raw": "A overwrites B"})

    rows = run_b.load()
    assert len(rows) == 1
    assert rows[0]["output"] == {"raw": "B0"}
