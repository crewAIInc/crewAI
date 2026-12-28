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
from crewai.utilities.task_output_storage_handler import TaskOutputStorageHandler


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


def _add_run_row(
    storage: KickoffTaskOutputsSQLiteStorage,
    task: Task,
    task_index: int,
    kickoff_id: str | None,
    *,
    is_last_task: bool = False,
) -> None:
    storage.add(
        task,
        {"raw": f"{kickoff_id}-{task_index}"},
        task_index,
        inputs={"run": kickoff_id},
        kickoff_id=kickoff_id,
        is_last_task=is_last_task,
    )


def test_load_returns_one_kickoff_run(tmp_path: Path) -> None:
    """Rows are scoped to the run that wrote them; load() picks the latest."""
    storage = KickoffTaskOutputsSQLiteStorage(db_path=str(tmp_path / "outputs.db"))
    a0, a1, b0, b1 = (_make_task() for _ in range(4))

    _add_run_row(storage, a0, 0, "run-a")
    _add_run_row(storage, b0, 0, "run-b")
    _add_run_row(storage, a1, 1, "run-a")
    _add_run_row(storage, b1, 1, "run-b")

    latest = storage.load()
    assert [row["task_id"] for row in latest] == [str(b0.id), str(b1.id)]
    assert [row["task_index"] for row in latest] == [0, 1]
    run_a = storage.load("run-a")
    assert [row["task_id"] for row in run_a] == [str(a0.id), str(a1.id)]


def test_update_is_scoped_to_its_kickoff_run(tmp_path: Path) -> None:
    """A replayed row is updated in its own run, not in another run's row."""
    storage = KickoffTaskOutputsSQLiteStorage(db_path=str(tmp_path / "outputs.db"))
    a1, b1 = _make_task(), _make_task()
    _add_run_row(storage, a1, 1, "run-a")
    _add_run_row(storage, b1, 1, "run-b")

    storage.update(
        1, "run-a", task_id=str(a1.id), output={"raw": "replayed"}, was_replayed=True
    )

    assert storage.load("run-a")[0]["output"] == {"raw": "replayed"}
    assert storage.load("run-b")[0]["output"] == {"raw": "run-b-1"}


def test_finished_run_replaces_other_finished_runs_only(tmp_path: Path) -> None:
    """The last run to finish owns the table; runs still writing rows are kept."""
    storage = KickoffTaskOutputsSQLiteStorage(db_path=str(tmp_path / "outputs.db"))
    a0, a1, b0, b1, c0 = (_make_task() for _ in range(5))

    _add_run_row(storage, a0, 0, "run-a")
    _add_run_row(storage, a1, 1, "run-a", is_last_task=True)
    # An overlapping run that has not stored its last task yet.
    _add_run_row(storage, b0, 0, "run-b")

    assert len(storage.load("run-a")) == 2
    assert len(storage.load("run-b")) == 1

    _add_run_row(storage, b1, 1, "run-b", is_last_task=True)
    # run-b finished, so the rows of the earlier finished run-a are gone.
    assert storage.load("run-a") == []
    assert len(storage.load("run-b")) == 2

    # A run that starts later and has not finished yet stays next to run-b.
    _add_run_row(storage, c0, 0, "run-c")
    assert len(storage.load("run-b")) == 2
    assert len(storage.load("run-c")) == 1


def test_delete_kickoff_only_removes_that_run(tmp_path: Path) -> None:
    storage = KickoffTaskOutputsSQLiteStorage(db_path=str(tmp_path / "outputs.db"))
    a0, b0 = _make_task(), _make_task()
    _add_run_row(storage, a0, 0, "run-a")
    _add_run_row(storage, b0, 0, "run-b")

    storage.delete_kickoff("run-a")

    assert storage.load("run-a") == []
    assert [row["task_id"] for row in storage.load("run-b")] == [str(b0.id)]


def test_old_table_is_migrated_for_kickoff_runs(tmp_path: Path) -> None:
    """A table written before kickoff ids existed keeps loading its rows."""
    db_path = tmp_path / "outputs.db"
    task = _make_task()
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE latest_kickoff_task_outputs (
                task_id TEXT PRIMARY KEY,
                task_key TEXT,
                expected_output TEXT,
                output JSON,
                task_index INTEGER,
                inputs JSON,
                was_replayed BOOLEAN,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute(
            """
            INSERT INTO latest_kickoff_task_outputs
            (task_id, task_key, expected_output, output, task_index, inputs, was_replayed)
            VALUES (?, ?, ?, ?, 0, ?, 0)
            """,
            (
                str(task.id),
                task.key,
                task.expected_output,
                '{"raw": "legacy"}',
                '{"topic": "old"}',
            ),
        )
        conn.commit()

    storage = KickoffTaskOutputsSQLiteStorage(db_path=str(db_path))
    with sqlite3.connect(db_path) as conn:
        columns = {
            row[1]
            for row in conn.execute("PRAGMA table_info(latest_kickoff_task_outputs)")
        }
    assert {"kickoff_id", "is_last_task"} <= columns
    loaded = storage.load()
    assert [row["task_id"] for row in loaded] == [str(task.id)]
    assert loaded[0]["output"] == {"raw": "legacy"}


def test_handler_start_kickoff_only_clears_its_own_previous_run() -> None:
    """A new kickoff drops its own crew's old rows, not another crew's."""
    crew_a = TaskOutputStorageHandler()
    crew_b = TaskOutputStorageHandler()

    run_a1 = crew_a.start_kickoff()
    crew_a.storage.add(_make_task(), {"raw": "a"}, 0, kickoff_id=run_a1)

    run_b = crew_b.start_kickoff()
    crew_b.storage.add(_make_task(), {"raw": "b"}, 0, kickoff_id=run_b)

    run_a2 = crew_a.start_kickoff()

    assert run_a2 != run_a1
    assert crew_a.storage.load(run_a1) == []
    assert len(crew_b.storage.load(run_b)) == 1


def _log(task: Task, task_index: int) -> dict[str, object]:
    return {
        "task": task,
        "output": {"raw": f"out-{task_index}"},
        "task_index": task_index,
        "inputs": {},
        "was_replayed": False,
    }


def _log(task: Task, task_index: int) -> dict[str, object]:
    return {
        "task": task,
        "output": {"raw": f"out-{task_index}"},
        "task_index": task_index,
        "inputs": {},
        "was_replayed": False,
    }


def test_handler_marks_a_run_finished_on_its_last_task() -> None:
    """The last task (from the kickoff's task count) retires other finished runs."""
    crew_a = TaskOutputStorageHandler()
    crew_b = TaskOutputStorageHandler()
    run_a = crew_a.start_kickoff(task_count=2)
    crew_b.start_kickoff(task_count=2)

    crew_a.update(0, _log(_make_task(), 0))
    crew_a.update(1, _log(_make_task(), 1))
    crew_b.update(0, _log(_make_task(), 0))

    # crew-a is finished, crew-b is still running: both runs have rows.
    assert len(crew_a.storage.load(run_a)) == 2
    assert len(crew_b.load() or []) == 1

    crew_b.update(1, _log(_make_task(), 1))
    # crew-b finished last and retires the earlier finished crew-a.
    assert crew_a.storage.load(run_a) == []
    assert len(crew_b.load() or []) == 2


def test_handler_load_adopts_the_latest_run_for_a_fresh_crew() -> None:
    """A handler with no run of its own loads, and writes to, the latest run."""
    writer = TaskOutputStorageHandler()
    run = writer.start_kickoff(task_count=1)
    task = _make_task()
    writer.update(0, _log(task, 0))

    replaying = TaskOutputStorageHandler()
    rows = replaying.load()

    assert rows is not None
    assert [row["kickoff_id"] for row in rows] == [run]
    replayed_log = {
        "task": task,
        "output": {"raw": "replayed"},
        "task_index": 0,
        "inputs": {},
        "was_replayed": True,
    }
    replaying.update(0, replayed_log)
    assert writer.storage.load(run)[0]["output"] == {"raw": "replayed"}
