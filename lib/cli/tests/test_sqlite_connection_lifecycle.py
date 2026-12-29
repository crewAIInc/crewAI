"""The CLI closes the SQLite connections it opens.

An open connection keeps the database file locked on Windows, and
``with sqlite3.connect(...)`` ends the transaction without closing it.
"""

from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
import sqlite3
from unittest.mock import patch

from click.testing import CliRunner
from crewai_cli.cli import crewai
from crewai_cli.task_outputs import load_task_outputs
import pytest


@pytest.fixture
def database(tmp_path: Path) -> str:
    path = tmp_path / "store.db"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE checkpoints (id TEXT, created_at TEXT, data TEXT)")
        db.executemany(
            "INSERT INTO checkpoints VALUES (?, '20260101T000000', '{}')",
            [("first",), ("second",)],
        )
        db.execute(
            "CREATE TABLE latest_kickoff_task_outputs (task_id, expected_output, "
            "output, task_index, inputs, was_replayed, timestamp)"
        )
        db.execute(
            "INSERT INTO latest_kickoff_task_outputs "
            "VALUES ('task', '', '{}', 0, '{}', 0, '')"
        )
    return str(path)


@pytest.fixture
def opened(
    database: str, monkeypatch: pytest.MonkeyPatch
) -> Iterator[list[sqlite3.Connection]]:
    """Every connection opened once the database exists."""
    connections: list[sqlite3.Connection] = []
    connect = sqlite3.connect

    def tracking_connect(path: str) -> sqlite3.Connection:
        connections.append(connect(path))
        return connections[-1]

    monkeypatch.setattr(sqlite3, "connect", tracking_connect)
    yield connections
    for connection in connections:
        connection.close()


def assert_closed(connections: list[sqlite3.Connection]) -> None:
    assert connections
    for connection in connections:
        with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
            connection.execute("SELECT 1")


@pytest.mark.parametrize(
    "args",
    [
        ["list", "{database}"],
        ["info", "{database}"],
        ["info", "{database}#first"],
        ["--location", "{database}", "prune", "--keep", "1"],
        ["--location", "{database}", "prune", "--keep", "1", "--dry-run"],
    ],
    ids=["list", "info-latest", "info-id", "prune", "prune-dry-run"],
)
def test_checkpoint_commands_close_their_connections(
    database: str, opened: list[sqlite3.Connection], args: list[str]
) -> None:
    command = ["checkpoint", *(arg.replace("{database}", database) for arg in args)]

    with patch("crewai_cli.checkpoint_cli._record_checkpoint_usage"):
        result = CliRunner().invoke(crewai, command)

    assert result.exit_code == 0, result.output
    assert_closed(opened)


def test_load_task_outputs_closes_its_connection(
    database: str, opened: list[sqlite3.Connection]
) -> None:
    assert [output["task_id"] for output in load_task_outputs(database)] == ["task"]
    assert_closed(opened)
