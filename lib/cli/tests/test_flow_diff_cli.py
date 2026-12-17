"""``crewai flow diff`` compares two persisted states of one flow, read-only."""

from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path
import sqlite3

from click.testing import CliRunner
from crewai_cli.cli import crewai
import pytest


FLOW_UUID = "11111111-1111-4111-8111-111111111111"
OTHER_UUID = "22222222-2222-4222-8222-222222222222"

_SCHEMA = """
CREATE TABLE flow_states (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    flow_uuid TEXT NOT NULL,
    method_name TEXT NOT NULL,
    timestamp DATETIME NOT NULL,
    state_json TEXT NOT NULL
)
"""

# Record ids 1 and 3 belong to FLOW_UUID, record id 2 to OTHER_UUID.
_ROWS = [
    (
        FLOW_UUID,
        "draft",
        "2026-11-15T10:00:00+00:00",
        json.dumps({"count": 1, "note": None, "nested": {"items": [1]}}),
    ),
    (OTHER_UUID, "draft", "2026-11-15T10:01:00+00:00", json.dumps({"count": 1})),
    (
        FLOW_UUID,
        "review",
        "2026-11-15T10:05:00+00:00",
        json.dumps({"count": 2, "nested": {"items": [1, 2]}, "result": "done"}),
    ),
]


def _create_store(path: Path) -> Path:
    """Write a flow_states store the way SQLiteFlowPersistence lays it out."""
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(_SCHEMA)
        conn.executemany(
            "INSERT INTO flow_states (flow_uuid, method_name, timestamp, state_json) "
            "VALUES (?, ?, ?, ?)",
            _ROWS,
        )
    return path


@pytest.fixture
def store(tmp_path: Path) -> Path:
    return _create_store(tmp_path / "flow_states.db")


def _invoke(*args: str) -> tuple[int, str]:
    result = CliRunner().invoke(crewai, ["flow", "diff", *args])
    return result.exit_code, result.output


def test_text_output_names_both_records_and_each_change(store: Path) -> None:
    exit_code, output = _invoke(FLOW_UUID, "1", "3", "--db", str(store))

    assert exit_code == 0, output
    assert output.splitlines() == [
        "Storage:   flow state history (flow_states), not a checkpoint",
        f"Source:    {store}",
        f"Flow UUID: {FLOW_UUID}",
        "Before:    record 1  draft  2026-11-15T10:00:00+00:00",
        "After:     record 3  review  2026-11-15T10:05:00+00:00",
        "",
        "~ count: 1 -> 2",
        "~ nested.items: [1] -> [1, 2]",
        "- note: null",
        '+ result: "done"',
    ]


def test_json_output_carries_both_records_and_the_changes(store: Path) -> None:
    exit_code, output = _invoke(FLOW_UUID, "1", "3", "--db", str(store), "--json")

    assert exit_code == 0, output
    assert json.loads(output) == {
        "storage": "flow_states",
        "db": str(store),
        "flow_uuid": FLOW_UUID,
        "before": {
            "record_id": 1,
            "method_name": "draft",
            "timestamp": "2026-11-15T10:00:00+00:00",
        },
        "after": {
            "record_id": 3,
            "method_name": "review",
            "timestamp": "2026-11-15T10:05:00+00:00",
        },
        "identical": False,
        "changes": [
            {"path": ["count"], "kind": "changed", "before": 1, "after": 2},
            {
                "path": ["nested", "items"],
                "kind": "changed",
                "before": [1],
                "after": [1, 2],
            },
            {"path": ["note"], "kind": "removed", "before": None},
            {"path": ["result"], "kind": "added", "after": "done"},
        ],
    }


def test_a_record_compared_with_itself_has_no_differences(store: Path) -> None:
    exit_code, output = _invoke(FLOW_UUID, "1", "1", "--db", str(store))

    assert exit_code == 0, output
    assert output.rstrip().endswith("No differences.")


@pytest.mark.parametrize("record_ids", [("1", "2"), ("2", "1"), ("1", "99")])
def test_a_record_the_flow_does_not_have_fails(
    store: Path, record_ids: tuple[str, str]
) -> None:
    missing = next(i for i in record_ids if i != "1")

    exit_code, output = _invoke(FLOW_UUID, *record_ids, "--db", str(store))

    assert exit_code == 1
    assert f"No state with record id {missing} for flow {FLOW_UUID}" in output


def test_missing_database_is_not_created(tmp_path: Path) -> None:
    missing = tmp_path / "nope.db"

    exit_code, output = _invoke(FLOW_UUID, "1", "2", "--db", str(missing))

    assert exit_code == 1
    assert f"Flow state database not found: {missing}" in output
    assert not missing.exists()


def test_file_that_is_not_sqlite_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "notes.txt"
    path.write_text("not a database")

    exit_code, output = _invoke(FLOW_UUID, "1", "2", "--db", str(path))

    assert exit_code == 1
    assert f"Not a SQLite database: {path}" in output


@pytest.mark.parametrize("record_id", ["0", "first", str(2**63)])
def test_invalid_record_id_is_a_usage_error(store: Path, record_id: str) -> None:
    exit_code, output = _invoke(FLOW_UUID, record_id, "3", "--db", str(store))

    assert exit_code == 2
    assert "BEFORE_ID" in output


def test_oversized_after_id_is_a_usage_error(store: Path) -> None:
    exit_code, output = _invoke(FLOW_UUID, "1", str(2**63), "--db", str(store))

    assert exit_code == 2
    assert "AFTER_ID" in output


def test_db_defaults_to_the_sqlite_flow_persistence_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("crewai_cli.flow_state_cli.db_storage_dir", lambda: tmp_path)
    store = _create_store(tmp_path / "flow_states.db")

    exit_code, output = _invoke(FLOW_UUID, "1", "3", "--json")

    assert exit_code == 0, output
    assert json.loads(output)["db"] == str(store)
