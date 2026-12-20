"""A malformed JSON column should not hide the other saved outputs."""

from contextlib import closing
from pathlib import Path
import sqlite3

from crewai_cli.task_outputs import load_task_outputs
import pytest


@pytest.mark.parametrize("column", ["output", "inputs"])
def test_non_utf8_blob_is_isolated_to_its_column(tmp_path: Path, column: str) -> None:
    path = tmp_path / "outputs.db"
    row = {"output": b'{"raw":"first"}', "inputs": b'{"q":1}'}
    row[column] = b"\xff"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(
            "CREATE TABLE latest_kickoff_task_outputs (task_id TEXT, expected_output TEXT,"
            " output JSON, task_index INTEGER, inputs JSON, was_replayed BOOLEAN, timestamp TEXT)"
        )
        db.executemany(
            "INSERT INTO latest_kickoff_task_outputs VALUES (?, 'result', ?, ?, ?, 0, NULL)",
            [
                ("a", row["output"], 0, row["inputs"]),
                ("b", '{"raw":"second"}', 1, '{"q":2}'),
            ],
        )

    first, second = load_task_outputs(str(path))
    assert first[column] is None
    if column == "output":
        assert first["inputs"] == {"q": 1}
    else:
        assert first["output"] == {"raw": "first"}
    assert second["output"] == {"raw": "second"}
    assert second["inputs"] == {"q": 2}
