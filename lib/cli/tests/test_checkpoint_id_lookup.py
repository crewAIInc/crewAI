"""Checkpoint ID fragments have the same literal meaning as in a JSON store."""

from contextlib import closing
from pathlib import Path
import sqlite3

from crewai_cli.checkpoint_cli import _info_sqlite_id
import pytest


@pytest.fixture
def store(tmp_path: Path) -> str:
    path = tmp_path / "state.db"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE checkpoints (id TEXT, created_at TEXT, data TEXT)")
        db.executemany(
            "INSERT INTO checkpoints VALUES (?, '20261201T123456', '{}')",
            [("20261201T123456_abcd1234",), ("20261201T123457_efcd1234",)],
        )
    return str(path)


@pytest.mark.parametrize("fragment", ["%", "ab_d", "2026%56", "_bcd1234"])
def test_wildcards_do_not_select_an_unrelated_record(store: str, fragment: str) -> None:
    assert _info_sqlite_id(store, fragment) is None


def test_literal_lookup_keeps_existing_matching_order(store: str) -> None:
    first = _info_sqlite_id(store, "56_abcd")
    assert first is not None and first["name"] == "20261201T123456_abcd1234"
    newest = _info_sqlite_id(store, "CD1234")
    assert newest is not None and newest["name"] == "20261201T123457_efcd1234"
