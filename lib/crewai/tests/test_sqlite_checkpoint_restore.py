"""The checkpoint restore path should never create a missing database."""

import json
from pathlib import Path
import sqlite3

from crewai.state.provider.sqlite_provider import SqliteProvider
import pytest


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
async def test_missing_db_is_not_created_on_restore(
    tmp_path: Path, use_async: bool
) -> None:
    path = tmp_path / "missing.db"
    provider = SqliteProvider()

    with pytest.raises(sqlite3.OperationalError):
        if use_async:
            await provider.afrom_checkpoint(f"{path}#unknown")
        else:
            provider.from_checkpoint(f"{path}#unknown")
    assert not path.exists()


def test_restore_preserves_special_characters_in_relative_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    provider = SqliteProvider()
    location = provider.checkpoint('{"value": 42}', "state #1 50%.db")
    assert json.loads(provider.from_checkpoint(location)) == {"value": 42}
