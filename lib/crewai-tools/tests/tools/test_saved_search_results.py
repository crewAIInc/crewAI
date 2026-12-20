"""Independent results written within one second must remain available."""

from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from crewai_tools.tools.brave_search_tool import base as brave
from crewai_tools.tools.serper_dev_tool import serper_dev_tool as serper
import pytest


def test_search_results_do_not_overwrite_existing_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    original = tmp_path / "search_results_2026-01-14_10-12-00.txt"
    original.write_text("existing", encoding="utf-8")
    instant = datetime(2026, 1, 14, 10, 12)
    with patch.object(brave, "datetime") as b, patch.object(serper, "datetime") as s:
        b.now.return_value = instant
        s.datetime.now.return_value = instant
        brave._save_results_to_file("first")
        serper._save_results_to_file("second")
        serper._save_results_to_file("third")

    assert original.read_text(encoding="utf-8") == "existing"
    assert sorted(
        path.read_text(encoding="utf-8")
        for path in tmp_path.glob("search_results_*.txt")
    ) == ["existing", "first", "second", "third"]


def test_simultaneous_searches_save_distinct_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from concurrent.futures import ThreadPoolExecutor

    monkeypatch.chdir(tmp_path)
    values = [f"result {i}" for i in range(8)]
    with patch.object(brave, "datetime") as clock:
        clock.now.return_value = datetime(2026, 1, 14, 10, 12)
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(brave._save_results_to_file, values))

    assert (
        sorted(
            path.read_text(encoding="utf-8")
            for path in tmp_path.glob("search_results_*.txt")
        )
        == values
    )
