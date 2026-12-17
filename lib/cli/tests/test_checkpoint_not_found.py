"""checkpoint info, resume and diff exit non-zero when there is nothing to act on."""

from contextlib import closing
from pathlib import Path
import sqlite3
from unittest.mock import patch

from click.testing import CliRunner
from crewai_cli.cli import crewai
import pytest


def _invoke(args: list[str]):
    with patch("crewai_cli.checkpoint_cli._record_checkpoint_usage"):
        return CliRunner().invoke(crewai, args)


@pytest.fixture
def empty_dir(tmp_path: Path) -> Path:
    location = tmp_path / "checkpoints"
    location.mkdir()
    return location


@pytest.fixture
def empty_db(tmp_path: Path) -> Path:
    location = tmp_path / "checkpoints.db"
    with closing(sqlite3.connect(location)) as db, db:
        db.execute("CREATE TABLE checkpoints (id TEXT, created_at TEXT, data TEXT)")
    return location


def test_resume_unknown_id_exits_non_zero(empty_dir: Path) -> None:
    result = _invoke(["checkpoint", "--location", str(empty_dir), "resume", "nope"])
    assert result.exit_code == 1
    assert "Checkpoint not found: nope" in result.output


def test_resume_with_no_checkpoints_exits_non_zero(empty_dir: Path) -> None:
    result = _invoke(["checkpoint", "--location", str(empty_dir), "resume"])
    assert result.exit_code == 1
    assert "No checkpoints found" in result.output


def test_diff_unknown_id_exits_non_zero(empty_dir: Path) -> None:
    result = _invoke(["checkpoint", "--location", str(empty_dir), "diff", "a", "b"])
    assert result.exit_code == 1
    assert "Checkpoint not found: a" in result.output


def test_info_missing_path_exits_non_zero(tmp_path: Path) -> None:
    missing = tmp_path / "missing.json"
    result = _invoke(["checkpoint", "info", str(missing)])
    assert result.exit_code == 1
    assert f"Not found: {missing}" in result.output


def test_info_unreadable_file_exits_non_zero(tmp_path: Path) -> None:
    broken = tmp_path / "broken.json"
    broken.write_text("not json", encoding="utf-8")
    result = _invoke(["checkpoint", "info", str(broken)])
    assert result.exit_code == 1
    assert "Failed to read checkpoint" in result.output


def test_info_empty_directory_exits_non_zero(empty_dir: Path) -> None:
    result = _invoke(["checkpoint", "info", str(empty_dir)])
    assert result.exit_code == 1
    assert "No checkpoints found" in result.output


def test_info_empty_database_exits_non_zero(empty_db: Path) -> None:
    result = _invoke(["checkpoint", "info", str(empty_db)])
    assert result.exit_code == 1
    assert "No checkpoints in database" in result.output


def test_info_unknown_id_in_database_exits_non_zero(empty_db: Path) -> None:
    result = _invoke(["checkpoint", "info", f"{empty_db}#nope"])
    assert result.exit_code == 1
    assert "Checkpoint not found: nope" in result.output


def test_list_of_empty_directory_still_succeeds(empty_dir: Path) -> None:
    result = _invoke(["checkpoint", "list", str(empty_dir)])
    assert result.exit_code == 0
