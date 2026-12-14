"""Checkpoint list command behavior."""

from pathlib import Path

from click.testing import CliRunner

from crewai_cli.cli import crewai


def test_checkpoint_list_fails_for_missing_location(tmp_path: Path) -> None:
    location = tmp_path / "missing"

    result = CliRunner().invoke(crewai, ["checkpoint", "list", str(location)])

    assert result.exit_code == 1
    assert f"Not a directory or SQLite database: {location}" in result.output
