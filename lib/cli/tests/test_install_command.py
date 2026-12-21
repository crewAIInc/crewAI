"""Regression tests for the `crewai install` exit status."""

from __future__ import annotations

import subprocess
from typing import Any

from click.testing import CliRunner
import pytest

from crewai_cli import install_crew as install_module
from crewai_cli.cli import crewai


def test_install_exits_with_the_uv_status(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    """A failed `uv sync` must not be reported as a successful install."""

    def failing_run(*args: Any, **kwargs: Any) -> None:
        raise subprocess.CalledProcessError(
            2, ["uv", "sync"], output="No solution found"
        )

    monkeypatch.setattr(install_module.subprocess, "run", failing_run)
    monkeypatch.setattr(
        install_module, "build_env_with_all_tool_credentials", lambda: {}
    )
    monkeypatch.chdir(tmp_path)
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "demo"\n')

    result = CliRunner().invoke(crewai, ["install"])

    assert result.exit_code == 2, result.output
    assert "An error occurred while running the crew" in result.output


@pytest.mark.parametrize("command", ["install", "chat"])
def test_command_backfills_the_project_id(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, command: str
) -> None:
    """Projects created before project_id existed get one from everyday commands."""
    from crewai_cli import crew_chat
    from crewai_core.project import get_project_id

    monkeypatch.setattr(install_module, "install_crew", lambda *a, **k: None)
    monkeypatch.setattr(crew_chat, "run_chat", lambda: None)
    monkeypatch.chdir(tmp_path)
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text('[project]\nname = "demo"\n\n[tool.crewai]\ntype = "crew"\n')

    result = CliRunner().invoke(crewai, [command])

    assert result.exit_code == 0, result.output
    assert get_project_id(pyproject)
