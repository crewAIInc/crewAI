"""`crewai create tool` must produce a valid Python package."""

from __future__ import annotations

import subprocess
from unittest import mock

import pytest
from click.testing import CliRunner

from crewai_cli.cli import crewai
from crewai_cli.tools.main import ToolCommand


@pytest.fixture(autouse=True)
def _no_login_or_git(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the scaffold offline: no login prompt and no real `git init`."""
    import crewai_cli.command as command_module

    monkeypatch.setattr(command_module, "get_auth_token", lambda: "test-token")
    monkeypatch.setattr(ToolCommand, "login", lambda self: None)
    monkeypatch.setattr(subprocess, "run", mock.Mock())


@pytest.mark.parametrize("handle", ["2captcha", "class", "!!!"])
def test_create_tool_rejects_names_that_cannot_be_a_python_package(
    handle: str, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A digit-start, keyword or empty package name used to be scaffolded as-is."""
    monkeypatch.chdir(tmp_path)

    result = CliRunner().invoke(crewai, ["create", "tool", handle])

    assert result.exit_code != 0, result.output
    assert not (tmp_path / handle).exists()


def test_create_tool_sanitizes_path_separators(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A slash must not create nested directories inside the project name."""
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)

    result = CliRunner().invoke(crewai, ["create", "tool", "a/b"])

    assert result.exit_code == 0, result.output
    assert (work / "ab").is_dir()
    assert not (work / "a").exists()
