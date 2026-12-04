"""Scaffolded READMEs must not keep template tokens the CLI never replaces."""

from __future__ import annotations

import subprocess
from pathlib import Path
from unittest import mock

import pytest
from pytest import MonkeyPatch

from crewai_cli.tools.main import ToolCommand


def test_classic_flow_readme_has_no_unrendered_placeholders(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    from crewai_cli.create_flow import create_flow

    monkeypatch.chdir(tmp_path)
    create_flow("Demo Flow", declarative=False)

    readme = (tmp_path / "demo_flow" / "README.md").read_text(encoding="utf-8")

    assert "{{" not in readme, "the generated README keeps an unrendered token"
    assert "Demo Flow" in readme


def test_tool_readme_has_no_unrendered_placeholders(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    import crewai_cli.command as command_module

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(command_module, "get_auth_token", lambda: "test-token")
    monkeypatch.setattr(ToolCommand, "login", lambda self: None)
    monkeypatch.setattr(subprocess, "run", mock.Mock())

    ToolCommand().create("demo_tool")

    readme = (tmp_path / "demo_tool" / "README.md").read_text(encoding="utf-8")

    assert "{{" not in readme, "the generated README keeps an unrendered token"
    assert "demo_tool" in readme
