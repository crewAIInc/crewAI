import subprocess
from unittest.mock import patch

import pytest

from crewai_tools.adapters import mcp_adapter


def test_missing_mcp_installs_valid_extra_and_requires_restart(monkeypatch) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr(mcp_adapter, "MCP_AVAILABLE", False)
    monkeypatch.setattr("click.confirm", lambda *_args, **_kwargs: True)

    def fake_run(cmd: list[str], *, check: bool) -> None:
        assert check is True
        calls.append(cmd)

    monkeypatch.setattr(subprocess, "run", fake_run)

    with pytest.raises(ImportError, match="restart"):
        mcp_adapter.MCPServerAdapter({"url": "http://localhost:8000/sse"})

    assert calls == [["uv", "add", "crewai-tools[mcp]"]]


def test_failed_mcp_install_raises_import_error(monkeypatch) -> None:
    monkeypatch.setattr(mcp_adapter, "MCP_AVAILABLE", False)
    monkeypatch.setattr("click.confirm", lambda *_args, **_kwargs: True)

    def fake_run(cmd: list[str], *, check: bool) -> None:
        raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(subprocess, "run", fake_run)

    with pytest.raises(ImportError, match="Failed to install mcp package"):
        mcp_adapter.MCPServerAdapter({"url": "http://localhost:8000/sse"})


def test_declined_mcp_install_shows_manual_command(monkeypatch) -> None:
    monkeypatch.setattr(mcp_adapter, "MCP_AVAILABLE", False)
    monkeypatch.setattr("click.confirm", lambda *_args, **_kwargs: False)

    with patch.object(subprocess, "run") as run:
        with pytest.raises(ImportError, match=r"uv add crewai-tools\[mcp\]"):
            mcp_adapter.MCPServerAdapter({"url": "http://localhost:8000/sse"})
        run.assert_not_called()
