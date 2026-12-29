from unittest.mock import MagicMock, patch

from crewai_tools import MCPServerAdapter
from mcp import StdioServerParameters
import pytest


@pytest.fixture
def serverparams() -> StdioServerParameters:
    return StdioServerParameters(command="uv", args=["run", "echo", "test"])


@patch("crewai_tools.adapters.mcp_adapter.MCP_AVAILABLE", False)
@patch("subprocess.run")
@patch("click.confirm", return_value=True)
def test_missing_mcp_installs_extra_and_asks_for_restart(
    mock_confirm: MagicMock,
    mock_run: MagicMock,
    serverparams: StdioServerParameters,
) -> None:
    with pytest.raises(ImportError, match="restart"):
        MCPServerAdapter(serverparams)

    mock_confirm.assert_called_once()
    mock_run.assert_called_once_with(["uv", "add", "crewai-tools[mcp]"], check=True)


@patch("crewai_tools.adapters.mcp_adapter.MCP_AVAILABLE", False)
@patch("subprocess.run")
@patch("click.confirm", return_value=False)
def test_missing_mcp_declined_install_raises(
    mock_confirm: MagicMock,
    mock_run: MagicMock,
    serverparams: StdioServerParameters,
) -> None:
    with pytest.raises(ImportError, match=r"uv add crewai-tools\[mcp\]"):
        MCPServerAdapter(serverparams)

    mock_run.assert_not_called()
