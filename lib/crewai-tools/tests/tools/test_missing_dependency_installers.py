"""The interactive missing-dependency installers must pass a valid argv.

Regression tests for #11665: TavilyExtractorTool ran ``["uv pip", ...]``
(an executable literally named "uv pip") and MCPServerAdapter passed the
package spec as one argv element containing a space and shell quotes, so
accepting the install prompt could never work.
"""

import subprocess
from unittest.mock import patch

from crewai_tools.adapters import mcp_adapter
from crewai_tools.tools.tavily_extractor_tool import tavily_extractor_tool
import pytest


def test_tavily_extractor_installer_runs_uv_pip_install():
    with (
        patch.object(tavily_extractor_tool, "TAVILY_AVAILABLE", False),
        patch("click.confirm", return_value=True),
        patch("subprocess.run") as run,
        pytest.raises(ImportError, match="has been installed"),
    ):
        tavily_extractor_tool.TavilyExtractorTool()

    run.assert_called_once_with(
        ["uv", "pip", "install", "tavily-python"], check=True
    )


@pytest.mark.parametrize(
    "failure",
    [
        subprocess.CalledProcessError(1, "uv"),
        FileNotFoundError(2, "No such file or directory", "uv"),
    ],
)
def test_tavily_extractor_installer_failure_is_import_error(failure):
    with (
        patch.object(tavily_extractor_tool, "TAVILY_AVAILABLE", False),
        patch("click.confirm", return_value=True),
        patch("subprocess.run", side_effect=failure),
        pytest.raises(ImportError, match="install it manually"),
    ):
        tavily_extractor_tool.TavilyExtractorTool()


def test_mcp_adapter_installer_success_asks_for_restart():
    # MCPAdapt is only defined when the optional import succeeded, so a
    # freshly installed package cannot be used in this process; mirror
    # Tavily and ask for a restart instead of falling through to NameError.
    with (
        patch.object(mcp_adapter, "MCP_AVAILABLE", False),
        patch("click.confirm", return_value=True),
        patch("subprocess.run") as run,
        pytest.raises(ImportError, match="has been installed.*restart"),
    ):
        mcp_adapter.MCPServerAdapter({"command": "echo"})

    run.assert_called_once_with(
        ["uv", "add", "mcp", "crewai-tools[mcp]"], check=True
    )


@pytest.mark.parametrize(
    "failure",
    [
        subprocess.CalledProcessError(1, "uv"),
        FileNotFoundError(2, "No such file or directory", "uv"),
    ],
)
def test_mcp_adapter_installer_runs_uv_add_with_separate_packages(failure):
    with (
        patch.object(mcp_adapter, "MCP_AVAILABLE", False),
        patch("click.confirm", return_value=True),
        patch("subprocess.run", side_effect=failure) as run,
        pytest.raises(ImportError, match="Failed to install mcp package"),
    ):
        mcp_adapter.MCPServerAdapter({"command": "echo"})

    run.assert_called_once_with(
        ["uv", "add", "mcp", "crewai-tools[mcp]"], check=True
    )
