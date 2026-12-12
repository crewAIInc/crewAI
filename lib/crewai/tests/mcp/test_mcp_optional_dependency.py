"""The ``mcp`` SDK is an optional extra: crewai must work, and fail clearly, without it."""

import subprocess
import sys
import textwrap


def _run_without_mcp_sdk(code: str) -> subprocess.CompletedProcess[str]:
    """Run ``code`` in a fresh interpreter where ``import mcp`` fails."""
    prelude = "import sys; sys.modules['mcp'] = None\n"
    return subprocess.run(
        [sys.executable, "-c", prelude + textwrap.dedent(code)],
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_crewai_mcp_package_imports_without_sdk():
    result = _run_without_mcp_sdk(
        """
        import crewai
        from crewai.mcp import MCPClient, MCPServerStdio, MCPToolResolver
        from crewai.mcp.transports.base import MCPReadStream, MCPWriteStream
        from crewai.mcp.transports.stdio import StdioTransport
        """
    )
    assert result.returncode == 0, result.stderr


def test_connecting_without_sdk_points_to_the_extra():
    result = _run_without_mcp_sdk(
        """
        import asyncio
        from crewai.mcp import MCPClient
        from crewai.mcp.transports.stdio import StdioTransport

        client = MCPClient(StdioTransport(command="echo"))
        try:
            asyncio.run(client.connect())
        except ImportError as e:
            print(e)
        """
    )
    assert result.returncode == 0, result.stderr
    assert "crewai[mcp]" in result.stdout
