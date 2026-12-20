"""Every way `mcps=` reaches a server, from the config to a tool's result."""

import pytest

from crewai.agent.core import Agent
from crewai.mcp import MCPServerHTTP, MCPServerSSE, MCPServerStdio
from crewai.mcp.tool_resolver import MCPToolResolver
from crewai.tools.tool_failure import ToolFailure
from tests.mcp.servers import (
    LINE_SEPARATORS,
    REFERENCE_STDIO_COMMAND,
    reference_app,
    serve,
)


pytestmark = pytest.mark.block_network(allowed_hosts=[r"^127\.0\.0\.1$"])


@pytest.fixture
def resolver():
    agent = Agent(role="Test Agent", goal="Test goal", backstory="Test backstory")
    return MCPToolResolver(agent=agent, logger=agent._logger)


@pytest.fixture(params=["stdio", "streamable-http", "streamable-http-json", "sse"])
def tools(request, resolver):
    """The reference server's tools, resolved from the config for one transport."""
    if request.param == "stdio":
        command, *args = REFERENCE_STDIO_COMMAND
        resolved = resolver.resolve([MCPServerStdio(command=command, args=args)])
        yield {tool.original_tool_name: tool for tool in resolved}
        return
    with serve(reference_app(request.param)) as url:
        if request.param == "sse":
            config = MCPServerSSE(url=f"{url}/sse")
        else:
            config = MCPServerHTTP(url=f"{url}/mcp")
        resolved = resolver.resolve([config])
        yield {tool.original_tool_name: tool for tool in resolved}


def test_a_configured_server_becomes_tools_with_typed_arguments(tools):
    assert set(tools) >= {"add", "fail", "separators"}
    assert set(tools["add"].args_schema.model_fields) == {"a", "b"}
    assert tools["add"].description.endswith("Add two numbers.")


def test_a_resolved_tool_runs(tools):
    assert tools["add"].run(a=2, b=40) == "42"
    assert tools["separators"].run() == LINE_SEPARATORS


@pytest.mark.asyncio
async def test_a_resolved_tool_runs_from_inside_a_running_event_loop(tools):
    assert tools["add"].run(a=2, b=40) == "42"


def test_a_tool_the_server_fails_returns_a_tool_failure(tools):
    failure = tools["fail"].run()

    assert isinstance(failure, ToolFailure)
    assert "boom" in failure.message


@pytest.mark.parametrize("app", ["streamable-http", "streamable-http-json"])
def test_a_plain_url_reference_becomes_tools_that_run(resolver, app):
    with serve(reference_app(app)) as url:
        tools = {
            tool.original_tool_name: tool
            for tool in resolver._resolve_external(f"{url}/mcp")
        }
        (only_add,) = resolver._resolve_external(f"{url}/mcp#add")

        assert set(tools) >= {"add", "fail", "separators"}
        assert set(tools["add"].args_schema.model_fields) == {"a", "b"}
        assert tools["add"].run(a=2, b=40) == "42"
        assert tools["separators"].run() == LINE_SEPARATORS
        assert only_add.original_tool_name == "add"
