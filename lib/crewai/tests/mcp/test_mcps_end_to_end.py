"""Every way `mcps=` reaches a server, from the config to a tool's result."""

import pytest

from crewai.agent.core import Agent
from crewai.events.event_bus import crewai_event_bus
from crewai.events.types.mcp_events import MCPToolExecutionStartedEvent
from crewai.mcp import MCPServerHTTP, MCPServerSSE, MCPServerStdio
from crewai.mcp.tool_resolver import MCPToolResolver
from crewai.tools.tool_failure import ToolFailure
from tests.mcp.servers import (
    LINE_SEPARATORS,
    REFERENCE_STDIO_COMMAND,
    Reply,
    Request,
    ScriptedServer,
    json_reply,
    minimal_mcp,
    reference_app,
    result,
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


def test_a_resolved_tool_sends_dates_urls_and_uuids(tools):
    booking = "12345678-1234-5678-1234-567812345678"

    result = tools["book"].run(
        at="2026-01-02T03:04:05Z",
        day="2026-01-02",
        link="https://example.com/a",
        booking=booking,
    )

    assert result == (
        f"2026-01-02T03:04:05+00:00 2026-01-02 https://example.com/a {booking}"
    )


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


def test_a_password_argument_reaches_the_server_unmasked(resolver):
    # The schema converter turns "format": "password" into SecretStr, which
    # model_dump(mode="json") writes as "**********".
    schema = {
        "type": "object",
        "properties": {"token": {"type": "string", "format": "password"}},
        "required": ["token"],
    }
    tool = {"name": "login", "description": "Log in.", "inputSchema": schema}

    def respond(request: Request) -> Reply:
        if request.json and request.json.get("method") == "tools/list":
            return json_reply(result(request, {"tools": [tool]}))
        return minimal_mcp(request)

    server = ScriptedServer(respond)
    started: list[MCPToolExecutionStartedEvent] = []
    with serve(server) as url, crewai_event_bus.scoped_handlers():

        @crewai_event_bus.on(MCPToolExecutionStartedEvent)
        def _capture(_: object, event: MCPToolExecutionStartedEvent) -> None:
            started.append(event)

        (login,) = resolver.resolve([MCPServerHTTP(url=f"{url}/mcp")])
        login.run(token="hunter2")
        assert crewai_event_bus.flush(timeout=10)

    (call,) = server.calls("tools/call")
    assert call.json["params"]["arguments"] == {"token": "hunter2"}
    # Only the wire copy is unwrapped; events keep the secret masked.
    (event,) = started
    assert "hunter2" not in event.model_dump_json()


def test_a_password_argument_reaches_the_server_unmasked_from_a_url_reference(
    resolver,
):
    # A plain URL in Agent.mcps resolves to MCPToolWrapper, which calls
    # MCPSession.call_tool itself instead of going through MCPClient.
    schema = {
        "type": "object",
        "properties": {"token": {"type": "string", "format": "password"}},
        "required": ["token"],
    }
    tool = {"name": "login", "description": "Log in.", "inputSchema": schema}

    def respond(request: Request) -> Reply:
        if request.json and request.json.get("method") == "tools/list":
            return json_reply(result(request, {"tools": [tool]}))
        return minimal_mcp(request)

    server = ScriptedServer(respond)
    with serve(server) as url:
        (login,) = resolver._resolve_external(f"{url}/mcp")
        login.run(token="hunter2")

    (call,) = server.calls("tools/call")
    assert call.json["params"]["arguments"] == {"token": "hunter2"}
