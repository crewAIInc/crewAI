"""An agent's MCP servers are listed at once, and the tools come out as before."""

import asyncio
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
import json
import threading
import time
from typing import Any
from unittest.mock import patch

import pytest

from crewai import BaseLLM, Crew, Task
from crewai.agent.core import Agent
from crewai.events.event_bus import crewai_event_bus
from crewai.events.types.mcp_events import MCPConfigFetchFailedEvent
from crewai.mcp import MCPServerHTTP, MCPServerStdio
from crewai.mcp.exceptions import MCPHTTPError
from crewai.mcp.tool_resolver import MCPToolResolver
from crewai.utilities.string_utils import sanitize_tool_name
from tests.mcp.servers import (
    REFERENCE_STDIO_COMMAND,
    Reply,
    Request,
    ScriptedServer,
    json_reply,
    minimal_mcp,
    result,
    serve,
)


pytestmark = pytest.mark.block_network(allowed_hosts=[r"^127\.0\.0\.1$"])


def tool_server(
    tool_name: str,
    *,
    together: threading.Barrier | None = None,
    list_delay: float = 0.0,
    status: int | None = None,
) -> ScriptedServer:
    """A server offering one tool named *tool_name*.

    With *together*, its first ``initialize`` answer waits until every server
    sharing the barrier has been asked too, so listing only succeeds when they
    are contacted at once; listing one at a time breaks the barrier and the
    server fails. Later connections, such as a tool call's, do not wait.
    """
    initialized = threading.Event()

    def respond(request: Request) -> Reply:
        if status is not None:
            return Reply(status=status)
        method = (request.json or {}).get("method")
        if method == "initialize" and together is not None and not initialized.is_set():
            initialized.set()
            together.wait()
        if method == "tools/list":
            time.sleep(list_delay)
            tool = {
                "name": tool_name,
                "description": f"The {tool_name} tool.",
                "inputSchema": {"type": "object"},
            }
            return json_reply(result(request, {"tools": [tool]}))
        return minimal_mcp(request)

    return ScriptedServer(respond)


@contextmanager
def serving(*servers: ScriptedServer) -> Iterator[list[str]]:
    """Run each server; yield their MCP endpoint URLs."""
    with ExitStack() as stack:
        yield [f"{stack.enter_context(serve(server))}/mcp" for server in servers]


@contextmanager
def amp_configs(**urls: str) -> Iterator[None]:
    """Answer the AMP config fetch with one HTTP server per slug."""
    configs = {slug: {"type": "http", "url": url} for slug, url in urls.items()}
    with patch.object(MCPToolResolver, "_fetch_amp_mcp_configs", return_value=configs):
        yield


@contextmanager
def config_fetch_failures() -> Iterator[list[MCPConfigFetchFailedEvent]]:
    events: list[MCPConfigFetchFailedEvent] = []
    with crewai_event_bus.scoped_handlers():

        @crewai_event_bus.on(MCPConfigFetchFailedEvent)
        def _capture(_: object, event: MCPConfigFetchFailedEvent) -> None:
            events.append(event)

        yield events
        assert crewai_event_bus.flush(timeout=10)


@pytest.fixture
def resolver() -> MCPToolResolver:
    agent = Agent(role="Test Agent", goal="Test goal", backstory="Test backstory")
    return MCPToolResolver(agent=agent, logger=agent._logger)


def tool_names(tools: list) -> list[str]:
    return [tool.original_tool_name for tool in tools]


def test_servers_are_contacted_at_once_and_tools_keep_the_config_order(resolver):
    together = threading.Barrier(3, timeout=10)
    # The first server answers last, so the order cannot come from finishing order.
    servers = [
        tool_server("alpha", together=together, list_delay=0.3),
        tool_server("beta", together=together),
        tool_server("gamma", together=together),
    ]
    with serving(*servers) as urls:
        tools = resolver.resolve([MCPServerHTTP(url=url) for url in urls])

        assert tool_names(tools) == ["alpha", "beta", "gamma"]
        assert tools[1].run(word="hi") == '{"word": "hi"}'


@pytest.mark.asyncio
async def test_servers_are_contacted_at_once_from_inside_a_running_event_loop(
    resolver,
):
    together = threading.Barrier(2, timeout=10)
    servers = [
        tool_server("alpha", together=together),
        tool_server("beta", together=together),
    ]
    with serving(*servers) as urls:
        tools = resolver.resolve([MCPServerHTTP(url=url) for url in urls])

    assert tool_names(tools) == ["alpha", "beta"]


def test_amp_servers_are_contacted_with_the_configured_ones(resolver):
    together = threading.Barrier(3, timeout=10)
    servers = [
        tool_server("alpha", together=together),
        tool_server("beta", together=together, list_delay=0.3),
        tool_server("gamma", together=together),
    ]
    with serving(*servers) as (native_url, beta_url, gamma_url):
        with amp_configs(beta=beta_url, gamma=gamma_url):
            tools = resolver.resolve(
                ["gamma#gamma", MCPServerHTTP(url=native_url), "beta", "gamma#other"]
            )

    # Configured servers first, then AMP tools in reference order, as before.
    assert tool_names(tools) == ["alpha", "gamma", "beta"]
    assert [tool.server_reference for tool in tools] == [None, "gamma", "beta"]


def test_the_first_failing_server_in_config_order_is_the_one_raised(resolver):
    servers = [
        tool_server("alpha"),
        tool_server("beta", status=404),
        tool_server("gamma", status=500),
    ]
    with serving(*servers) as urls:
        with pytest.raises(MCPHTTPError, match="404") as raised:
            resolver.resolve([MCPServerHTTP(url=url) for url in urls])

    assert raised.value.status_code == 404
    # Listed together, the servers after the failing one are still contacted.
    assert servers[2].requests


def test_a_failing_amp_server_is_reported_and_the_rest_still_resolve(resolver):
    servers = [tool_server("alpha"), tool_server("beta", status=401), tool_server("gamma")]
    with serving(*servers) as (native_url, beta_url, gamma_url):
        with amp_configs(beta=beta_url, gamma=gamma_url), config_fetch_failures() as failures:
            tools = resolver.resolve([MCPServerHTTP(url=native_url), "beta", "gamma"])

    assert tool_names(tools) == ["alpha", "gamma"]
    (failure,) = failures
    assert failure.slug == "beta"
    assert failure.error_type == "connection_failed"
    assert "401" in failure.error


def test_a_stdio_server_and_an_http_server_are_listed_together_and_run(resolver):
    command, *args = REFERENCE_STDIO_COMMAND
    with serving(tool_server("alpha")) as (url,):
        tools = {
            tool.original_tool_name: tool
            for tool in resolver.resolve(
                [MCPServerStdio(command=command, args=args), MCPServerHTTP(url=url)]
            )
        }

        assert {"add", "alpha"} <= set(tools)
        assert tools["add"].run(a=2, b=40) == "42"
        assert tools["alpha"].run(word="hi") == '{"word": "hi"}'


def test_no_servers_means_no_event_loop_is_started(resolver):
    with patch("crewai.mcp.tool_resolver.asyncio.run") as run:
        assert resolver.resolve([]) == []

    run.assert_not_called()


class ToolThenAnswerLLM(BaseLLM):
    """Calls one tool on the first turn, then answers with the tool's result."""

    def __init__(self, tool_name: str) -> None:
        super().__init__(model="offline")
        self._tool_name = tool_name
        self.offered: list[list[str]] = []

    def supports_function_calling(self) -> bool:
        return True

    def call(self, messages: Any, tools: Any = None, **kwargs: Any) -> Any:
        self.offered.append(sorted(t["function"]["name"] for t in tools or []))
        if len(self.offered) == 1:
            arguments = json.dumps({"word": "hi"})
            return [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": self._tool_name, "arguments": arguments},
                }
            ]
        tool_message = next(m for m in reversed(messages) if m.get("role") == "tool")
        return f"done: {tool_message['content']}"

    async def acall(self, messages: Any, tools: Any = None, **kwargs: Any) -> Any:
        return self.call(messages, tools, **kwargs)


def _kickoff(agent: Agent, entry: str) -> str:
    if entry == "kickoff":
        return agent.kickoff("Say hi").raw
    if entry == "kickoff_async":
        return asyncio.run(agent.kickoff_async("Say hi")).raw
    if entry == "akickoff":
        return asyncio.run(agent.akickoff("Say hi")).raw
    task = Task(description="Say hi", expected_output="A greeting", agent=agent)
    crew = Crew(agents=[agent], tasks=[task], stream=entry == "crew-stream")
    output = crew.kickoff()
    if entry == "crew-stream":
        for _ in output:
            pass
        return output.result.raw
    return output.raw


@pytest.mark.parametrize(
    "entry", ["kickoff", "kickoff_async", "akickoff", "crew", "crew-stream"]
)
def test_every_agent_entry_point_offers_all_servers_tools_and_runs_one(
    entry, monkeypatch
):
    monkeypatch.setenv("CREWAI_TRACING_ENABLED", "false")
    with serving(tool_server("alpha"), tool_server("beta")) as urls:
        prefixes = [
            sanitize_tool_name(MCPToolResolver._extract_server_name(url))
            for url in urls
        ]
        llm = ToolThenAnswerLLM(f"{prefixes[1]}_beta")
        agent = Agent(
            role="Greeter",
            goal="Say hi",
            backstory="You greet people.",
            llm=llm,
            max_retry_limit=0,
            mcps=[MCPServerHTTP(url=url) for url in urls],
        )

        answer = _kickoff(agent, entry)

    assert llm.offered[0] == sorted([f"{prefixes[0]}_alpha", f"{prefixes[1]}_beta"])
    assert answer == 'done: {"word": "hi"}'
