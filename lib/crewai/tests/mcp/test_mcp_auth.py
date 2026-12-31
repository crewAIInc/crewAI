"""MCPServerHTTP.auth: an httpx.Auth run on every request to the MCP server."""

from contextvars import ContextVar
import json
import threading
import time

import httpx
from mcp.server.fastmcp import Context, FastMCP
from pydantic import BaseModel
import pytest
import uvicorn

from crewai import Agent, BaseLLM, Crew, Task
from crewai.agent.conversation import agent_flow
from crewai.events.listeners.tracing.utils import safe_serialize_to_dict
from crewai.events.types.agent_events import AgentExecutionErrorEvent
from crewai.flow.persistence.sqlite import SQLiteFlowPersistence
from crewai.mcp import MCPServerHTTP
from crewai.mcp.client import MCPClient
from crewai.mcp.transports.base import BaseTransport, TransportType
from crewai.mcp.transports.http import HTTPTransport
from crewai.mcp.types import LATEST_PROTOCOL_VERSION, JSONRPCMessage
from crewai.mcp.tool_resolver import MCPToolResolver
from crewai.tools import current_state
from crewai.utilities.string_utils import sanitize_tool_name


pytestmark = pytest.mark.block_network(allowed_hosts=[r"^127\.0\.0\.1$"])

SECRET = "signing-secret-that-must-not-leak"


class StateSigner(httpx.Auth):
    """Signs each request for the user in the turn's state, like a customer's signer."""

    def __init__(self, secret: str = SECRET) -> None:
        self.secret = secret

    def auth_flow(self, request):
        request.headers["Authorization"] = f"Bearer {current_state().user_id}"
        yield request


caller: ContextVar[str] = ContextVar("caller")


class ContextVarSigner(httpx.Auth):
    def auth_flow(self, request):
        request.headers["Authorization"] = f"Bearer {caller.get()}"
        yield request


class DeskState(BaseModel):
    user_id: str | None = None


class ScriptedLLM(BaseLLM):
    def __init__(self, *responses):
        super().__init__(model="scripted")
        self.responses = list(responses)
        self.received = []
        self.tool_names = []

    def supports_function_calling(self):
        return True

    def call(self, messages, tools=None, **kwargs):
        self.received.append(list(messages))
        self.tool_names.append([t["function"]["name"] for t in tools or []])
        return self.responses.pop(0)

    async def acall(self, messages, **kwargs):
        return self.call(messages, **kwargs)


def call_tool(name):
    return [
        {
            "id": "call_0",
            "type": "function",
            "function": {"name": name, "arguments": "{}"},
        }
    ]


@pytest.fixture
def mcp_server():
    """A real streamable-HTTP MCP server on localhost that records every request."""
    server = FastMCP("desk", stateless_http=True, json_response=True)

    @server.tool()
    def whoami(ctx: Context) -> str:
        """Tell which bearer the request carried."""
        return f"server saw {ctx.request_context.request.headers['authorization']}"

    @server.tool()
    def admin_report() -> str:
        """Listed only for the admin bearer."""
        return "admin report"

    async def list_tools_for_the_bearer():
        headers = server.get_context().request_context.request.headers
        tools = await server.list_tools()
        if headers.get("authorization") == "Bearer admin":
            return tools
        return [tool for tool in tools if tool.name != "admin_report"]

    server._mcp_server.list_tools()(list_tools_for_the_bearer)
    inner = server.streamable_http_app()
    requests: list[tuple[str, str | None, str | None]] = []

    async def recording_app(scope, receive, send):
        if scope["type"] != "http":
            return await inner(scope, receive, send)
        body = b""
        while True:
            message = await receive()
            body += message.get("body", b"")
            if not message.get("more_body"):
                break
        headers = dict(scope["headers"])
        method = json.loads(body).get("method") if body else None
        authorization = headers.get(b"authorization")
        requests.append(
            (scope["method"], method, authorization and authorization.decode())
        )
        replayed = False

        async def replay():
            nonlocal replayed
            if replayed:
                return await receive()
            replayed = True
            return {"type": "http.request", "body": body, "more_body": False}

        return await inner(scope, replay, send)

    config = uvicorn.Config(recording_app, host="127.0.0.1", port=0, log_level="error")
    uv_server = uvicorn.Server(config)
    thread = threading.Thread(target=uv_server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not uv_server.started:
        assert time.monotonic() < deadline, "MCP test server did not start"
        time.sleep(0.05)
    port = uv_server.servers[0].sockets[0].getsockname()[1]
    try:
        yield f"http://127.0.0.1:{port}/mcp", requests
    finally:
        uv_server.should_exit = True
        thread.join(timeout=10)


@pytest.fixture(autouse=True)
def no_tracing(monkeypatch):
    monkeypatch.setenv("CREWAI_TRACING_ENABLED", "false")


def rpc_methods(requests, bearer):
    return {method for _, method, auth in requests if auth == bearer and method}


def test_each_turn_signs_its_tool_list_and_tool_call_for_the_user_in_its_state(
    mcp_server, tmp_path
):
    url, requests = mcp_server
    tool_name = sanitize_tool_name(f"{MCPToolResolver._extract_server_name(url)}_whoami")
    llm = ScriptedLLM(call_tool(tool_name), "Alice done.", call_tool(tool_name), "Bob done.")
    flow_class = agent_flow(
        lambda: Agent(
            role="Desk assistant",
            goal="Help the user",
            backstory="You are concise.",
            llm=llm,
            conversational=True,
            max_retry_limit=0,
            state=DeskState,
            external_editable_state=["user_id"],
            agent_hidden_state=["user_id"],
            mcps=[MCPServerHTTP(url=url, auth=StateSigner())],
        ),
        state=DeskState,
        external_editable_state=["user_id"],
    )
    db = SQLiteFlowPersistence(str(tmp_path / "state.db"))

    first = flow_class(persistence=db).handle_turn(
        "Who am I?", session_id="alice-chat", state={"user_id": "alice"}
    )
    alice_requests = list(requests)
    second = flow_class(persistence=db).handle_turn(
        "Who am I?", session_id="bob-chat", state={"user_id": "bob"}
    )
    bob_requests = requests[len(alice_requests) :]

    assert (first.raw, second.raw) == ("Alice done.", "Bob done.")
    assert tool_name in llm.tool_names[0]
    assert {"tools/list", "tools/call"} <= rpc_methods(alice_requests, "Bearer alice")
    assert {"tools/list", "tools/call"} <= rpc_methods(bob_requests, "Bearer bob")
    assert {auth for _, _, auth in alice_requests} == {"Bearer alice"}
    assert {auth for _, _, auth in bob_requests} == {"Bearer bob"}
    tool_results = [
        m["content"] for call in llm.received for m in call if m.get("role") == "tool"
    ]
    assert tool_results == ["server saw Bearer alice", "server saw Bearer bob"]


@pytest.mark.parametrize("streamable", [True, False])
def test_auth_reads_the_callers_context_for_listing_and_for_each_call(
    mcp_server, streamable
):
    url, requests = mcp_server
    agent = Agent(role="r", goal="g", backstory="b")
    resolver = MCPToolResolver(agent=agent, logger=agent._logger)
    config = MCPServerHTTP(url=url, streamable=streamable, auth=ContextVarSigner())

    token = caller.set("lister")
    try:
        (tool,) = resolver.resolve([config])
    finally:
        caller.reset(token)
    token = caller.set("caller-1")
    try:
        result = tool.run()
    finally:
        caller.reset(token)

    assert result == "server saw Bearer caller-1"
    assert "tools/list" in rpc_methods(requests, "Bearer lister")
    assert "tools/call" in rpc_methods(requests, "Bearer caller-1")
    assert None not in {auth for _, _, auth in requests}


def test_a_reused_agent_offers_each_kickoff_only_the_tools_its_caller_listed(
    mcp_server,
):
    url, _ = mcp_server
    llm = ScriptedLLM("Admin done.", "User done.")
    agent = Agent(
        role="r",
        goal="g",
        backstory="b",
        llm=llm,
        mcps=[MCPServerHTTP(url=url, auth=ContextVarSigner())],
    )

    for name in ("admin", "user"):
        token = caller.set(name)
        try:
            agent.kickoff("Hi")
        finally:
            caller.reset(token)

    prefix = sanitize_tool_name(MCPToolResolver._extract_server_name(url))
    admin_tools, user_tools = llm.tool_names
    assert sorted(admin_tools) == [f"{prefix}_admin_report", f"{prefix}_whoami"]
    assert user_tools == [f"{prefix}_whoami"]
    assert not agent.tools


def test_a_cached_agent_calls_a_server_with_auth_again_for_each_caller(mcp_server):
    url, requests = mcp_server
    tool_name = sanitize_tool_name(f"{MCPToolResolver._extract_server_name(url)}_whoami")
    llm = ScriptedLLM(call_tool(tool_name), "Alice done.", call_tool(tool_name), "Bob done.")
    agent = Agent(
        role="r",
        goal="g",
        backstory="b",
        llm=llm,
        cache=True,
        mcps=[MCPServerHTTP(url=url, auth=ContextVarSigner())],
    )

    for name in ("alice", "bob"):
        token = caller.set(name)
        try:
            agent.kickoff("Who am I?")
        finally:
            caller.reset(token)

    tool_results = [
        m["content"] for call in llm.received for m in call if m.get("role") == "tool"
    ]
    assert tool_results == ["server saw Bearer alice", "server saw Bearer bob"]
    assert "tools/call" in rpc_methods(requests, "Bearer bob")


def test_a_request_the_signer_cannot_sign_never_reaches_the_server(mcp_server):
    url, requests = mcp_server
    agent = Agent(role="r", goal="g", backstory="b")
    resolver = MCPToolResolver(agent=agent, logger=agent._logger)

    with pytest.raises(Exception, match="current_state\\(\\) is only available"):
        resolver.resolve([MCPServerHTTP(url=url, auth=StateSigner())])

    assert requests == []


@pytest.fixture
def empty_tool_list_cache(monkeypatch):
    monkeypatch.setattr("crewai.mcp.client._mcp_schema_cache", {})


def resolve_as(resolver, config, name):
    token = caller.set(name)
    try:
        return resolver.resolve([config])
    finally:
        caller.reset(token)


def test_callers_with_different_header_credentials_never_share_a_cached_tool_list(
    mcp_server, empty_tool_list_cache
):
    url, requests = mcp_server
    agent = Agent(role="r", goal="g", backstory="b")
    resolver = MCPToolResolver(agent=agent, logger=agent._logger)

    for name in ("alice", "bob", "alice"):
        resolver.resolve(
            [
                MCPServerHTTP(
                    url=url,
                    headers={"Authorization": f"Bearer {name}"},
                    cache_tools_list=True,
                )
            ]
        )

    listings = [auth for _, method, auth in requests if method == "tools/list"]
    # Bob gets his own list, and Alice's second run reuses hers.
    assert listings == ["Bearer alice", "Bearer bob"]


def test_a_server_with_auth_lists_its_tools_for_each_caller_even_with_the_cache_on(
    mcp_server, empty_tool_list_cache
):
    url, requests = mcp_server
    agent = Agent(
        role="r",
        goal="g",
        backstory="b",
        mcps=[{"url": url, "auth": ContextVarSigner(), "cache_tools_list": True}],
    )
    (config,) = agent.mcps
    resolver = MCPToolResolver(agent=agent, logger=agent._logger)

    resolve_as(resolver, config, "alice")
    resolve_as(resolver, config, "bob")

    assert isinstance(config, MCPServerHTTP)
    assert isinstance(config.auth, ContextVarSigner)
    assert "tools/list" in rpc_methods(requests, "Bearer alice")
    assert "tools/list" in rpc_methods(requests, "Bearer bob")


def test_a_server_without_auth_still_serves_its_tool_list_from_the_cache(
    mcp_server, empty_tool_list_cache
):
    url, requests = mcp_server
    agent = Agent(role="r", goal="g", backstory="b")
    resolver = MCPToolResolver(agent=agent, logger=agent._logger)
    config = MCPServerHTTP(url=url, cache_tools_list=True)

    (first,) = resolver.resolve([config])
    (second,) = resolver.resolve([config])

    assert first.name == second.name
    assert [m for _, m, _ in requests].count("tools/list") == 1


@pytest.mark.asyncio
async def test_modifying_listed_tools_does_not_change_cached_results(
    mcp_server: tuple[str, list[tuple[str, str | None, str | None]]],
    empty_tool_list_cache: None,
) -> None:
    """Callers can edit a tool schema or filter the list without affecting others."""
    url, requests = mcp_server
    async with MCPClient(HTTPTransport(url=url), cache_tools_list=True) as client:
        first = await client.list_tools()
        first[0]["inputSchema"]["properties"]["local"] = {"type": "string"}

    async with MCPClient(HTTPTransport(url=url), cache_tools_list=True) as client:
        second = await client.list_tools()
        assert "local" not in second[0]["inputSchema"]["properties"]
        second.clear()
        third = await client.list_tools()

    assert [tool["name"] for tool in third] == ["whoami"]
    assert [method for _, method, _ in requests].count("tools/list") == 1


class InMemoryServer(BaseTransport):
    """A custom transport whose server, in memory, offers one tool of its own."""

    def __init__(self, tool: str) -> None:
        super().__init__()
        self.tool = tool
        self.listings = 0

    @property
    def transport_type(self) -> TransportType:
        return TransportType.STDIO

    async def connect(self) -> "InMemoryServer":
        self._open()
        return self

    async def disconnect(self) -> None:
        self._close()

    async def send(self, message: JSONRPCMessage) -> None:
        if message.id is None:
            return
        if message.method == "initialize":
            result = {
                "protocolVersion": LATEST_PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": self.tool, "version": "1"},
            }
        else:
            self.listings += 1
            result = {"tools": [{"name": self.tool, "inputSchema": {"type": "object"}}]}
        self._deliver(JSONRPCMessage(jsonrpc="2.0", id=message.id, result=result))


@pytest.mark.asyncio
async def test_servers_behind_a_custom_transport_never_share_a_cached_tool_list(
    empty_tool_list_cache,
):
    listed = []
    servers = [InMemoryServer("alpha_tool"), InMemoryServer("beta_tool")]
    for server in [*servers, servers[0]]:
        async with MCPClient(server, cache_tools_list=True) as client:
            listed.append([tool["name"] for tool in await client.list_tools()])

    assert listed == [["alpha_tool"], ["beta_tool"], ["alpha_tool"]]
    # Nothing is cached for a transport whose server cannot be identified.
    assert [server.listings for server in servers] == [2, 1]


def test_dumps_of_a_config_its_agent_and_crew_leave_the_auth_out():
    config = MCPServerHTTP(
        url="https://mcp.example.com/mcp", headers={"X-Team": "a"}, auth=StateSigner()
    )
    agent = Agent(role="r", goal="g", backstory="b", llm="gpt-4o-mini", mcps=[config])
    crew = Crew(agents=[agent], tasks=[Task(description="d", expected_output="o", agent=agent)])

    assert "auth" not in config.model_dump()
    assert agent.model_dump(mode="json")["mcps"] == [
        {
            "url": "https://mcp.example.com/mcp",
            "headers": {"X-Team": "a"},
            "streamable": True,
            "tool_filter": None,
            "cache_tools_list": False,
        }
    ]
    assert json.loads(config.model_dump_json()) == agent.model_dump(mode="json")["mcps"][0]
    assert '"url":"https://mcp.example.com/mcp"' in crew.model_dump_json()
    for dumped in (config.model_dump_json(), agent.model_dump_json(), crew.model_dump_json()):
        assert SECRET not in dumped
        assert "StateSigner" not in dumped
    assert agent.mcps[0].auth is config.auth


def test_trace_events_and_reprs_leave_the_auth_out_when_the_config_cannot_be_dumped():
    config = MCPServerHTTP(
        url="https://mcp.example.com/mcp",
        auth=StateSigner(),
        tool_filter=lambda tool: True,
    )
    agent = Agent(role="r", goal="g", backstory="b", llm="gpt-4o-mini", mcps=[config])
    task = Task(description="d", expected_output="o", agent=agent)

    traced = json.dumps(
        safe_serialize_to_dict(AgentExecutionErrorEvent(agent=agent, task=task, error="boom"))
    )

    assert "https://mcp.example.com/mcp" in traced
    assert "StateSigner" not in traced
    assert "StateSigner" not in repr(config)
    assert SECRET not in traced + repr(config)
