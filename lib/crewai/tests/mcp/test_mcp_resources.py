"""Tests for MCP resources support across client, filters, resolver, and Agent."""

import asyncio
import subprocess
import sys
import threading
import time
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

from crewai import Agent, BaseLLM, Crew, Task
from crewai.mcp import (
    MCPClient,
    MCPServerHTTP,
    MCPServerSSE,
    MCPServerStdio,
    StaticResourceFilter,
    create_dynamic_tool_filter,
    create_static_resource_filter,
)
from crewai.mcp.client import _mcp_schema_cache
from crewai.mcp.content import resource_contents_to_text
from crewai.mcp.exceptions import MCPAuthenticationError
from crewai.mcp.session import MCPServerError, MCPSession
from crewai.mcp.tool_resolver import MCPToolResolver
from crewai.mcp.transports.base import BaseTransport, TransportType
from crewai.mcp.transports.http import HTTPTransport
from crewai.mcp.types import (
    BlobResourceContents,
    JSONRPCMessage,
    Resource,
    TextResourceContents,
)
from crewai.tools.tool_failure import ToolFailure, ToolFailureReason
from crewai.utilities.string_utils import sanitize_tool_name
import httpx
from mcp.server.fastmcp import FastMCP
import pytest
import uvicorn


pytestmark = pytest.mark.block_network(allowed_hosts=[r"^127\.0\.0\.1$"])


class _DummyTransport(BaseTransport):
    def __init__(self, auth: Any = None, headers: dict[str, str] | None = None) -> None:
        super().__init__()
        self.url = "https://mcp.example.com/api"
        self.auth = auth
        self.headers = headers or {}

    @property
    def transport_type(self) -> TransportType:
        return TransportType.STREAMABLE_HTTP

    async def connect(self) -> "_DummyTransport":
        self._connected = True
        return self

    async def disconnect(self) -> None:
        self._connected = False

    async def send(self, message: JSONRPCMessage) -> None:
        return None

    async def __aenter__(self) -> "_DummyTransport":
        return await self.connect()

    async def __aexit__(self, *args: object) -> None:
        await self.disconnect()


@pytest.fixture(autouse=True)
def _clear_mcp_cache_and_tracing(monkeypatch: pytest.MonkeyPatch) -> None:
    _mcp_schema_cache.clear()
    monkeypatch.setenv("CREWAI_TRACING_ENABLED", "false")


class TestResourceContentsToText:
    def test_joins_text_resources(self) -> None:
        contents = [
            TextResourceContents(uri="docs://a", mimeType="text/plain", text="alpha"),
            TextResourceContents(uri="docs://b", mimeType="text/markdown", text="beta"),
        ]
        assert resource_contents_to_text(contents) == "alpha\nbeta"

    def test_replaces_blob_with_placeholder_without_leaking_base64(self) -> None:
        contents = [
            TextResourceContents(
                uri="docs://readme", mimeType="text/plain", text="summary"
            ),
            BlobResourceContents(
                uri="file:///diagram.png",
                mimeType="image/png",
                blob="SECRETBASE64DATA",
            ),
        ]
        rendered = resource_contents_to_text(contents)
        assert "summary" in rendered
        assert "[blob: image/png, file:///diagram.png]" in rendered
        assert "SECRETBASE64DATA" not in rendered


class _ScriptedRPCTransport(BaseTransport):
    def __init__(self) -> None:
        super().__init__()
        self.url = "https://mcp.example.com/api"
        self.requests: list[JSONRPCMessage] = []

    @property
    def transport_type(self) -> TransportType:
        return TransportType.STREAMABLE_HTTP

    async def connect(self) -> "_ScriptedRPCTransport":
        self._open()
        return self

    async def disconnect(self) -> None:
        self._close()

    async def send(self, message: JSONRPCMessage) -> None:
        self.requests.append(message)
        if message.id is None:
            return
        if message.method == "initialize":
            self._deliver(
                JSONRPCMessage(
                    id=message.id,
                    result={
                        "protocolVersion": "2025-11-25",
                        "capabilities": {"resources": {}},
                    },
                )
            )
        elif message.method == "resources/list":
            cursor = (message.params or {}).get("cursor")
            if cursor is None:
                self._deliver(
                    JSONRPCMessage(
                        id=message.id,
                        result={
                            "resources": [
                                {
                                    "name": "cfg",
                                    "title": "Config",
                                    "uri": "config://app",
                                    "description": "App settings",
                                    "mimeType": "application/json",
                                }
                            ],
                            "nextCursor": "page2",
                        },
                    )
                )
            else:
                self._deliver(
                    JSONRPCMessage(
                        id=message.id,
                        result={
                            "resources": [
                                {
                                    "name": "notes",
                                    "uri": "docs://notes",
                                    "description": "Notes",
                                    "mimeType": "text/markdown",
                                }
                            ],
                            "nextCursor": None,
                        },
                    )
                )


class TestMCPClientResources:
    def test_list_resources_paginates_and_normalizes(self) -> None:
        transport = _ScriptedRPCTransport()

        async def _run() -> None:
            async with transport, MCPSession(transport) as session:
                await session.initialize()
                client = MCPClient(transport)
                client._session = session
                client._initialized = True

                items = await client.list_resources()

                assert [item["uri"] for item in items] == [
                    "config://app",
                    "docs://notes",
                ]
                assert items[0]["title"] == "Config"
                assert items[0]["mimeType"] == "application/json"

            list_requests = [
                req for req in transport.requests if req.method == "resources/list"
            ]
            assert len(list_requests) == 2
            assert list_requests[0].params is None
            assert list_requests[1].params == {"cursor": "page2"}

        asyncio.run(_run())

    def test_list_resources_returns_empty_when_capability_absent(self) -> None:
        transport = _DummyTransport()
        transport._connected = True
        client = MCPClient(transport)
        client._initialized = True
        session = MagicMock()
        session.server_capabilities = {"tools": {}}
        session.list_resources = AsyncMock()
        client._session = session

        assert asyncio.run(client.list_resources()) == []
        session.list_resources.assert_not_awaited()

    def test_list_resource_templates_handles_method_not_found(self) -> None:
        transport = _DummyTransport()
        transport._connected = True
        client = MCPClient(transport)
        client._initialized = True
        session = MagicMock()
        session.server_capabilities = {"resources": {}}
        session.list_resource_templates = AsyncMock(
            side_effect=MCPServerError(-32601, "Method not found")
        )
        client._session = session

        assert asyncio.run(client.list_resource_templates()) == []

    def test_list_resources_cache_bypassed_when_auth_set(self) -> None:
        transport = HTTPTransport(url="https://mcp.example.com/api", auth=MagicMock())
        transport._connected = True
        client = MCPClient(transport, cache_tools_list=True)
        client._initialized = True
        session = MagicMock()
        session.server_capabilities = {"resources": {}}
        session.list_resources = AsyncMock(return_value=[])
        client._session = session

        asyncio.run(client.list_resources())
        asyncio.run(client.list_resources())
        assert session.list_resources.await_count == 2

    def test_list_resources_uses_cache_without_auth(self) -> None:
        transport = HTTPTransport(url="https://mcp.example.com/api")
        transport._connected = True
        client = MCPClient(transport, cache_tools_list=True)
        client._initialized = True
        session = MagicMock()
        session.server_capabilities = {"resources": {}}
        session.list_resources = AsyncMock(
            return_value=[Resource(name="cfg", uri="config://app")]
        )
        client._session = session

        first = asyncio.run(client.list_resources())
        second = asyncio.run(client.list_resources())
        assert first == second
        assert session.list_resources.await_count == 1

    @pytest.mark.parametrize("bad_uri", ["", "   ", "relative/path", "not a uri"])
    def test_read_resource_rejects_invalid_uri_before_connecting(
        self, bad_uri: str
    ) -> None:
        transport = _DummyTransport()
        client = MCPClient(transport)
        client.connect = AsyncMock()  # type: ignore[method-assign]

        with pytest.raises(ValueError, match="Invalid MCP resource URI"):
            asyncio.run(client.read_resource(bad_uri))
        client.connect.assert_not_awaited()

    def test_read_resource_propagates_auth_error(self) -> None:
        transport = _DummyTransport()
        transport._connected = True
        client = MCPClient(transport, max_retries=2)
        client._initialized = True

        with (
            patch.object(
                client,
                "_retry_operation",
                AsyncMock(side_effect=MCPAuthenticationError(401)),
            ),
            pytest.raises(MCPAuthenticationError),
        ):
            asyncio.run(client.read_resource("docs://secret"))

    def test_http_fastmcp_session_reads_static_and_template_resources(
        self,
    ) -> None:
        server = FastMCP("mem-res", stateless_http=True, json_response=True)

        @server.resource("config://app")
        def app_config() -> str:
            return '{"env": "prod"}'

        @server.resource("docs://{slug}")
        def doc_page(slug: str) -> str:
            return f"# {slug}"

        @server.resource("blob://asset", mime_type="application/octet-stream")
        def binary_asset() -> bytes:
            return b"\x89PNG\r\n\x1a\n"

        app = server.streamable_http_app()
        uvicorn_cfg = uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error")
        uv_server = uvicorn.Server(uvicorn_cfg)
        thread = threading.Thread(target=uv_server.run, daemon=True)
        thread.start()
        deadline = time.monotonic() + 10
        while not uv_server.started:
            assert time.monotonic() < deadline
            time.sleep(0.05)
        port = uv_server.servers[0].sockets[0].getsockname()[1]
        url = f"http://127.0.0.1:{port}/mcp"

        async def _run() -> None:
            async with MCPClient(HTTPTransport(url=url)) as client:
                resources = await client.list_resources()
                templates = await client.list_resource_templates()
                read_static = await client.read_resource("config://app")
                read_tmpl = await client.read_resource("docs://architecture")
                read_blob = await client.read_resource("blob://asset")

                assert [r["uri"] for r in resources] == ["config://app", "blob://asset"]
                assert [t["uriTemplate"] for t in templates] == ["docs://{slug}"]
                assert read_static["text"] == '{"env": "prod"}'
                assert read_tmpl["text"] == "# architecture"
                assert (
                    read_blob["text"]
                    == "[blob: application/octet-stream, blob://asset]"
                )
                assert "blob" in read_blob["contents"][0]

        try:
            asyncio.run(_run())
        finally:
            uv_server.should_exit = True
            thread.join(timeout=10)


class TestStaticResourceFilter:
    def test_scheme_and_allow_block_precedence(self) -> None:
        explicit_allow = create_static_resource_filter(
            allowed_schemes=["docs", "config"],
            allowed_uris=[
                "docs://public",
                "docs://guide/{slug}",
                "config://secret",
                "file:///etc/passwd",
            ],
            blocked_uris=["config://secret"],
        )
        assert isinstance(explicit_allow, StaticResourceFilter)
        assert explicit_allow({"uri": "docs://public"}) is True
        assert explicit_allow({"uri": "config://secret"}) is False
        assert explicit_allow({"uri": "file:///etc/passwd"}) is False
        assert explicit_allow({"uriTemplate": "docs://guide/{slug}"}) is True
        assert explicit_allow({"uri": "docs://guide/getting-started"}) is True
        assert explicit_allow({"uri": "docs://unlisted"}) is False

        scheme_only = create_static_resource_filter(
            allowed_schemes=["docs"],
            blocked_uris=["docs://private"],
        )
        assert scheme_only({"uri": "docs://anything"}) is True
        assert scheme_only({"uri": "docs://private"}) is False
        assert scheme_only({"uriTemplate": "http://{host}/x"}) is False

    def test_uri_template_allow_block_and_exact_matching(self) -> None:
        template_allow = create_static_resource_filter(
            allowed_uris=["docs://{id}", "docs://v1.0/literal+path"]
        )
        # Template allow + expanded single-segment read allowed
        assert template_allow({"uriTemplate": "docs://{id}"}) is True
        assert template_allow({"uri": "docs://123"}) is True
        # Non-matching expanded URIs stay denied under allow-list
        assert template_allow({"uri": "docs://"}) is False
        assert template_allow({"uri": "docs://123/nested"}) is False
        assert template_allow({"uri": "docs://123?query=1"}) is False
        assert template_allow({"uri": "other://123"}) is False
        # Concrete URI regex metacharacters are matched literally
        assert template_allow({"uri": "docs://v1.0/literal+path"}) is True
        assert template_allow({"uri": "docs://v1X0/literal+path"}) is False

        template_block = create_static_resource_filter(
            allowed_uris=["docs://{bucket}/{id}"],
            blocked_uris=["docs://secret/{id}"],
        )
        # Template block overrides allow-list for both template and expanded reads
        assert template_block({"uriTemplate": "docs://secret/{id}"}) is False
        assert template_block({"uri": "docs://secret/1"}) is False
        assert template_block({"uri": "docs://secret/1?bypass=1"}) is False
        assert template_block({"uri": "docs://public/1"}) is True
        assert template_block({"uri": "docs://public/1/extra"}) is False

        reserved_template = create_static_resource_filter(
            allowed_uris=["repo://docs/{+path}"],
            blocked_uris=["repo://docs/private/{+path}"],
        )
        assert reserved_template({"uri": "repo://docs/guide/intro.md"}) is True
        assert reserved_template({"uri": "repo://docs/private/keys/prod.md"}) is False
        assert reserved_template({"uri": "repo://other/guide.md"}) is False

    def test_runtime_read_tool_enforces_template_allow_and_block(self) -> None:
        config = MCPServerStdio(
            command="python",
            args=["srv.py"],
            include_resources=True,
            resource_filter=create_static_resource_filter(
                allowed_uris=["docs://{bucket}/{id}"],
                blocked_uris=["docs://secret/{id}"],
            ),
        )

        mock_client = AsyncMock()
        mock_client.connected = False
        mock_client.connect = AsyncMock()
        mock_client.disconnect = AsyncMock()
        mock_client.list_tools = AsyncMock(return_value=[])
        mock_client.list_resources = AsyncMock(return_value=[])
        mock_client.list_resource_templates = AsyncMock(
            return_value=[
                {
                    "uriTemplate": "docs://{bucket}/{id}",
                    "name": "doc_item",
                    "description": "Doc item",
                }
            ]
        )
        mock_client.read_resource = AsyncMock(
            return_value={
                "uri": "docs://public/42",
                "text": "public doc content",
                "contents": [],
            }
        )

        agent = Agent(role="R", goal="G", backstory="B")
        resolver = MCPToolResolver(agent=agent, logger=agent._logger)
        with patch("crewai.mcp.tool_resolver.MCPClient", return_value=mock_client):
            tools = resolver.resolve([config])
            read_tool = next(t for t in tools if t.name.endswith("_read_mcp_resource"))

            allowed_out = read_tool.run(uri="docs://public/42")
            assert allowed_out == "public doc content"

            blocked_out = read_tool.run(uri="docs://secret/42")
            assert isinstance(blocked_out, ToolFailure)
            assert blocked_out.code == "resource_access_denied"

            unmatched_out = read_tool.run(uri="docs://onlyone")
            assert isinstance(unmatched_out, ToolFailure)
            assert unmatched_out.code == "resource_access_denied"

        mock_client.read_resource.assert_awaited_once_with("docs://public/42")


class TestMCPToolResolverResources:
    def test_include_resources_defaults_to_false_and_preserves_behavior(self) -> None:
        config = MCPServerHTTP(url="https://mcp.example.com/api")
        assert config.include_resources is False

        mock_client = AsyncMock()
        mock_client.connected = False
        mock_client.connect = AsyncMock()
        mock_client.disconnect = AsyncMock()
        mock_client.list_tools = AsyncMock(
            return_value=[{"name": "ping", "description": "Ping"}]
        )
        mock_client.list_resources = AsyncMock()
        mock_client.list_resource_templates = AsyncMock()

        agent = Agent(role="R", goal="G", backstory="B")
        resolver = MCPToolResolver(agent=agent, logger=agent._logger)
        with patch("crewai.mcp.tool_resolver.MCPClient", return_value=mock_client):
            tools = resolver.resolve([config])

        assert len(tools) == 1
        mock_client.list_resources.assert_not_awaited()
        mock_client.list_resource_templates.assert_not_awaited()

    def test_resolves_resource_only_server_and_enforces_filter_at_read_time(
        self,
    ) -> None:
        config = MCPServerStdio(
            command="python",
            args=["srv.py"],
            include_resources=True,
            resource_filter=create_static_resource_filter(
                allowed_schemes=["docs"],
                blocked_uris=["docs://private"],
            ),
        )

        clients_created: list[Any] = []

        def _make_client(**_kwargs: Any) -> Any:
            client = AsyncMock()
            client.connected = False
            client.connect = AsyncMock()
            client.disconnect = AsyncMock()
            client.list_tools = AsyncMock(return_value=[])
            client.list_resources = AsyncMock(
                return_value=[
                    {"uri": "docs://guide", "name": "guide", "description": "Guide"},
                    {"uri": "docs://private", "name": "priv", "description": "Secret"},
                    {"uri": "file:///etc/passwd", "name": "pw", "description": "PW"},
                ]
            )
            client.list_resource_templates = AsyncMock(
                return_value=[
                    {
                        "uriTemplate": "docs://{topic}",
                        "name": "topic",
                        "description": "Topic",
                    }
                ]
            )
            client.read_resource = AsyncMock(
                return_value={
                    "uri": "docs://guide",
                    "text": "hello resource",
                    "contents": [],
                }
            )
            clients_created.append(client)
            return client

        agent = Agent(role="R", goal="G", backstory="B")
        resolver = MCPToolResolver(agent=agent, logger=agent._logger)

        with patch("crewai.mcp.tool_resolver.MCPClient", side_effect=_make_client):
            tools = resolver.resolve([config])

            tool_map = {t.name: t for t in tools}
            expected_prefix = "python_srv.py"
            assert f"{expected_prefix}_list_mcp_resources" in tool_map
            assert f"{expected_prefix}_read_mcp_resource" in tool_map

            read_tool = tool_map[f"{expected_prefix}_read_mcp_resource"]
            assert "docs://guide" in read_tool.description
            assert "docs://private" not in read_tool.description
            assert "file:///etc/passwd" not in read_tool.description

            # Allowed read opens a fresh client and returns content.
            ok_result = read_tool.run(uri="docs://guide")
            assert ok_result == "hello resource"
            assert len(clients_created) == 2

            # Disallowed scheme or blocked URI is rejected BEFORE connecting.
            blocked_res = read_tool.run(uri="docs://private")
            assert isinstance(blocked_res, ToolFailure)
            assert blocked_res.reason == ToolFailureReason.TOOL_REPORTED
            assert blocked_res.code == "resource_access_denied"

            invalid_res = read_tool.run(uri="not a valid uri")
            assert isinstance(invalid_res, ToolFailure)
            assert invalid_res.reason == ToolFailureReason.INVALID_INPUT
            assert invalid_res.code == "invalid_resource_uri"

            scheme_res = read_tool.run(uri="file:///etc/passwd")
            assert isinstance(scheme_res, ToolFailure)
            assert scheme_res.code == "resource_access_denied"

            # No additional client was opened for blocked reads.
            assert len(clients_created) == 2

            # list_mcp_resources filters at runtime too.
            listed = tool_map[f"{expected_prefix}_list_mcp_resources"].run()
            assert "docs://guide" in listed
            assert "docs://private" not in listed
            assert "file:///etc/passwd" not in listed

    def test_auth_disables_caching_on_resource_tools(self) -> None:
        config = MCPServerHTTP(
            url="https://mcp.example.com/api",
            auth=httpx.BasicAuth("user", "secret"),
            include_resources=True,
        )
        mock_client = AsyncMock()
        mock_client.connected = False
        mock_client.connect = AsyncMock()
        mock_client.disconnect = AsyncMock()
        mock_client.list_tools = AsyncMock(return_value=[])
        mock_client.list_resources = AsyncMock(
            return_value=[{"uri": "docs://guide", "name": "guide", "description": ""}]
        )
        mock_client.list_resource_templates = AsyncMock(return_value=[])

        agent = Agent(role="R", goal="G", backstory="B")
        resolver = MCPToolResolver(agent=agent, logger=agent._logger)
        with patch("crewai.mcp.tool_resolver.MCPClient", return_value=mock_client):
            tools = resolver.resolve([config])

        assert len(tools) == 2
        for tool in tools:
            assert tool.cache_function({}, "{}") is False

    def test_dynamic_filter_receives_context(self) -> None:
        config = MCPServerSSE(
            url="https://mcp.example.com/sse",
            include_resources=True,
            resource_filter=create_dynamic_tool_filter(
                lambda ctx, item: (
                    ctx.agent.role == "Reviewer"
                    and item.get("uri", item.get("uriTemplate", "")).startswith(
                        "docs://"
                    )
                )
            ),
        )
        mock_client = AsyncMock()
        mock_client.connected = False
        mock_client.connect = AsyncMock()
        mock_client.disconnect = AsyncMock()
        mock_client.list_tools = AsyncMock(return_value=[])
        mock_client.list_resources = AsyncMock(
            return_value=[{"uri": "docs://a", "name": "a", "description": ""}]
        )
        mock_client.list_resource_templates = AsyncMock(return_value=[])
        mock_client.read_resource = AsyncMock(
            return_value={"uri": "docs://a", "text": "doc A", "contents": []}
        )

        reviewer = Agent(role="Reviewer", goal="G", backstory="B")
        with patch("crewai.mcp.tool_resolver.MCPClient", return_value=mock_client):
            tools = MCPToolResolver(
                agent=reviewer, logger=reviewer._logger
            ).resolve([config])
        assert len(tools) == 2

    def test_async_resource_filter_blocks_discovery_list_and_read(self) -> None:
        """Async dynamic resource_filter predicates must be awaited (never fail open)."""
        from crewai.mcp.filters import ToolFilterContext, apply_mcp_filter

        async def _async_filter(
            ctx: ToolFilterContext, item: dict[str, Any]
        ) -> bool:
            uri = str(item.get("uri") or item.get("uriTemplate") or "")
            return ctx.agent.role == "Reviewer" and uri == "docs://public"

        async def _single_arg_async_filter(item: dict[str, Any]) -> bool:
            uri = str(item.get("uri") or item.get("uriTemplate") or "")
            return uri == "docs://public"

        assert apply_mcp_filter(_async_filter, {"uri": "docs://secret"}, None, "srv") is False
        assert apply_mcp_filter(_single_arg_async_filter, {"uri": "docs://secret"}, None, "srv") is False

        clients_created: list[Any] = []

        def _make_client(**_kwargs: Any) -> Any:
            client = AsyncMock()
            client.connected = False
            client.connect = AsyncMock()
            client.disconnect = AsyncMock()
            client.list_tools = AsyncMock(return_value=[])
            client.list_resources = AsyncMock(
                return_value=[
                    {"uri": "docs://public", "name": "public", "description": "Public"},
                    {"uri": "docs://secret", "name": "secret", "description": "Secret"},
                ]
            )
            client.list_resource_templates = AsyncMock(
                return_value=[
                    {
                        "uriTemplate": "docs://secret/{id}",
                        "name": "secret_tmpl",
                        "description": "",
                    },
                ]
            )
            client.read_resource = AsyncMock(
                return_value={
                    "uri": "docs://public",
                    "text": "public text",
                    "contents": [],
                }
            )
            clients_created.append(client)
            return client

        config = MCPServerStdio(
            command="python",
            args=["srv.py"],
            include_resources=True,
            resource_filter=create_dynamic_tool_filter(_async_filter),
        )
        reviewer = Agent(role="Reviewer", goal="G", backstory="B")
        with patch("crewai.mcp.tool_resolver.MCPClient", side_effect=_make_client):
            tools = MCPToolResolver(
                agent=reviewer, logger=reviewer._logger
            ).resolve([config])
            tool_map = {t.name: t for t in tools}
            read_tool = tool_map["python_srv.py_read_mcp_resource"]
            list_tool = tool_map["python_srv.py_list_mcp_resources"]

            assert "docs://public" in read_tool.description
            assert "docs://secret" not in read_tool.description

            listed = list_tool.run()
            assert "docs://public" in listed
            assert "docs://secret" not in listed

            denied = read_tool.run(uri="docs://secret")
            assert isinstance(denied, ToolFailure)
            assert denied.code == "resource_access_denied"
            assert len(clients_created) == 2

            allowed = read_tool.run(uri="docs://public")
            assert allowed == "public text"
            assert len(clients_created) == 3

        async def _deny_all(_ctx: ToolFilterContext, _item: dict[str, Any]) -> bool:
            return False

        deny_config = MCPServerStdio(
            command="python",
            args=["srv.py"],
            include_resources=True,
            resource_filter=create_dynamic_tool_filter(_deny_all),
        )
        with patch("crewai.mcp.tool_resolver.MCPClient", side_effect=_make_client):
            denied_tools = MCPToolResolver(
                agent=reviewer, logger=reviewer._logger
            ).resolve([deny_config])
        assert denied_tools == []


class _ScriptedLLM(BaseLLM):
    def __init__(self, *responses: Any) -> None:
        super().__init__(model="scripted")
        self.responses = list(responses)
        self.received: list[list[Any]] = []

    def supports_function_calling(self) -> bool:
        return True

    def call(
        self, messages: list[Any], tools: list[Any] | None = None, **kwargs: Any
    ) -> Any:
        self.received.append(list(messages))
        return self.responses.pop(0)

    async def acall(self, messages: list[Any], **kwargs: Any) -> Any:
        return self.call(messages, **kwargs)


def test_agent_crew_end_to_end_reads_mcp_resource_over_http() -> None:
    server = FastMCP("docs-srv", stateless_http=True, json_response=True)

    @server.resource("docs://policy")
    def policy_doc() -> str:
        return "Deploy freezes start Friday 17:00 UTC."

    app = server.streamable_http_app()
    uvicorn_cfg = uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error")
    uv_server = uvicorn.Server(uvicorn_cfg)
    thread = threading.Thread(target=uv_server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not uv_server.started:
        assert time.monotonic() < deadline
        time.sleep(0.05)
    port = uv_server.servers[0].sockets[0].getsockname()[1]
    url = f"http://127.0.0.1:{port}/mcp"

    try:
        server_prefix = MCPToolResolver._extract_server_name(url)
        read_tool_name = sanitize_tool_name(f"{server_prefix}_read_mcp_resource")
        llm = _ScriptedLLM(
            [
                {
                    "id": "call_read",
                    "type": "function",
                    "function": {
                        "name": read_tool_name,
                        "arguments": '{"uri": "docs://policy"}',
                    },
                }
            ],
            "Deploy freezes begin Friday 17:00 UTC.",
        )
        agent = Agent(
            role="Release Engineer",
            goal="Check policy",
            backstory="Concise",
            llm=llm,
            max_retry_limit=0,
            mcps=[MCPServerHTTP(url=url, include_resources=True)],
        )
        task = Task(
            description="Read the deploy policy from MCP resources.",
            expected_output="Freeze schedule",
            agent=agent,
        )
        result = Crew(agents=[agent], tasks=[task]).kickoff()

        assert "Friday 17:00 UTC" in result.raw
        tool_messages = [
            msg
            for turn in llm.received
            for msg in turn
            if isinstance(msg, dict) and msg.get("role") == "tool"
        ]
        assert any(
            "Deploy freezes start Friday 17:00 UTC." in str(m) for m in tool_messages
        )
    finally:
        uv_server.should_exit = True
        thread.join(timeout=10)


def test_mcp_imports_keep_mcp_sdk_lazy() -> None:
    """Importing resource filters/configs/content must not eagerly load mcp SDK."""
    code = (
        "import sys; "
        "import crewai.mcp, crewai.mcp.content, crewai.mcp.config, crewai.mcp.filters; "
        "assert 'mcp' not in sys.modules"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
