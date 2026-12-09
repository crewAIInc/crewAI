"""Regression tests for MCP discovery pagination (issue #8216).

MCP servers may split ``prompts/list`` and ``tools/list`` across pages.
Discovery must follow every returned ``nextCursor`` instead of silently
returning only the first page.
"""

from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import mcp
import mcp.client.streamable_http
from crewai.mcp.client import MCPClient
from crewai.mcp.tool_resolver import MCPToolResolver
from crewai.mcp.transports.base import BaseTransport, TransportType


class MockTransport(BaseTransport):
    """Minimal transport stub so MCPClient can be built without a server."""

    @property
    def transport_type(self) -> TransportType:
        """Return the streamable-HTTP transport type."""
        return TransportType.STREAMABLE_HTTP

    async def connect(self) -> "MockTransport":
        """Mark the transport connected and return it."""
        self._connected = True
        return self

    async def disconnect(self) -> None:
        """Mark the transport disconnected."""
        self._connected = False

    async def __aenter__(self) -> "MockTransport":
        """Connect on entry."""
        return await self.connect()

    async def __aexit__(self, *args: object) -> None:
        """Disconnect on exit."""
        await self.disconnect()


def _paged_result(items, next_cursor):
    """Build a fake paged result with items and a next cursor."""
    return SimpleNamespace(items=items, nextCursor=next_cursor)


class PagedPromptSession:
    """Fake MCP session serving two prompts, one per page."""

    def __init__(self):
        """Record the cursors requested, starting empty."""
        self.cursors_seen: list = []

    async def list_prompts(self, cursor=None):
        """Serve the first page, then the second page, then end."""
        self.cursors_seen.append(cursor)
        if cursor is None:
            prompts = [SimpleNamespace(name="alpha", description="a", arguments=[])]
            return SimpleNamespace(prompts=prompts, nextCursor="cursor-p2")
        prompts = [SimpleNamespace(name="beta", description="b", arguments=[])]
        return SimpleNamespace(prompts=prompts, nextCursor=None)


@pytest.mark.asyncio
async def test_list_prompts_follows_all_pages():
    """Discovery follows the returned cursor and returns both pages."""
    client = MCPClient(MockTransport())
    session = PagedPromptSession()
    client._session = session

    prompts = await client._list_prompts_impl()

    assert session.cursors_seen == [None, "cursor-p2"]
    assert [p["name"] for p in prompts] == ["alpha", "beta"]


@pytest.mark.asyncio
async def test_list_prompts_empty_string_cursor_is_followed():
    """An empty-string nextCursor is a page token, not the end of pages."""
    client = MCPClient(MockTransport())

    async def two_pages(cursor=None):
        if cursor is None:
            prompts = [SimpleNamespace(name="alpha", description="a", arguments=[])]
            return SimpleNamespace(prompts=prompts, nextCursor="")
        prompts = [SimpleNamespace(name="beta", description="b", arguments=[])]
        return SimpleNamespace(prompts=prompts, nextCursor=None)

    seen: list = []

    async def recording(cursor=None):
        seen.append(cursor)
        return await two_pages(cursor)

    client._session = SimpleNamespace(list_prompts=recording)

    prompts = await client._list_prompts_impl()

    assert seen == [None, ""]
    assert [p["name"] for p in prompts] == ["alpha", "beta"]


@pytest.mark.asyncio
async def test_list_prompts_repeated_cursor_raises():
    """A server that keeps returning the same cursor fails immediately."""
    client = MCPClient(MockTransport())
    seen: list = []

    async def looping(cursor=None):
        seen.append(cursor)
        prompts = [SimpleNamespace(name="page", description="", arguments=[])]
        return SimpleNamespace(prompts=prompts, nextCursor="same-cursor")

    client._session = SimpleNamespace(list_prompts=looping)

    with pytest.raises(RuntimeError, match="unchanged pagination cursor"):
        await client._list_prompts_impl()

    assert seen == [None, "same-cursor"]


@pytest.mark.asyncio
async def test_list_prompts_repeated_empty_string_cursor_raises():
    """A server that keeps returning an empty-string cursor fails immediately."""
    client = MCPClient(MockTransport())
    seen: list = []

    async def looping(cursor=None):
        seen.append(cursor)
        prompts = [SimpleNamespace(name="page", description="", arguments=[])]
        return SimpleNamespace(prompts=prompts, nextCursor="")

    client._session = SimpleNamespace(list_prompts=looping)

    with pytest.raises(RuntimeError, match="unchanged pagination cursor"):
        await client._list_prompts_impl()

    assert seen == [None, ""]


@pytest.mark.asyncio
async def test_list_prompts_single_page_unaffected():
    """A single page with no cursor still returns its prompts."""
    client = MCPClient(MockTransport())

    async def one_page(cursor=None):
        prompts = [SimpleNamespace(name="only", description="", arguments=[])]
        return SimpleNamespace(prompts=prompts, nextCursor=None)

    client._session = SimpleNamespace(list_prompts=one_page)

    prompts = await client._list_prompts_impl()

    assert [p["name"] for p in prompts] == ["only"]


class PagedToolSession:
    """Fake MCP session serving two tools, one per page, for the
    streamable-HTTP discovery path."""

    def __init__(self):
        """Record the cursors requested, starting empty."""
        self.cursors_seen: list = []

    async def __aenter__(self):
        """Return the session on entry."""
        return self

    async def __aexit__(self, *exc):
        """Do not suppress exceptions on exit."""
        return False

    async def initialize(self):
        """Pretend the session initialized successfully."""
        return SimpleNamespace()

    async def list_tools(self, cursor=None):
        """Serve the first page, then the second page, then end."""
        self.cursors_seen.append(cursor)
        tool = SimpleNamespace(
            name="page_two_tool" if cursor else "page_one_tool",
            description="t",
            inputSchema={"type": "object", "properties": {}},
        )
        next_cursor = None if cursor else "cursor-2"
        return SimpleNamespace(tools=[tool], nextCursor=next_cursor)


class EmptyCursorToolSession(PagedToolSession):
    """First page ends with an empty-string cursor; the second page ends it."""

    async def list_tools(self, cursor=None):
        """Serve one tool per page, ending the second page with no cursor."""
        self.cursors_seen.append(cursor)
        tool = SimpleNamespace(
            name="page_two_tool" if cursor == "" else "page_one_tool",
            description="t",
            inputSchema={"type": "object", "properties": {}},
        )
        next_cursor = None if cursor == "" else ""
        return SimpleNamespace(tools=[tool], nextCursor=next_cursor)


class LoopingToolSession(PagedToolSession):
    """Every page returns the same cursor, so discovery must fail fast."""

    async def list_tools(self, cursor=None):
        """Serve one tool and always return the same next cursor."""
        self.cursors_seen.append(cursor)
        tool = SimpleNamespace(
            name="loop_tool",
            description="t",
            inputSchema={"type": "object", "properties": {}},
        )
        return SimpleNamespace(tools=[tool], nextCursor="same-cursor")


@asynccontextmanager
async def _fake_streamable_http(url):
    """Yield a fake streamable-HTTP connection triple."""
    yield (None, None, "fake-session-id")


@pytest.mark.asyncio
async def test_discover_mcp_tools_follows_all_pages():
    """Discovery follows the returned cursor and returns both pages' tools."""
    session = PagedToolSession()
    resolver = MCPToolResolver(agent=MagicMock(), logger=MagicMock())

    with (
        patch.object(mcp, "ClientSession", lambda *a, **k: session),
        patch.object(
            mcp.client.streamable_http, "streamablehttp_client", _fake_streamable_http
        ),
    ):
        schemas = await resolver._discover_mcp_tools("https://fake-host/mcp")

    assert session.cursors_seen == [None, "cursor-2"]
    assert sorted(schemas) == ["page_one_tool", "page_two_tool"]


@pytest.mark.asyncio
async def test_discover_mcp_tools_empty_string_cursor_is_followed():
    """An empty-string nextCursor is a page token, not the end of pages."""
    session = EmptyCursorToolSession()
    resolver = MCPToolResolver(agent=MagicMock(), logger=MagicMock())

    with (
        patch.object(mcp, "ClientSession", lambda *a, **k: session),
        patch.object(
            mcp.client.streamable_http, "streamablehttp_client", _fake_streamable_http
        ),
    ):
        schemas = await resolver._discover_mcp_tools("https://fake-host/mcp")

    assert session.cursors_seen == [None, ""]
    assert sorted(schemas) == ["page_one_tool", "page_two_tool"]


@pytest.mark.asyncio
async def test_discover_mcp_tools_repeated_cursor_raises():
    """A server that keeps returning the same cursor fails immediately."""
    session = LoopingToolSession()
    resolver = MCPToolResolver(agent=MagicMock(), logger=MagicMock())

    with (
        patch.object(mcp, "ClientSession", lambda *a, **k: session),
        patch.object(
            mcp.client.streamable_http, "streamablehttp_client", _fake_streamable_http
        ),
    ):
        with pytest.raises(RuntimeError, match="unchanged pagination cursor"):
            await resolver._discover_mcp_tools("https://fake-host/mcp")

    assert session.cursors_seen == [None, "same-cursor"]
