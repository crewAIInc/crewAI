"""Tests for SSE transport authentication support."""

from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from crewai.mcp.config import MCPServerSSE
from crewai.mcp.tool_resolver import MCPToolResolver
from crewai.mcp.transports.sse import SSETransport


def _connected_sdk_context() -> MagicMock:
    """Build a stand-in for the async context manager returned by ``sse_client``."""
    context = MagicMock()
    context.__aenter__ = AsyncMock(return_value=(MagicMock(), MagicMock()))
    context.__aexit__ = AsyncMock(return_value=None)
    return context


@pytest.mark.asyncio
async def test_sse_transport_forwards_auth_to_the_sdk():
    auth = httpx.BasicAuth("user", "pass")
    transport = SSETransport(
        url="https://mcp.example.com/sse",
        headers={"X-Team": "a"},
        auth=auth,
    )

    with patch(
        "mcp.client.sse.sse_client", return_value=_connected_sdk_context()
    ) as mock_sse_client:
        await transport.connect()

    assert mock_sse_client.call_args.kwargs["auth"] is auth


@pytest.mark.asyncio
async def test_sse_transport_forwards_no_auth_as_none():
    transport = SSETransport(url="https://mcp.example.com/sse")

    with patch(
        "mcp.client.sse.sse_client", return_value=_connected_sdk_context()
    ) as mock_sse_client:
        await transport.connect()

    assert mock_sse_client.call_args.kwargs["auth"] is None


def test_sse_config_accepts_auth_and_keeps_it_out_of_dumps_and_reprs():
    auth = httpx.BasicAuth("user", "s3cret")
    config = MCPServerSSE(
        url="https://mcp.example.com/sse",
        headers={"X-Team": "a"},
        auth=auth,
    )

    assert config.auth is auth
    assert "auth" not in config.model_dump()
    assert "s3cret" not in config.model_dump_json()
    assert "BasicAuth" not in repr(config)


def test_create_transport_forwards_the_sse_auth():
    auth = httpx.BasicAuth("user", "pass")
    config = MCPServerSSE(url="https://mcp.example.com/sse", auth=auth)

    transport, _ = MCPToolResolver._create_transport(config)

    assert isinstance(transport, SSETransport)
    assert transport.auth is auth
