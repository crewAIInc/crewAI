"""Tests for the arguments MCPClient sends to a tool."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from crewai.mcp.client import MCPClient
from crewai.mcp.transports.base import BaseTransport, TransportType


class MockTransport(BaseTransport):
    @property
    def transport_type(self) -> TransportType:
        return TransportType.STREAMABLE_HTTP

    async def connect(self) -> "MockTransport":
        self._connected = True
        return self

    async def disconnect(self) -> None:
        self._connected = False

    async def send(self, message: object) -> None:
        raise AssertionError("the test never reaches the server")


@pytest.mark.asyncio
async def test_call_tool_keeps_explicitly_empty_arguments() -> None:
    transport = MockTransport()
    transport._connected = True
    client = MCPClient(transport)
    client._initialized = True
    sent: dict[str, Any] = {}

    async def capture(tool_name: str, arguments: dict[str, Any]) -> Any:
        sent.update(arguments)
        return SimpleNamespace(content="ok", is_error=False)

    with patch.object(client, "_call_tool_impl", AsyncMock(side_effect=capture)):
        await client.call_tool_result(
            "set_labels",
            {
                "labels": [],
                "filters": {},
                "items": [{}, {"a": 1}],
                "nested": {"tags": []},
                "sources": [],
                "positions": [1, None, 2],
                "matrix": [[1, None], []],
                "dropped": None,
            },
        )

    # An empty list/dict is a value the caller chose (e.g. clear all
    # labels), not an omitted argument; only None is cleaned away.
    assert sent == {
        "labels": [],
        "filters": {},
        "items": [{}, {"a": 1}],
        "nested": {"tags": []},
        "sources": [],
        # A None inside a list holds a position; dropping it would
        # shift everything after it, same as dropping a {} item.
        "positions": [1, None, 2],
        "matrix": [[1, None], []],
    }
