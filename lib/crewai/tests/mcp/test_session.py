"""What a session does with requests that can no longer be answered."""

import asyncio
import json

import pytest
from pydantic import SecretBytes, SecretStr

from crewai.mcp.exceptions import MCPConnectionError
from crewai.mcp.session import MCPSession
from crewai.mcp.transports.base import BaseTransport, TransportType
from crewai.mcp.types import JSONRPCMessage
from crewai.utilities.pydantic_schema_utils import create_model_from_schema


class SilentTransport(BaseTransport):
    """Accepts every message and never hears back, until told what went wrong."""

    def __init__(self) -> None:
        super().__init__()
        self.sent: list[JSONRPCMessage] = []

    @property
    def transport_type(self) -> TransportType:
        return TransportType.STDIO

    async def connect(self) -> "SilentTransport":
        self._open()
        return self

    async def disconnect(self) -> None:
        self._close()

    async def send(self, message: JSONRPCMessage) -> None:
        self.sent.append(message)

    def fail(self, error: Exception) -> None:
        self._deliver(error)

    def drop(self) -> None:
        """Lose the connection the way a custom transport would: by closing it."""
        self._close()


async def call_in_flight(session: MCPSession, transport: SilentTransport):
    call = asyncio.create_task(session.call_tool("slow"))
    while not transport.sent:
        await asyncio.sleep(0)
    return call


@pytest.mark.asyncio
async def test_closing_the_session_fails_the_call_in_flight_and_later_ones():
    async with SilentTransport() as transport:
        async with MCPSession(transport) as session:
            call = await call_in_flight(session, transport)

        with pytest.raises(MCPConnectionError, match="The MCP session is closed"):
            await call
        with pytest.raises(MCPConnectionError, match="The MCP session is closed"):
            await session.list_tools()


@pytest.mark.asyncio
async def test_a_connection_that_ends_fails_the_call_in_flight_and_later_ones():
    async with SilentTransport() as transport, MCPSession(transport) as session:
        call = await call_in_flight(session, transport)

        transport.fail(MCPConnectionError("the line went dead"))

        with pytest.raises(MCPConnectionError, match="the line went dead"):
            await call
        with pytest.raises(MCPConnectionError, match="the line went dead"):
            await session.list_tools()


@pytest.mark.asyncio
async def test_a_cancelled_call_leaves_the_session_usable():
    async with SilentTransport() as transport, MCPSession(transport) as session:
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(session.call_tool("slow"), timeout=0.05)

        listing = asyncio.create_task(session.list_tools())
        while len(transport.sent) < 2:
            await asyncio.sleep(0)
        transport._deliver(
            JSONRPCMessage(id=transport.sent[1].id, result={"tools": []})
        )

        assert await listing == []
        assert [m.id for m in transport.sent] == [0, 1]


@pytest.mark.asyncio
async def test_a_custom_transport_that_closes_fails_the_call_in_flight():
    async with SilentTransport() as transport, MCPSession(transport) as session:
        call = await call_in_flight(session, transport)
        transport.drop()

        with pytest.raises(MCPConnectionError, match="The MCP connection is closed"):
            await asyncio.wait_for(call, timeout=5)


@pytest.mark.asyncio
async def test_a_tool_call_sends_formatted_arguments_as_json():
    """Every string format crewAI turns into a Python type goes back as a string."""
    properties = {
        "at": {"type": "string", "format": "date-time"},
        "day": {"type": "string", "format": "date"},
        "clock": {"type": "string", "format": "time"},
        "span": {"type": "string", "format": "duration"},
        "link": {"type": "string", "format": "uri"},
        "booking": {"type": "string", "format": "uuid"},
        "host": {"type": "string", "format": "ipv4"},
        "net": {"type": "string", "format": "ipvanynetwork"},
        "days": {"type": "array", "items": {"type": "string", "format": "date"}},
        "maybe": {"type": ["string", "null"], "format": "date-time"},
        "nested": {
            "type": "object",
            "properties": {"at": {"type": "string", "format": "date-time"}},
        },
    }
    model = create_model_from_schema(
        {"title": "Args", "type": "object", "properties": properties}
    )
    arguments = model.model_validate(
        {
            "at": "2026-01-02T03:04:05Z",
            "day": "2026-01-02",
            "clock": "03:04:05",
            "span": "P1DT2H",
            "link": "https://example.com/a",
            "booking": "12345678-1234-5678-1234-567812345678",
            "host": "127.0.0.1",
            "net": "10.0.0.0/8",
            "days": ["2026-01-02", "2026-01-03"],
            "maybe": "2026-01-02T03:04:05+01:00",
            "nested": {"at": "2026-01-02T03:04:05Z"},
        }
    ).model_dump()

    async with SilentTransport() as transport, MCPSession(transport) as session:
        call = asyncio.create_task(session.call_tool("book", arguments))
        while not transport.sent:
            await asyncio.sleep(0)
        call.cancel()

    sent = json.loads(json.dumps(transport.sent[0].to_wire()))
    assert sent["params"]["arguments"] == {
        "at": "2026-01-02T03:04:05Z",
        "day": "2026-01-02",
        "clock": "03:04:05",
        "span": "P1DT2H",
        "link": "https://example.com/a",
        "booking": "12345678-1234-5678-1234-567812345678",
        "host": "127.0.0.1",
        "net": "10.0.0.0/8",
        "days": ["2026-01-02", "2026-01-03"],
        "maybe": "2026-01-02T03:04:05+01:00",
        "nested": {"at": "2026-01-02T03:04:05Z"},
    }


@pytest.mark.asyncio
async def test_a_tool_call_sends_secrets_inside_tuples_and_sets_unmasked():
    """Secrets are revealed in every container JSON writes as an array."""
    arguments = {
        "token": SecretStr("plain"),
        "raw": SecretBytes(b"bytes"),
        "pair": (SecretStr("a"), [SecretStr("b")]),
        "one": frozenset({SecretStr("c")}),
        "many": {SecretStr("d")},
    }

    async with SilentTransport() as transport, MCPSession(transport) as session:
        call = asyncio.create_task(session.call_tool("login", arguments))
        while not transport.sent:
            await asyncio.sleep(0)
        call.cancel()

    sent = json.loads(json.dumps(transport.sent[0].to_wire()))
    assert sent["params"]["arguments"] == {
        "token": "plain",
        "raw": "bytes",
        "pair": ["a", ["b"]],
        "one": ["c"],
        "many": ["d"],
    }
