"""What a session does with requests that can no longer be answered."""

import asyncio

import pytest

from crewai.mcp.exceptions import MCPConnectionError
from crewai.mcp.session import MCPSession
from crewai.mcp.transports.base import BaseTransport, TransportType
from crewai.mcp.types import JSONRPCMessage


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
