"""Base transport interface for MCP connections."""

from abc import ABC, abstractmethod
import asyncio
from enum import Enum
from types import TracebackType
from typing import Any

from typing_extensions import Self

from crewai.mcp.exceptions import MCPConnectionError
from crewai.mcp.types import JSONRPCMessage


class TransportType(str, Enum):
    """MCP transport types."""

    STDIO = "stdio"
    HTTP = "http"
    STREAMABLE_HTTP = "streamable-http"
    SSE = "sse"


class BaseTransport(ABC):
    """Base class for MCP transport implementations.

    A transport carries JSON-RPC messages to and from one MCP server:
    ``send`` delivers a message, and ``receive`` returns the next message the
    server sent. A subclass hands incoming messages to ``_deliver``.
    """

    def __init__(self, **kwargs: Any) -> None:
        """Initialize the transport.

        Args:
            **kwargs: Transport-specific configuration options.
        """
        self.protocol_version: str | None = None
        """The protocol version the session agreed with the server, once known."""
        self._incoming: asyncio.Queue[JSONRPCMessage | Exception] | None = None
        self._connected = False

    @property
    @abstractmethod
    def transport_type(self) -> TransportType:
        """Return the transport type."""
        ...

    @property
    def connected(self) -> bool:
        """Check if transport is connected."""
        return self._connected

    @abstractmethod
    async def connect(self) -> Self:
        """Establish connection to MCP server.

        Returns:
            Self for method chaining.

        Raises:
            ConnectionError: If connection fails.
        """
        ...

    @abstractmethod
    async def disconnect(self) -> None:
        """Close connection to MCP server."""
        ...

    @abstractmethod
    async def send(self, message: JSONRPCMessage) -> None:
        """Deliver a message to the server.

        A transport that learns here that a request cannot be answered raises
        instead of leaving the caller to wait.

        Args:
            message: The message to send.
        """
        ...

    async def receive(self) -> JSONRPCMessage:
        """Return the next message from the server.

        Returns:
            The next message.

        Raises:
            Exception: What ended the connection, once it has ended.
            RuntimeError: If the transport is not connected.
        """
        if self._incoming is None:
            raise RuntimeError("Transport not connected. Call connect() first.")
        item = await self._incoming.get()
        if isinstance(item, Exception):
            raise item
        return item

    def _deliver(self, item: JSONRPCMessage | Exception) -> None:
        """Queue a message from the server, or the error that ended the connection."""
        if self._incoming is not None:
            self._incoming.put_nowait(item)

    def _open(self) -> asyncio.Queue[JSONRPCMessage | Exception]:
        """Mark the transport connected, and return this connection's incoming queue."""
        self.protocol_version = None
        self._incoming = asyncio.Queue()
        self._connected = True
        return self._incoming

    def _close(self) -> None:
        """Mark the transport disconnected, ending a ``receive`` still waiting."""
        self._deliver(MCPConnectionError("The MCP connection is closed."))
        self._incoming = None
        self._connected = False

    async def __aenter__(self) -> Self:
        """Async context manager entry."""
        return await self.connect()

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Async context manager exit."""
        await self.disconnect()
