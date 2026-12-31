"""Server-Sent Events (SSE) transport for MCP servers."""

import asyncio
import logging
from typing import Any

import httpx
from pydantic import ValidationError
from typing_extensions import Self

from crewai.mcp.exceptions import MCPConnectionError, error_for_status
from crewai.mcp.transports._event_stream import iter_events, stream_on_origin
from crewai.mcp.transports.base import BaseTransport, TransportType
from crewai.mcp.types import JSONRPCMessage


logger = logging.getLogger(__name__)

CONNECT_TIMEOUT_SECONDS = 30.0
STREAM_READ_TIMEOUT_SECONDS = 300.0


class SSETransport(BaseTransport):
    """SSE transport for connecting to remote MCP servers.

    The server keeps one event stream open for everything it sends, and names
    on it the endpoint the client posts its own messages to.

    Example:
        ```python
        transport = SSETransport(
            url="https://api.example.com/mcp/sse",
            headers={"Authorization": "Bearer ..."}
        )
        async with transport:
            # Use transport...
        ```
    """

    def __init__(
        self,
        url: str,
        headers: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize SSE transport.

        Args:
            url: Server URL (e.g., "https://api.example.com/mcp/sse").
            headers: Optional HTTP headers.
            **kwargs: Additional transport options.
        """
        super().__init__(**kwargs)
        self.url = url
        self.headers = headers or {}
        self._client: httpx.AsyncClient | None = None
        self._reader: asyncio.Task[None] | None = None
        self._endpoint: asyncio.Future[str] | None = None

    @property
    def transport_type(self) -> TransportType:
        """Return the transport type."""
        return TransportType.SSE

    async def connect(self) -> Self:
        """Open the event stream and wait for the server to name its endpoint.

        Returns:
            Self for method chaining.

        Raises:
            ConnectionError: If connection fails.
        """
        if self._connected:
            return self

        self._client = httpx.AsyncClient(
            headers=self.headers,
            timeout=httpx.Timeout(
                CONNECT_TIMEOUT_SECONDS, read=STREAM_READ_TIMEOUT_SECONDS
            ),
        )
        self._endpoint = asyncio.get_running_loop().create_future()
        self._open()
        self._reader = asyncio.create_task(self._read(self._client, self._endpoint))
        try:
            await asyncio.wait_for(self._endpoint, CONNECT_TIMEOUT_SECONDS)
        except asyncio.TimeoutError as e:
            await self.disconnect()
            raise ConnectionError(
                "Failed to connect to SSE MCP server: it did not name its "
                f"message endpoint within {CONNECT_TIMEOUT_SECONDS:g} seconds"
            ) from e
        except asyncio.CancelledError:
            await self.disconnect()
            raise
        except Exception as e:
            await self.disconnect()
            raise ConnectionError(f"Failed to connect to SSE MCP server: {e}") from e
        return self

    async def _read(
        self, client: httpx.AsyncClient, endpoint: asyncio.Future[str]
    ) -> None:
        ended_by: Exception = MCPConnectionError(
            "The MCP server closed its event stream."
        )
        try:
            async with stream_on_origin(
                client, "GET", self.url, headers={"accept": "text/event-stream"}
            ) as response:
                if not response.is_success:
                    raise error_for_status(response.status_code)
                async for event in iter_events(response):
                    if event.event == "endpoint":
                        base_url = response.url
                        target_url = base_url.join(event.data)
                        if (
                            target_url.scheme,
                            target_url.host,
                            target_url.port,
                        ) != (
                            base_url.scheme,
                            base_url.host,
                            base_url.port,
                        ) or (
                            target_url.userinfo
                            and target_url.userinfo != base_url.userinfo
                        ):
                            raise ValueError(
                                f"Endpoint origin does not match connection origin: {target_url}"
                            )
                        if not endpoint.done():
                            endpoint.set_result(str(target_url))
                    elif event.event == "message" and event.data:
                        try:
                            self._deliver(
                                JSONRPCMessage.model_validate_json(event.data)
                            )
                        except ValidationError as error:
                            logger.warning(
                                "Skipping a malformed MCP message: %s", error
                            )
        except Exception as error:
            ended_by = error
        # Whatever ended the stream is the reason to give whoever is waiting:
        # connect() for the endpoint, or a request for its answer.
        if endpoint.done():
            self._deliver(ended_by)
        else:
            endpoint.set_exception(ended_by)

    async def send(self, message: JSONRPCMessage) -> None:
        """Post a message to the endpoint the server named.

        Args:
            message: The message to send.

        Raises:
            MCPConnectionError: If the server refused the message.
            RuntimeError: If the transport is not connected.
        """
        if self._client is None or self._endpoint is None:
            raise RuntimeError("Transport not connected. Call connect() first.")
        async with stream_on_origin(
            self._client, "POST", self._endpoint.result(), json=message.to_wire()
        ) as response:
            if not response.is_success:
                raise error_for_status(response.status_code)
            await response.aread()

    async def disconnect(self) -> None:
        """Close SSE connection."""
        client, self._client = self._client, None
        reader, self._reader = self._reader, None
        if client is None:
            return
        self._close()
        if reader is not None:
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)
        await client.aclose()
