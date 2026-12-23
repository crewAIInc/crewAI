"""HTTP and Streamable HTTP transport for MCP servers."""

import asyncio
from dataclasses import dataclass, field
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
RESUME_DELAY_SECONDS = 1.0
MAX_FAILED_RESUMES = 2


@dataclass
class _Exchange:
    """Where one request stands while its answer is read from event streams."""

    request_id: int | str
    answered: bool = False
    last_event_id: str | None = None
    resume_delay: float = RESUME_DELAY_SECONDS
    malformed: ValidationError | None = None
    seen_event_ids: set[str] = field(default_factory=set)


class HTTPTransport(BaseTransport):
    """HTTP/Streamable HTTP transport for connecting to remote MCP servers.

    Each message is posted to the server's one endpoint. The answer to a
    request comes back on that same exchange, as JSON or as an event stream.
    When the server answers 404 because it ended the session, the transport
    starts a new session and sends the message once more.

    Example:
        ```python
        transport = HTTPTransport(
            url="https://api.example.com/mcp",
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
        streamable: bool = True,
        auth: httpx.Auth | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize HTTP transport.

        Args:
            url: Server URL (e.g., "https://api.example.com/mcp").
            headers: Optional HTTP headers.
            streamable: Whether to use streamable HTTP (default: True).
            auth: Optional httpx.Auth run on every HTTP request.
            **kwargs: Additional transport options.
        """
        super().__init__(**kwargs)
        self.url = url
        self.headers = headers or {}
        self.streamable = streamable
        self.auth = auth
        self._client: httpx.AsyncClient | None = None
        self._session_id: str | None = None
        self._initialize: JSONRPCMessage | None = None
        self._restarting: asyncio.Lock | None = None

    @property
    def transport_type(self) -> TransportType:
        """Return the transport type."""
        return TransportType.STREAMABLE_HTTP if self.streamable else TransportType.HTTP

    async def connect(self) -> Self:
        """Prepare the HTTP client. The server is first contacted by ``send``.

        Returns:
            Self for method chaining.
        """
        if self._connected:
            return self
        self._client = httpx.AsyncClient(
            headers=self.headers,
            auth=self.auth,
            timeout=httpx.Timeout(
                CONNECT_TIMEOUT_SECONDS, read=STREAM_READ_TIMEOUT_SECONDS
            ),
        )
        self._session_id = None
        self._initialize = None
        self._restarting = asyncio.Lock()
        self._open()
        return self

    async def disconnect(self) -> None:
        """End the server's session, if it opened one, and close the HTTP client."""
        client, self._client = self._client, None
        if client is None:
            return
        self._close()
        try:
            if self._session_id is not None:
                await client.delete(self.url, headers=self._request_headers())
        except httpx.HTTPError as error:
            # Ending the session is a courtesy; the server expires it anyway.
            logger.debug("Could not end the MCP session: %s", error)
        finally:
            await client.aclose()

    def _request_headers(self) -> dict[str, str]:
        headers = {"accept": "application/json, text/event-stream"}
        if self._session_id is not None:
            headers["mcp-session-id"] = self._session_id
        if self.protocol_version is not None:
            headers["mcp-protocol-version"] = self.protocol_version
        return headers

    async def send(self, message: JSONRPCMessage) -> None:
        """Post a message and, for a request, read the exchange until its answer.

        Args:
            message: The message to send.

        Raises:
            MCPConnectionError: If the server refused the message, or ended
                the exchange without answering the request.
            RuntimeError: If the transport is not connected.
        """
        if self._client is None:
            raise RuntimeError("Transport not connected. Call connect() first.")
        session_id = self._session_id
        if await self._post(message):
            return
        # The server ended the session without reading the message; the
        # protocol has the client start a new session and send it again.
        if self._initialize is None or message.method in (None, "initialize"):
            raise error_for_status(404)
        await self._start_new_session(session_id, self._initialize)
        if not await self._post(message):
            raise error_for_status(404)

    async def _start_new_session(
        self, expired: str | None, initialize: JSONRPCMessage
    ) -> None:
        if self._restarting is None:
            raise RuntimeError("Transport not connected. Call connect() first.")
        async with self._restarting:
            if self._session_id != expired:
                # A request that met the same 404 has already started one.
                return
            self._session_id = None
            # Its answer reaches the session under an id nothing waits on.
            await self._post(initialize)
            initialized = JSONRPCMessage(method="notifications/initialized")
            if not await self._post(initialized):
                raise error_for_status(404)

    async def _post(self, message: JSONRPCMessage) -> bool:
        """Post a message and read the exchange until the answer to a request.

        Returns:
            False when the server refused the message with 404 because the
            session it names has ended; True once the message is delivered.
        """
        if self._client is None:
            raise RuntimeError("Transport not connected. Call connect() first.")
        request_id = message.id if message.method is not None else None
        headers = self._request_headers()

        async with stream_on_origin(
            self._client,
            "POST",
            self.url,
            json=message.to_wire(),
            headers=headers,
        ) as response:
            if response.status_code == 404 and "mcp-session-id" in headers:
                return False
            if not response.is_success:
                # Not raise_for_status(): its message carries the URL, which
                # can hold credentials and ends up in logs and model context.
                raise error_for_status(response.status_code)
            if message.method == "initialize":
                self._session_id = response.headers.get("mcp-session-id")
                self._initialize = message
            if request_id is None or response.status_code == 202:
                await response.aread()
                return True
            content_type = response.headers.get("content-type", "")
            media_type = content_type.partition(";")[0].strip().lower()
            if media_type == "application/json":
                try:
                    answer = JSONRPCMessage.model_validate_json(await response.aread())
                except ValidationError as error:
                    raise MCPConnectionError(
                        "The MCP server answered with JSON that is not a JSON-RPC message."
                    ) from error
                self._deliver(answer)
                return True
            if media_type != "text/event-stream":
                raise MCPConnectionError(
                    f"The MCP server answered with content type {content_type!r}, "
                    "which is neither JSON nor an event stream."
                )
            exchange = _Exchange(request_id)
            await self._read_events(response, exchange)

        # A server may close the stream and expect the client to come back for
        # the answer with the id of the last event it saw.
        failed = 0
        refused: int | None = None
        while not exchange.answered:
            if exchange.last_event_id is None or failed == MAX_FAILED_RESUMES:
                if refused is not None:
                    raise error_for_status(refused)
                detail = (
                    " A message on it was not valid JSON-RPC."
                    if exchange.malformed
                    else ""
                )
                raise MCPConnectionError(
                    f"The MCP server closed the response stream before answering.{detail}"
                ) from exchange.malformed
            await asyncio.sleep(exchange.resume_delay)
            try:
                async with stream_on_origin(
                    self._client,
                    "GET",
                    self.url,
                    headers={
                        **self._request_headers(),
                        "accept": "text/event-stream",
                        "last-event-id": exchange.last_event_id,
                    },
                ) as response:
                    if not response.is_success:
                        refused = response.status_code
                        failed += 1
                        continue
                    media_type = (
                        response.headers.get("content-type", "")
                        .partition(";")[0]
                        .strip()
                        .lower()
                    )
                    if media_type != "text/event-stream":
                        failed, refused = failed + 1, None
                        continue
                    if await self._read_events(response, exchange):
                        failed, refused = 0, None
                    else:
                        failed, refused = failed + 1, None
            except httpx.TransportError as error:
                logger.debug("Could not resume the MCP response stream: %s", error)
                failed, refused = failed + 1, None
        return True

    async def _read_events(self, response: httpx.Response, exchange: _Exchange) -> bool:
        """Deliver a stream's messages until it ends or carries the answer.

        Returns whether a valid JSON-RPC message was delivered, so a resumed
        stream that only carries keepalives, malformed frames, or replays
        does not reset the failed-resume count.
        """
        progressed = False
        try:
            async for event in iter_events(response):
                if event.id is not None:
                    if event.id:
                        if event.id in exchange.seen_event_ids:
                            continue
                        exchange.seen_event_ids.add(event.id)
                        exchange.last_event_id = event.id
                    else:
                        exchange.last_event_id = None
                if event.retry is not None:
                    exchange.resume_delay = event.retry / 1000
                if event.event != "message" or not event.data:
                    continue
                try:
                    incoming = JSONRPCMessage.model_validate_json(event.data)
                except ValidationError as error:
                    logger.warning("Skipping a malformed MCP message: %s", error)
                    exchange.malformed = error
                    continue
                self._deliver(incoming)
                progressed = True
                if incoming.method is None and incoming.id == exchange.request_id:
                    exchange.answered = True
                    return True
        except httpx.TransportError as error:
            logger.debug("The MCP response stream broke: %s", error)
        return progressed
