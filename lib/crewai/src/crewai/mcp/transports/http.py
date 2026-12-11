"""HTTP and Streamable HTTP transport for MCP servers."""

import asyncio
import contextlib
import logging
import sys
from typing import Any

import httpx
from typing_extensions import Self


if sys.version_info >= (3, 11):
    from builtins import BaseExceptionGroup
else:
    from exceptiongroup import BaseExceptionGroup

from crewai.mcp.exceptions import (
    error_for_status,
    find_http_status,
    find_transport_failure,
    raise_connection_failure,
)
from crewai.mcp.transports.base import BaseTransport, TransportType


logger = logging.getLogger(__name__)

CONNECT_TIMEOUT_SECONDS = 30.0


async def _enter_in_this_task(context: Any, timeout: float) -> Any:
    """Enter *context* in the calling task, giving up after *timeout* seconds.

    The SDK's context opens an anyio task group, which only the task that
    entered it may exit. Before Python 3.12 ``asyncio.wait_for`` awaits in a
    new task, so the group could never be closed and a failed connection's
    cause was lost.
    """
    if sys.version_info >= (3, 11):
        async with asyncio.timeout(timeout):
            return await context.__aenter__()

    task = asyncio.current_task()
    if task is None:
        raise RuntimeError("_enter_in_this_task must be awaited from a task")
    timed_out = False

    def expire() -> None:
        nonlocal timed_out
        timed_out = True
        task.cancel()

    handle = asyncio.get_running_loop().call_later(timeout, expire)
    try:
        return await context.__aenter__()
    except asyncio.CancelledError as e:
        if timed_out:
            raise asyncio.TimeoutError from e
        raise
    finally:
        handle.cancel()


class HTTPTransport(BaseTransport):
    """HTTP/Streamable HTTP transport for connecting to remote MCP servers.

    This transport connects to MCP servers over HTTP/HTTPS using the
    streamable HTTP client from the MCP SDK.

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
        self._transport_context: Any = None

    @property
    def transport_type(self) -> TransportType:
        """Return the transport type."""
        return TransportType.STREAMABLE_HTTP if self.streamable else TransportType.HTTP

    async def _close_transport_context(
        self,
        exc: BaseException | None = None,
    ) -> BaseException | None:
        """Exit the streamable-HTTP context if one is pending."""
        context, self._transport_context = self._transport_context, None
        self._clear_streams()

        if context is None:
            return None

        exc_type = type(exc) if exc is not None else None
        exc_tb = exc.__traceback__ if exc is not None else None

        try:
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.sleep(0.1)
            await context.__aexit__(exc_type, exc, exc_tb)
        except asyncio.CancelledError as cancel_exc:
            return cancel_exc
        except (Exception, BaseExceptionGroup) as teardown_exc:
            return teardown_exc
        return None

    def _raise_teardown_failure(self, error: BaseException) -> None:
        """Raise a typed error when teardown reveals why the connection failed."""
        if (status_code := find_http_status(error)) is not None:
            raise error_for_status(status_code) from error
        failure = find_transport_failure(error)
        if failure is not None and not isinstance(failure, asyncio.CancelledError):
            raise failure from error
        if isinstance(error, asyncio.CancelledError):
            logger.debug("MCP HTTP transport teardown was cancelled")
            raise error
        logger.debug("Ignoring MCP HTTP transport teardown error: %s", error)

    async def connect(self) -> Self:
        """Establish HTTP connection to MCP server.

        Returns:
            Self for method chaining.

        Raises:
            MCPConnectionError: If the server refused the connection with an HTTP status.
            ConnectionError: If connection fails for other reasons.
            ImportError: If MCP SDK not available.
        """
        if self._connected:
            return self

        try:
            from mcp.client.streamable_http import streamablehttp_client
        except ImportError as e:
            raise ImportError(
                "MCP library not available. Please install with: pip install 'crewai[mcp]'"
            ) from e

        self._transport_context = streamablehttp_client(
            self.url,
            headers=self.headers if self.headers else None,
            terminate_on_close=True,
            auth=self.auth,
        )

        try:
            read, write, _ = await _enter_in_this_task(
                self._transport_context, CONNECT_TIMEOUT_SECONDS
            )
        except asyncio.TimeoutError as e:
            teardown_error = await self._close_transport_context(e)
            if find_http_status(e, teardown_error) is not None:
                raise_connection_failure(
                    f"Failed to connect to MCP server: {e}", e, teardown_error
                )
            raise ConnectionError(
                f"Transport context entry timed out after {CONNECT_TIMEOUT_SECONDS:g} seconds. "
                "Server may be slow or unreachable."
            ) from e
        except asyncio.CancelledError as e:
            teardown_error = await self._close_transport_context(e)
            if find_http_status(e, teardown_error) is not None:
                raise_connection_failure(
                    f"Failed to connect to MCP server: {e}", e, teardown_error
                )
            if (failure := find_transport_failure(teardown_error)) is not None:
                raise failure from e
            raise
        except (Exception, BaseExceptionGroup) as e:
            teardown_error = await self._close_transport_context(e)
            raise_connection_failure(
                f"Failed to connect to MCP server: {e}", e, teardown_error
            )

        self._set_streams(read=read, write=write)
        return self

    async def disconnect(self) -> None:
        """Close HTTP connection.

        Raises:
            MCPConnectionError: If the server refused the connection. The
                refusal is reported here rather than to the coroutine that
                was waiting, because the underlying task group only raises it
                while unwinding.
        """
        if self._transport_context is None and not self._connected:
            return

        teardown_error = await self._close_transport_context()
        if teardown_error is not None:
            self._raise_teardown_failure(teardown_error)

    async def __aenter__(self) -> Self:
        """Async context manager entry."""
        return await self.connect()

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any,
    ) -> None:
        """Async context manager exit."""

        await self.disconnect()
