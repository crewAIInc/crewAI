"""Exceptions and error classification for MCP client connections.

A server that refuses a connection answers with an HTTP status. The status
reaches callers as an ``httpx.HTTPStatusError`` or, once classified, as an
``MCPConnectionError``, often wrapped by a retry or a thread boundary.
``find_http_status`` recovers it from the chain so callers can report it
instead of guessing.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from http import HTTPStatus
from typing import NoReturn


AUTH_STATUS_CODES = frozenset({401, 403})


def _status_phrase(status_code: int) -> str:
    """Render a status code with its reason phrase, e.g. ``401 Unauthorized``."""
    try:
        return f"{status_code} {HTTPStatus(status_code).phrase}"
    except ValueError:
        return str(status_code)


class MCPConnectionError(ConnectionError):
    """Raised when a connection to an MCP server cannot be established.

    Subclasses ``ConnectionError`` so that existing callers handling
    connection failures continue to work unchanged.
    """

    def __init__(self, message: str, status_code: int | None = None) -> None:
        """Create an MCPConnectionError.

        Args:
            message: Description of the failure.
            status_code: HTTP status the server responded with, when known.
        """
        super().__init__(message)
        self.status_code = status_code


class MCPToolCallOutcomeUnknownError(MCPConnectionError):
    """Raised when a ``tools/call`` was sent and no answer came back in time.

    A timeout on a request that has already left the client says nothing about
    whether the server ran the tool: the write may have landed and only the
    answer been lost. The call is therefore never sent again, because a second
    ``tools/call`` would run the tool a second time.

    Subclasses ``MCPConnectionError`` (itself a ``ConnectionError``) so callers
    that already handle a connection failure keep working unchanged, and so a
    transport error that became an unknown outcome is still catchable where the
    transport's own error was.
    """

    def __init__(
        self, tool_name: str, timeout: int | None = None, reason: str | None = None
    ) -> None:
        """Create an MCPToolCallOutcomeUnknownError.

        Args:
            tool_name: The tool the client called.
            timeout: Seconds the client waited for an answer, for a timeout.
            reason: What went wrong instead, for a failure that is not a
                timeout: a dropped connection or a gateway error after the
                request was written.
        """
        detail = reason or f"timed out after {timeout} seconds"
        super().__init__(
            f"MCP tool '{tool_name}' {detail}. The call "
            "was already sent, so the server may have run the tool; it was not "
            "sent again. Check the tool's effect before calling it again."
        )
        self.tool_name = tool_name


class MCPAuthenticationError(MCPConnectionError):
    """Raised when an MCP server rejects the request's credentials."""

    def __init__(self, status_code: int, detail: str | None = None) -> None:
        """Create an MCPAuthenticationError.

        Args:
            status_code: HTTP status the server responded with (401 or 403).
            detail: Optional underlying error text to append.
        """
        message = (
            f"MCP server refused the connection with HTTP {_status_phrase(status_code)}. "
            "This is an authentication failure - check the credentials sent in the "
            "server's headers."
        )
        if detail:
            message = f"{message} Server response: {detail}"
        super().__init__(message, status_code=status_code)


class MCPHTTPError(MCPConnectionError):
    """Raised when an MCP server refuses the connection with a non-auth status."""

    def __init__(self, status_code: int, detail: str | None = None) -> None:
        """Create an MCPHTTPError.

        Args:
            status_code: HTTP status the server responded with.
            detail: Optional underlying error text to append.
        """
        message = f"MCP server refused the connection with HTTP {_status_phrase(status_code)}."
        if detail:
            message = f"{message} Server response: {detail}"
        super().__init__(message, status_code=status_code)


def error_for_status(status_code: int, detail: str | None = None) -> MCPConnectionError:
    """Build the exception matching an HTTP status.

    Args:
        status_code: HTTP status the server responded with.
        detail: Optional underlying error text to append.

    Returns:
        An ``MCPAuthenticationError`` for 401/403, otherwise an ``MCPHTTPError``.
    """
    if status_code in AUTH_STATUS_CODES:
        return MCPAuthenticationError(status_code, detail)
    return MCPHTTPError(status_code, detail)


def error_type_for_status(status_code: int | None) -> str | None:
    """Map an HTTP status to the ``error_type`` reported on MCP events.

    Args:
        status_code: HTTP status the server responded with, when known.

    Returns:
        ``"authentication"`` for 401/403, ``"http_error"`` for any other
        status, or ``None`` when no status was observed.
    """
    if status_code is None:
        return None
    return "authentication" if status_code in AUTH_STATUS_CODES else "http_error"


def tool_execution_error_type(exc: BaseException) -> str:
    """Map an exception to ``MCPToolExecutionFailedEvent.error_type``.

    Args:
        exc: The exception raised while executing an MCP tool.

    Returns:
        One of ``"timeout"``, ``"authentication"``, ``"validation"``,
        ``"http_error"``, or ``"server_error"``.
    """
    if isinstance(exc, asyncio.TimeoutError):
        return "timeout"
    if isinstance(exc, ConnectionError) and (
        "timeout" in str(exc).lower() or "timed out" in str(exc).lower()
    ):
        return "timeout"
    if isinstance(exc, ValueError):
        return "validation"
    if isinstance(exc, MCPConnectionError) and exc.status_code is not None:
        return error_type_for_status(exc.status_code) or "server_error"
    status_code = find_http_status(exc)
    if status_code is not None:
        return error_type_for_status(status_code) or "server_error"
    error_str = str(exc).lower()
    if "authentication" in error_str or "unauthorized" in error_str:
        return "authentication"
    return "server_error"


def raise_connection_failure(message: str, *errors: BaseException | None) -> NoReturn:
    """Raise a typed MCP connection error when an HTTP status is known.

    Args:
        message: Fallback message when no HTTP status can be recovered.
        *errors: Exceptions observed while connecting or unwinding.

    Raises:
        MCPConnectionError: When an HTTP status was observed.
        ConnectionError: When no HTTP status was observed.
    """
    present = [error for error in errors if error is not None]
    if not present:
        raise ConnectionError(message)

    for error in present:
        if isinstance(error, MCPConnectionError):
            raise error

    primary = present[0]
    status_code = find_http_status(*present)
    if status_code is not None:
        raise error_for_status(status_code, detail=str(primary)) from primary
    raise ConnectionError(message) from primary


def _chain(exc: BaseException | None, seen: set[int]) -> Iterator[BaseException]:
    """Yield *exc* and every exception reachable through its cause and context.

    Args:
        exc: Exception to traverse, or None.
        seen: Ids already visited, guarding against reference cycles.

    Yields:
        Each reachable exception.
    """
    if exc is None or id(exc) in seen:
        return
    seen.add(id(exc))
    yield exc
    for linked in (exc.__cause__, exc.__context__):
        yield from _chain(linked, seen)


def find_http_status(*errors: BaseException | None) -> int | None:
    """Search exceptions for an HTTP status reported by an MCP server.

    Args:
        *errors: Exceptions to search, in order of preference.

    Returns:
        The first HTTP status found, or ``None`` if none of the exceptions
        were caused by an HTTP status.
    """
    import httpx

    seen: set[int] = set()
    for error in errors:
        for exc in _chain(error, seen):
            if isinstance(exc, MCPConnectionError) and exc.status_code is not None:
                return exc.status_code
            if isinstance(exc, httpx.HTTPStatusError):
                return exc.response.status_code
    return None
