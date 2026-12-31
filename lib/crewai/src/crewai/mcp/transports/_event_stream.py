"""Reading a ``text/event-stream`` response, and where a redirect may lead."""

from __future__ import annotations

import codecs
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, NamedTuple

import httpx


class ServerSentEvent(NamedTuple):
    """One event of an event stream."""

    event: str
    data: str
    id: str | None
    retry: int | None


async def _lines(response: httpx.Response) -> AsyncIterator[str]:
    # Only CRLF, LF and CR end a line. httpx's aiter_lines() follows
    # str.splitlines(), which also cuts at U+2028 and friends, and those are
    # legal inside a JSON string.
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    pending = ""
    after_cr = False
    at_start = True
    async for chunk in response.aiter_bytes():
        text = decoder.decode(chunk)
        if not text:
            continue
        if at_start:
            # The WHATWG event-stream format ignores one leading BOM, even
            # when its bytes arrive split across chunks (the decoder holds
            # the partial sequence until it completes).
            at_start = False
            text = text.removeprefix("\ufeff")
            if not text:
                continue
        if after_cr and text.startswith("\n"):
            # The LF of a CRLF the network cut in two; the CR ended the line.
            text = text[1:]
        after_cr = text.endswith("\r")
        *lines, pending = (
            (pending + text).replace("\r\n", "\n").replace("\r", "\n").split("\n")
        )
        for line in lines:
            yield line


async def iter_events(response: httpx.Response) -> AsyncIterator[ServerSentEvent]:
    """Yield the events of an event-stream response.

    An event is yielded when it sets any field, so one carrying only an
    ``id`` (a server's resumption marker) is seen too.

    Args:
        response: A streaming response whose body is an event stream.

    Yields:
        Each event, in order.
    """
    event = ""
    data: list[str] = []
    event_id: str | None = None
    retry: int | None = None
    async for line in _lines(response):
        if not line:
            if event or data or event_id is not None or retry is not None:
                yield ServerSentEvent(
                    event or "message", "\n".join(data), event_id, retry
                )
            event, data, event_id, retry = "", [], None, None
            continue
        if line.startswith(":"):
            continue
        field, _, value = line.partition(":")
        value = value.removeprefix(" ")
        if field == "event":
            event = value
        elif field == "data":
            data.append(value)
        elif field == "id" and "\0" not in value:
            event_id = value
        elif field == "retry" and value.isascii() and value.isdecimal():
            retry = int(value)


def _stays_on_origin(sent: httpx.URL, target: httpx.URL) -> bool:
    if (sent.scheme, sent.host, sent.port) == (target.scheme, target.host, target.port):
        return True
    return (
        sent.host == target.host
        and (sent.scheme, sent.port) == ("http", None)
        and (target.scheme, target.port) == ("https", None)
    )


@asynccontextmanager
async def stream_on_origin(
    client: httpx.AsyncClient, method: str, url: str, **kwargs: Any
) -> AsyncIterator[httpx.Response]:
    """Open a streaming request, following a redirect only on the server's own origin.

    The headers, the ``httpx.Auth`` and the body of a request were configured
    for one server. A redirect is followed when it keeps the method and stays
    on that server's scheme, host and port (or is its https upgrade), such as
    a trailing-slash 307. Any other redirect response is returned as it is,
    for the caller to treat as the failure it is.

    Args:
        client: The client to send with.
        method: The HTTP method.
        url: The URL to request.
        **kwargs: Passed to ``httpx.AsyncClient.build_request``.

    Yields:
        The response, with its body not yet read.
    """
    request = client.build_request(method, url, **kwargs)
    followed = 0
    while True:
        response = await client.send(request, stream=True, follow_redirects=False)
        redirect = response.next_request
        if (
            redirect is None
            or followed == client.max_redirects
            or redirect.method != request.method
            or (redirect.url.userinfo and redirect.url.userinfo != request.url.userinfo)
            or not _stays_on_origin(request.url, redirect.url)
        ):
            break
        await response.aclose()
        request = redirect
        followed += 1
    try:
        yield response
    finally:
        await response.aclose()
