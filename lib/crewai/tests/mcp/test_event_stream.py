"""Reading a server's event stream, and which redirects are followed."""

import httpx
import pytest

from crewai.mcp.transports._event_stream import (
    ServerSentEvent,
    iter_events,
    stream_on_origin,
)


async def events_in(*chunks: bytes) -> list[ServerSentEvent]:
    async def body():
        for chunk in chunks:
            yield chunk

    return [event async for event in iter_events(httpx.Response(200, content=body()))]


@pytest.mark.asyncio
@pytest.mark.parametrize("line_end", [b"\n", b"\r\n", b"\r"])
async def test_each_of_the_three_line_endings_ends_a_line(line_end):
    stream = line_end.join([b"event: message", b"data: one", b"", b"data: two", b"", b""])

    assert await events_in(stream) == [
        ServerSentEvent("message", "one", None, None),
        ServerSentEvent("message", "two", None, None),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "separator", ["\u2028", "\u2029", "\u0085", "\x0b", "\x0c", "\x1c", "\x1d", "\x1e"]
)
async def test_other_separators_are_part_of_the_data(separator):
    data = f"before{separator}after"

    assert await events_in(f"data: {data}\n\n".encode()) == [
        ServerSentEvent("message", data, None, None)
    ]


@pytest.mark.asyncio
async def test_an_event_is_the_same_however_the_network_cuts_it():
    stream = "id: 7\r\nretry: 250\r\nevent: note\r\ndata: caf\u00e9\r\n\r\n".encode()
    expected = [ServerSentEvent("note", "caf\u00e9", "7", 250)]

    # Every cut, including inside the two-byte "é" and between a CR and its LF.
    for cut in range(1, len(stream)):
        assert await events_in(stream[:cut], stream[cut:]) == expected
    assert await events_in(*(bytes([byte]) for byte in stream)) == expected


@pytest.mark.asyncio
async def test_an_event_ended_by_bare_carriage_returns_does_not_wait_for_more():
    seen = []

    async def body():
        yield b"data: answer\r\r"
        seen.append("the server now waits; the event must already be out")
        yield b"\ndata: later\n\n"

    events = []
    async for event in iter_events(httpx.Response(200, content=body())):
        events.append((event.data, list(seen)))

    assert events == [("answer", []), ("later", [seen[0]])]


@pytest.mark.asyncio
async def test_data_lines_of_one_event_are_joined_with_newlines():
    assert await events_in(b"data: first\ndata:second\ndata\n\n") == [
        ServerSentEvent("message", "first\nsecond\n", None, None)
    ]


@pytest.mark.asyncio
async def test_an_event_with_only_an_id_is_still_reported():
    assert await events_in(b"id: resume-here\n\n") == [
        ServerSentEvent("message", "", "resume-here", None)
    ]


@pytest.mark.asyncio
async def test_comments_and_fields_that_do_not_parse_are_ignored():
    stream = b": keep-alive\n\nretry: soon\nid: a\x00b\nunknown: x\ndata: kept\n\n"

    assert await events_in(stream) == [ServerSentEvent("message", "kept", None, None)]


@pytest.mark.asyncio
async def test_an_event_the_stream_ends_inside_is_dropped():
    assert await events_in(b"data: whole\n\ndata: cut off") == [
        ServerSentEvent("message", "whole", None, None)
    ]


def redirecting(location: str, seen: list[httpx.Request]) -> httpx.AsyncClient:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if len(seen) == 1:
            return httpx.Response(307, headers={"location": location})
        return httpx.Response(200, text="arrived")

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("start", "location"),
    [
        ("https://mcp.example.test/mcp", "/mcp/"),
        ("https://mcp.example.test/mcp", "https://mcp.example.test/v2/mcp"),
        ("http://mcp.example.test/mcp", "https://mcp.example.test/mcp"),
    ],
)
async def test_a_redirect_that_stays_with_the_server_is_followed(start, location):
    seen: list[httpx.Request] = []
    async with redirecting(location, seen) as client:
        async with stream_on_origin(
            client, "POST", start, json={"q": 1}, headers={"authorization": "Bearer t"}
        ) as response:
            assert response.status_code == 200

    assert [r.method for r in seen] == ["POST", "POST"]
    assert seen[1].content == b'{"q":1}'
    assert seen[1].headers["authorization"] == "Bearer t"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("start", "location"),
    [
        ("https://mcp.example.test/mcp", "https://evil.example.test/mcp"),
        ("https://mcp.example.test/mcp", "https://mcp.example.test:8443/mcp"),
        ("https://mcp.example.test/mcp", "http://mcp.example.test/mcp"),
        ("http://mcp.example.test:8080/mcp", "https://mcp.example.test:8443/mcp"),
        ("https://mcp.example.test/mcp", "https://user:pw@mcp.example.test/mcp"),
    ],
)
async def test_a_redirect_that_leaves_the_server_is_handed_back_unfollowed(
    start, location
):
    seen: list[httpx.Request] = []
    async with redirecting(location, seen) as client:
        async with stream_on_origin(client, "POST", start, json={}) as response:
            assert response.status_code == 307

    assert len(seen) == 1


@pytest.mark.asyncio
async def test_a_redirect_that_changes_the_method_is_handed_back_unfollowed():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(303, headers={"location": "/elsewhere"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        async with stream_on_origin(
            client, "POST", "https://mcp.example.test/mcp", json={}
        ) as response:
            assert response.status_code == 303

    assert len(seen) == 1


@pytest.mark.asyncio
async def test_a_redirect_loop_ends_at_the_clients_limit():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(307, headers={"location": "/mcp"})

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler), max_redirects=3
    ) as client:
        async with stream_on_origin(
            client, "POST", "https://mcp.example.test/mcp", json={}
        ) as response:
            assert response.status_code == 307

    assert len(seen) == 4


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "chunks",
    [
        (b"\xef\xbb\xbfdata: hello\n\n",),
        (b"\xef", b"\xbb", b"\xbfdata: hello\n\n"),
        (b"\xef\xbb\xbf", b"data: hello\n\n"),
    ],
)
async def test_a_leading_utf8_bom_is_ignored(chunks):
    assert await events_in(*chunks) == [
        ServerSentEvent("message", "hello", None, None)
    ]


@pytest.mark.asyncio
async def test_only_the_leading_bom_is_ignored():
    stream = b"\xef\xbb\xbfdata: one\n\ndata: \xef\xbb\xbftwo\n\n"

    assert await events_in(stream) == [
        ServerSentEvent("message", "one", None, None),
        ServerSentEvent("message", "\ufefftwo", None, None),
    ]


@pytest.mark.asyncio
async def test_retry_must_be_ascii_digits():
    stream = "retry: ١٢٣\ndata: ok\n\n".encode()

    assert await events_in(stream) == [ServerSentEvent("message", "ok", None, None)]
