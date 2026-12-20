"""MCP servers for the tests to connect to, on this machine only.

``reference_app`` and ``REFERENCE_STDIO_COMMAND`` are the MCP SDK's own server,
so a test against them checks CrewAI's client against the implementation the
ecosystem treats as the reference. ``serve`` runs any ASGI app, which is how
the tests script a server that misbehaves.
"""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date, datetime
import json
import sys
import threading
import time
from typing import Any
from uuid import UUID

from pydantic import AnyUrl
import uvicorn


try:
    from mcp.server.fastmcp import Context, FastMCP as ReferenceServer, Image
    from mcp.server.fastmcp.exceptions import ToolError

    SDK_MAJOR = 1
except ModuleNotFoundError:
    # SDK 2.x renamed the server and moved the HTTP options onto the app builders.
    from mcp.server.mcpserver import Context, Image, MCPServer as ReferenceServer
    from mcp.server.mcpserver.exceptions import ToolError

    SDK_MAJOR = 2


# str.splitlines() ends a line at each of these; an event stream only ends one
# at CR, LF or CRLF, so they are ordinary characters inside a JSON string.
LINE_SEPARATORS = "one\u2028two\u2029three\u0085four\x0bfive\x0csix\x1cseven"
NON_ASCII = "caf\u00e9 \u65e5\u672c\u8a9e \U0001f600"
PNG = b"\x89PNG\r\n\x1a\n" + bytes(32)
BIG = "x" * 300_000


def reference_server(**options: Any) -> Any:
    server = ReferenceServer("reference", **options)

    @server.tool()
    def add(a: int, b: int) -> int:
        """Add two numbers."""
        return a + b

    @server.tool()
    def book(at: datetime, day: date, link: AnyUrl, booking: UUID) -> str:
        """Repeat the arguments, which the schema gives a string format."""
        return f"{at.isoformat()} {day} {link} {booking}"

    @server.tool()
    def fail() -> str:
        """Always fails."""
        # ToolError is the one exception whose text every SDK release passes on.
        raise ToolError("boom")

    @server.tool()
    async def chatty(ctx: Context, steps: int) -> str:
        """Send progress and log notifications before answering."""
        for step in range(steps):
            await ctx.report_progress(step, steps)
            await ctx.info(f"step {step}")
        return "done"

    @server.tool()
    def big() -> str:
        """Return more text than one pipe buffer or one network read holds."""
        return BIG

    @server.tool()
    def picture() -> Image:
        """Return an image block."""
        return Image(data=PNG, format="png")

    @server.tool()
    def non_ascii() -> str:
        """Return non-ASCII text."""
        return NON_ASCII

    @server.tool()
    def separators() -> str:
        """Return text holding Unicode line separators."""
        return LINE_SEPARATORS

    @server.prompt()
    def greet(name: str) -> str:
        """Greet someone."""
        return f"Say hello to {name}"

    return server


def reference_app(transport: str) -> Any:
    """Build the reference server as an ASGI app.

    Args:
        transport: ``"sse"``, ``"streamable-http"`` (answers as an event
            stream, keeps a session) or ``"streamable-http-json"`` (answers as
            plain JSON, keeps no session).
    """
    if transport == "sse":
        return reference_server().sse_app()
    if transport == "streamable-http":
        return reference_server().streamable_http_app()
    stateless = {"json_response": True, "stateless_http": True}
    if SDK_MAJOR == 1:
        return reference_server(**stateless).streamable_http_app()
    return reference_server().streamable_http_app(**stateless)


REFERENCE_STDIO_COMMAND = [sys.executable, __file__]


@contextmanager
def serve(app: Any) -> Iterator[str]:
    """Run an ASGI app on a free local port; yield its base URL."""
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < deadline, "the test server did not start"
        time.sleep(0.02)
    port = server.servers[0].sockets[0].getsockname()[1]
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        # Do not wait for event streams a test left open.
        server.force_exit = True
        thread.join(timeout=10)


@dataclass
class Request:
    method: str
    path: str
    headers: dict[str, str]
    json: Any


@dataclass
class Reply:
    """What a scripted server answers one request with.

    ``events`` makes the reply an event stream: each item is sent as its own
    chunk, and ``stay_open`` then holds the stream until the client leaves.
    """

    status: int = 200
    headers: dict[str, str] = field(default_factory=dict)
    body: bytes = b""
    events: list[str] | None = None
    stay_open: bool = False


def json_reply(payload: Any, **kwargs: Any) -> Reply:
    reply = Reply(body=json.dumps(payload).encode(), **kwargs)
    reply.headers.setdefault("content-type", "application/json")
    return reply


def result(request: Request, value: dict[str, Any]) -> dict[str, Any]:
    """The JSON-RPC answer to *request* carrying *value*."""
    return {"jsonrpc": "2.0", "id": request.json["id"], "result": value}


def event(data: Any = None, *, name: str = "message", **fields: Any) -> str:
    """Format one server-sent event; *fields* are ``id`` and ``retry``."""
    lines = [f"{key}: {value}" for key, value in fields.items()]
    if data is not None:
        payload = data if isinstance(data, str) else json.dumps(data)
        lines += [f"event: {name}", f"data: {payload}"]
    return "\n".join(lines) + "\n\n"


def minimal_mcp(request: Request) -> Reply:
    """A correct streamable-HTTP MCP server with one tool, answering in JSON."""
    if request.method == "DELETE":
        return Reply()
    if request.method != "POST":
        return Reply(status=405)
    call = request.json
    if "id" not in call or "method" not in call:
        return Reply(status=202)
    if call["method"] == "initialize":
        return json_reply(
            result(
                request,
                {
                    "protocolVersion": call["params"]["protocolVersion"],
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "scripted", "version": "1"},
                },
            ),
            headers={"mcp-session-id": "session-1"},
        )
    if call["method"] == "tools/list":
        tool = {"name": "echo", "description": "Echo.", "inputSchema": {"type": "object"}}
        return json_reply(result(request, {"tools": [tool]}))
    if call["method"] == "tools/call":
        text = json.dumps(call["params"].get("arguments"))
        return json_reply(result(request, {"content": [{"type": "text", "text": text}]}))
    error = {"code": -32601, "message": f"Method not found: {call['method']}"}
    return json_reply({"jsonrpc": "2.0", "id": call["id"], "error": error})


class ScriptedServer:
    """An ASGI app that answers each request with what ``respond`` returns."""

    def __init__(self, respond: Callable[[Request], Reply] = minimal_mcp) -> None:
        self.respond = respond
        self.requests: list[Request] = []

    def calls(self, method: str) -> list[Request]:
        """The JSON-RPC messages received so far whose method is *method*."""
        return [r for r in self.requests if r.json and r.json.get("method") == method]

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            # uvicorn reads this as "no lifespan support" and carries on.
            raise RuntimeError("this server only speaks HTTP")
        body = b""
        while True:
            message = await receive()
            body += message.get("body", b"")
            if not message.get("more_body"):
                break
        request = Request(
            scope["method"],
            scope["path"],
            {key.decode(): value.decode() for key, value in scope["headers"]},
            json.loads(body) if body else None,
        )
        self.requests.append(request)
        reply = self.respond(request)
        headers = dict(reply.headers)
        if reply.events is not None:
            headers.setdefault("content-type", "text/event-stream")
        await send(
            {
                "type": "http.response.start",
                "status": reply.status,
                "headers": [(k.encode(), v.encode()) for k, v in headers.items()],
            }
        )
        if reply.events is None:
            await send({"type": "http.response.body", "body": reply.body})
            return
        for chunk in reply.events:
            await send(
                {"type": "http.response.body", "body": chunk.encode(), "more_body": True}
            )
        if reply.stay_open:
            while (await receive())["type"] != "http.disconnect":
                pass
        await send({"type": "http.response.body", "body": b""})


if __name__ == "__main__":
    print("a log line on stderr is not protocol output", file=sys.stderr)
    reference_server().run(transport="stdio")
