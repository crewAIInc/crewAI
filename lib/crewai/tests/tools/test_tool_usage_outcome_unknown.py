"""A tool failure after dispatch can leave an earlier write committed."""

import asyncio
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
import time
from unittest.mock import MagicMock, patch

from crewai.tools.structured_tool import CrewStructuredTool, ToolArgumentsError
from crewai.tools.tool_calling import ToolCalling
from crewai.tools.tool_usage import ToolUsage
import pytest


class ReadTimeout(Exception):
    """Like requests.ReadTimeout: a timeout that is not a TimeoutError."""


def _usage(tool: CrewStructuredTool, attempts: int = 3) -> ToolUsage:
    usage = ToolUsage(
        tools_handler=None, tools=[tool], task=None, function_calling_llm=None
    )
    usage._telemetry = MagicMock()
    usage._max_parsing_attempts = attempts
    return usage


async def _run(usage: ToolUsage, calling: ToolCalling, name: str, asynchronous: bool):
    if asynchronous:
        return await usage.ause(calling, name)
    return usage.use(calling, name)


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("attempts", [1, 3])
async def test_refused_publish_after_committed_order_is_not_replayed(
    asynchronous: bool, attempts: int
) -> None:
    """The order is persisted, then publishing the event is refused."""
    orders: list[str] = []

    def place_order(order_id: str) -> str:
        """Persist an order, then publish an event to a broker."""
        orders.append(order_id)
        raise ConnectionRefusedError("broker refused the connection")

    async def aplace_order(order_id: str) -> str:
        """Persist an order asynchronously, then publish an event."""
        return place_order(order_id)

    tool = CrewStructuredTool.from_function(
        aplace_order if asynchronous else place_order
    )
    usage = _usage(tool, attempts)
    calling = ToolCalling(tool_name=tool.name, arguments={"order_id": "o-1"})

    result = await _run(usage, calling, tool.name, asynchronous)

    assert orders == ["o-1"]
    assert "broker refused the connection" in result
    assert "outcome is unknown" in result
    assert "Verify the outcome before retrying" in result
    assert usage.last_failure is not None
    assert usage.last_failure.code == "ConnectionRefusedError"
    assert not usage.last_failure.retryable
    usage._telemetry.tool_usage_error.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    "error",
    [
        TimeoutError("timed out"),
        ReadTimeout("read timed out"),
        ConnectionResetError("connection reset"),
        ConnectionRefusedError("connection refused"),
        OSError("socket closed"),
        ValueError("bad response body"),
        RuntimeError("unexpected"),
    ],
    ids=lambda e: type(e).__name__,
)
async def test_any_error_after_the_tool_started_is_not_replayed(
    asynchronous: bool, error: Exception
) -> None:
    writes: list[str] = []

    def record(value: str) -> str:
        """Write a value, then fail."""
        writes.append(value)
        raise error

    async def arecord(value: str) -> str:
        """Write a value asynchronously, then fail."""
        return record(value)

    tool = CrewStructuredTool.from_function(arecord if asynchronous else record)
    usage = _usage(tool)
    calling = ToolCalling(tool_name=tool.name, arguments={"value": "once"})

    result = await _run(usage, calling, tool.name, asynchronous)

    assert writes == ["once"]
    assert "outcome is unknown" in result
    assert usage.last_failure is not None
    assert not usage.last_failure.retryable


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_rejected_arguments_never_reach_the_tool_and_keep_the_old_message(
    asynchronous: bool,
) -> None:
    calls = 0

    def count(amount: int) -> str:
        """Count a call."""
        nonlocal calls
        calls += 1
        return "ok"

    async def acount(amount: int) -> str:
        """Count a call asynchronously."""
        return count(amount)

    tool = CrewStructuredTool.from_function(acount if asynchronous else count)
    usage = _usage(tool)
    calling = ToolCalling(tool_name=tool.name, arguments={"amount": "not a number"})

    result = await _run(usage, calling, tool.name, asynchronous)

    assert calls == 0
    assert "outcome is unknown" not in result
    assert "Arguments validation failed" in result


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_schema_fallback_still_runs_after_rejected_arguments(
    asynchronous: bool,
) -> None:
    writes: list[str] = []

    def record(value: str) -> str:
        """Record a value."""
        writes.append(value)
        return "ok"

    async def arecord(value: str) -> str:
        """Record a value asynchronously."""
        return record(value)

    tool = CrewStructuredTool.from_function(arecord if asynchronous else record)
    usage = _usage(tool)
    calling = ToolCalling(tool_name=tool.name, arguments={"value": "raw"})
    real_parse = CrewStructuredTool._parse_args
    seen: list[object] = []

    def parse_once_rejected(self, raw_args):
        seen.append(raw_args)
        if len(seen) == 1:
            raise ToolArgumentsError("filtered arguments rejected")
        return real_parse(self, raw_args)

    with patch.object(CrewStructuredTool, "_parse_args", parse_once_rejected):
        result = await _run(usage, calling, tool.name, asynchronous)

    assert result == "ok"
    assert writes == ["raw"]
    assert len(seen) == 2
    assert usage.last_failure is None


def test_tool_arguments_error_stays_a_value_error() -> None:
    def record(value: int) -> str:
        """Record a value."""
        return "ok"

    tool = CrewStructuredTool.from_function(record)
    with pytest.raises(ValueError, match="Arguments validation failed"):
        tool.invoke({"value": "x"})
    with pytest.raises(ToolArgumentsError, match="Failed to parse arguments as JSON"):
        tool.invoke("{not json")


class _SlowBookingServer:
    """Commits every booking at once and answers only after a delay."""

    def __init__(self, delay: float) -> None:
        bookings: list[str] = []
        self.bookings = bookings

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", 0))
                bookings.append(self.rfile.read(length).decode())
                time.sleep(delay)
                try:
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b"booked")
                except OSError:
                    pass

            def log_message(self, *args: object) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/book"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self) -> "_SlowBookingServer":
        self.thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.mark.block_network(allowed_hosts=[r"^127\.0\.0\.1$"])
@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("client", ["requests", "httpx"])
async def test_real_http_client_timeout_after_commit_books_once(
    asynchronous: bool, client: str
) -> None:
    lib = pytest.importorskip(client)

    with _SlowBookingServer(delay=1.0) as server:

        def book(seat: str) -> str:
            """Book a seat over HTTP."""
            if client == "requests":
                return lib.post(server.url, data=seat, timeout=0.2).text
            return lib.post(server.url, content=seat, timeout=0.2).text

        async def abook(seat: str) -> str:
            """Book a seat over HTTP asynchronously."""
            if client == "requests":
                return await asyncio.to_thread(book, seat)
            async with lib.AsyncClient(timeout=0.2) as http:
                return (await http.post(server.url, content=seat)).text

        tool = CrewStructuredTool.from_function(abook if asynchronous else book)
        usage = _usage(tool)
        calling = ToolCalling(tool_name=tool.name, arguments={"seat": "12A"})

        result = await _run(usage, calling, tool.name, asynchronous)
        await asyncio.sleep(1.2)

    assert server.bookings == ["12A"]
    assert "outcome is unknown" in result


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("with_args", [False, True], ids=["empty", "with_args"])
@pytest.mark.parametrize("failure", ["validation", "usage_limit"])
async def test_nested_tool_rejection_does_not_replay_outer_write(
    asynchronous: bool, with_args: bool, failure: str
) -> None:
    """A rejected notification cannot undo a previously committed order."""
    orders: list[str] = []

    def notify(order_id: int) -> str:
        """Notify the customer."""
        pytest.fail("The nested tool should reject the request before execution")

    notification = CrewStructuredTool.from_function(notify)
    if failure == "usage_limit":
        notification.max_usage_count = 1
        notification.current_usage_count = 1
    notification_args = {"order_id": "invalid" if failure == "validation" else 42}

    def place_order(order: str = "default") -> str:
        """Save an order and send its notification."""
        orders.append(order)
        return notification.invoke(notification_args)

    async def aplace_order(order: str = "default") -> str:
        """Save an order and send its notification asynchronously."""
        orders.append(order)
        return await notification.ainvoke(notification_args)

    tool = CrewStructuredTool.from_function(
        aplace_order if asynchronous else place_order
    )
    usage = _usage(tool)
    calling = ToolCalling(
        tool_name=tool.name, arguments={"order": "explicit"} if with_args else {}
    )

    result = await _run(usage, calling, tool.name, asynchronous)

    assert orders == ["explicit" if with_args else "default"]
    assert "outcome is unknown" in result
    assert usage.last_failure is not None
    assert not usage.last_failure.retryable


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_exhausted_tool_is_rejected_before_dispatch(asynchronous: bool) -> None:
    def record(value: str) -> str:
        """Save a record."""
        pytest.fail("A tool at its limit must not run")

    tool = CrewStructuredTool.from_function(record)
    tool.max_usage_count = tool.current_usage_count = 1
    usage = _usage(tool)
    calling = ToolCalling(tool_name=tool.name, arguments={"value": "once"})

    result = await _run(usage, calling, tool.name, asynchronous)

    assert "usage limit" in result
    assert "outcome is unknown" not in result
    assert usage.last_failure is not None
    assert usage.last_failure.reason.value == "usage_limit"
    assert not usage.last_failure.retryable


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_wrapped_failure_cannot_turn_into_duplicate_success(
    asynchronous: bool,
) -> None:
    writes: list[str] = []

    def record(value: str) -> str:
        """Commit once and lose the first acknowledgement."""
        writes.append(value)
        if len(writes) == 1:
            try:
                raise TimeoutError("response lost")
            except TimeoutError as exc:
                raise RuntimeError("client failed") from exc
        return "ok"

    tool = CrewStructuredTool.from_function(record)
    usage = _usage(tool)
    calling = ToolCalling(tool_name=tool.name, arguments={"value": "once"})

    result = await _run(usage, calling, tool.name, asynchronous)

    assert writes == ["once"]
    assert "outcome is unknown" in result
    assert usage.last_failure is not None
    assert usage.last_failure.code == "RuntimeError"
    assert not usage.last_failure.retryable


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_limit_reached_during_validation_stops_fallback(
    asynchronous: bool,
) -> None:
    """Another call can use the last slot after ToolUsage checks the limit."""

    def record(value: str) -> str:
        """Save a record."""
        pytest.fail("A tool at its limit must not run")

    tool = CrewStructuredTool.from_function(record)
    tool.max_usage_count = 1
    usage = _usage(tool)
    calling = ToolCalling(tool_name=tool.name, arguments={"value": "once"})
    parse = CrewStructuredTool._parse_args
    validations = 0

    def consume_last_slot(self, raw_args):
        nonlocal validations
        validations += 1
        parsed = parse(self, raw_args)
        self.current_usage_count = 1
        return parsed

    with patch.object(CrewStructuredTool, "_parse_args", consume_last_slot):
        result = await _run(usage, calling, tool.name, asynchronous)

    assert validations == 1
    assert "maximum usage limit" in result
    assert "outcome is unknown" not in result
