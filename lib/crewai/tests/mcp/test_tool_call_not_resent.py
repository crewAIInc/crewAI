"""A ``tools/call`` that was sent is never sent again (issue #8932).

A timeout or a transport error on a request that already left the client says
nothing about whether the server ran the tool. The client reports an unknown
outcome and leaves the decision to the caller, while the failures that happen
before the request is sent (connect, initialize, tool discovery) still retry.
"""

import asyncio
from typing import Any

import httpx
import pytest

from crewai.mcp.client import MCPClient, _is_post_send_failure
from crewai.mcp.exceptions import (
    MCPConnectionError,
    MCPHTTPError,
    MCPToolCallOutcomeUnknownError,
)
from crewai.mcp.transports.http import HTTPTransport
from crewai.tools import mcp_tool_wrapper as wrapper_module
from crewai.tools.mcp_native_tool import MCPNativeTool
from crewai.tools.mcp_tool_wrapper import MCPToolWrapper
from crewai.tools.tool_failure import ToolFailure, ToolFailureReason
from crewai.mcp.types import Tool
from tests.mcp.servers import (
    Reply,
    event,
    Request,
    ScriptedServer,
    minimal_mcp,
    serve,
)


pytestmark = pytest.mark.block_network(allowed_hosts=[r"^127\.0\.0\.1$"])


def _server_that_never_answers_the_call() -> ScriptedServer:
    """Answer everything except ``tools/call``, whose reply never arrives."""

    def respond(request: Request) -> Reply:
        if request.json and request.json.get("method") == "tools/call":
            # An event stream that stays open and sends nothing: the request
            # reached the server and the client waits for an answer that never
            # comes.
            return Reply(events=[], stay_open=True)
        return minimal_mcp(request)

    return ScriptedServer(respond)


def _server_that_refuses_initialize_twice() -> ScriptedServer:
    """Refuse the first two ``initialize`` requests, then behave normally."""
    refusals = {"left": 2}

    def respond(request: Request) -> Reply:
        if request.json and request.json.get("method") == "initialize":
            if refusals["left"]:
                refusals["left"] -= 1
                return Reply(status=503, body=b"busy")
        return minimal_mcp(request)

    return ScriptedServer(respond)




def test_client_does_not_resend_a_tool_call_whose_answer_never_came():
    server = _server_that_never_answers_the_call()

    async def call(url: str) -> MCPToolCallOutcomeUnknownError:
        async with MCPClient(
            HTTPTransport(url=f"{url}/mcp"), execution_timeout=1
        ) as client:
            with pytest.raises(MCPToolCallOutcomeUnknownError) as raised:
                await client.call_tool_result("send_email", {"to": "a@example.com"})
            return raised.value

    with serve(server) as url:
        error = asyncio.run(call(url))

    assert len(server.calls("tools/call")) == 1
    assert "may have run the tool" in str(error)
    assert error.tool_name == "send_email"


def test_tool_wrapper_does_not_resend_a_tool_call_whose_answer_never_came():
    server = _server_that_never_answers_the_call()

    with (
        serve(server) as url,
        # The wrapper reads the timeout when it calls, so a short one keeps the
        # test quick without changing the code under test.
        pytest.MonkeyPatch.context() as patch,
    ):
        patch.setattr(wrapper_module, "MCP_TOOL_EXECUTION_TIMEOUT", 1)
        tool = MCPToolWrapper(
            mcp_server_params={"url": f"{url}/mcp"},
            tool_name="send_email",
            tool_schema={"description": "send an email"},
            server_name="mail",
        )
        answer = tool.run(to="a@example.com")

    assert len(server.calls("tools/call")) == 1
    assert "was sent but its outcome is unknown" in answer
    assert "not sent again" in answer


def test_tool_wrapper_still_retries_a_connection_that_never_opened():
    """The fix must not remove the retries that are safe: nothing was sent."""
    server = _server_that_refuses_initialize_twice()

    with serve(server) as url:
        tool = MCPToolWrapper(
            mcp_server_params={"url": f"{url}/mcp"},
            tool_name="echo",
            tool_schema={"description": "echo"},
            server_name="demo",
        )
        answer = tool.run(text="hello")

    assert len(server.calls("initialize")) == 3
    assert len(server.calls("tools/call")) == 1
    assert "hello" in answer


def test_client_still_retries_tool_discovery():
    """Discovery is a read: a retry cannot repeat a side effect."""
    server = _server_that_never_answers_the_call()
    attempts = {"n": 0}

    async def flaky_list_tools() -> list[Tool]:
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise RuntimeError("the server dropped the connection")
        return [Tool(name="echo", inputSchema={})]

    async def list_tools(url: str) -> list[str]:
        async with MCPClient(HTTPTransport(url=f"{url}/mcp")) as client:
            client.session.list_tools = flaky_list_tools
            tools = await client.list_tools()
            return [tool["name"] for tool in tools]

    with serve(server) as url:
        names = asyncio.run(list_tools(url))

    assert attempts["n"] == 3
    assert names == ["echo"]


def test_client_retries_a_connection_that_never_opened():
    """A connection that failed before any send is still retried.

    The native client path used to get its retries from ``_retry_operation``.
    Bounding ``tools/call`` to one attempt must not take away the attempts that
    are safe: opening the session sends nothing the server acts on.
    """
    server = _server_that_refuses_initialize_twice()

    async def call(url: str) -> str:
        client = MCPClient(HTTPTransport(url=f"{url}/mcp"), max_retries=3)
        try:
            result = await client.call_tool_result("echo", {"text": "hello"})
        finally:
            await client.disconnect()
        return result.content

    with serve(server) as url:
        answer = asyncio.run(call(url))

    assert len(server.calls("initialize")) == 3
    assert len(server.calls("tools/call")) == 1
    assert "hello" in answer


def test_retry_operation_rejects_a_nonpositive_attempt_count():
    """``attempts`` bounds the sends, so zero or negative is an error."""

    async def call() -> None:
        client = MCPClient(HTTPTransport(url="http://127.0.0.1:1/mcp"))

        for attempts in (0, -1):
            with pytest.raises(ValueError, match="attempts must be at least 1"):
                await client._retry_operation(
                    lambda: asyncio.sleep(0), attempts=attempts
                )

    asyncio.run(call())


def test_native_tool_reports_an_unknown_outcome_as_a_tool_failure():
    """ToolUsage retries on an exception; a ToolFailure stops the resend."""
    calls = {"n": 0}

    class _Client:
        async def connect(self) -> None:
            return None

        async def disconnect(self) -> None:
            return None

        async def call_tool_result(self, tool_name: str, arguments: dict) -> Any:
            calls["n"] += 1
            raise MCPToolCallOutcomeUnknownError(tool_name, 30)

    tool = MCPNativeTool(
        client_factory=_Client,
        tool_name="send_email",
        tool_schema={"description": "send an email"},
        server_name="mail",
    )

    result = tool.run(to="a@example.com")

    assert calls["n"] == 1
    assert isinstance(result, ToolFailure)
    assert result.reason is ToolFailureReason.OUTCOME_UNKNOWN
    assert "may have run the tool" in result.message


def _server_that_fails_the_call_with(status: int) -> ScriptedServer:
    """Accept the call, then answer it with an HTTP status instead of a result."""

    def respond(request: Request) -> Reply:
        if request.json and request.json.get("method") == "tools/call":
            return Reply(status=status, body=b"upstream error")
        return minimal_mcp(request)

    return ScriptedServer(respond)


@pytest.mark.parametrize("status", [500, 502, 504])
def test_client_reports_a_gateway_error_after_the_send_as_unknown(status):
    """A 5xx on a written ``tools/call`` may still have run the tool."""
    server = _server_that_fails_the_call_with(status)

    async def call(url: str) -> MCPToolCallOutcomeUnknownError:
        client = MCPClient(HTTPTransport(url=f"{url}/mcp"), execution_timeout=5)
        try:
            with pytest.raises(MCPToolCallOutcomeUnknownError) as raised:
                await client.call_tool_result("refund", {"amount": 10})
        finally:
            await client.disconnect()
        return raised.value

    with serve(server) as url:
        error = asyncio.run(call(url))

    assert len(server.calls("tools/call")) == 1
    assert "may have run the tool" in str(error)
    assert "failed after the request was sent" in str(error)


def test_client_leaves_a_rejected_request_a_plain_failure():
    """A 4xx means the server ran nothing, so it is not an unknown outcome."""
    server = _server_that_fails_the_call_with(404)

    async def call(url: str) -> BaseException:
        client = MCPClient(HTTPTransport(url=f"{url}/mcp"), execution_timeout=5)
        try:
            with pytest.raises(Exception) as raised:
                await client.call_tool_result("refund", {"amount": 10})
        finally:
            await client.disconnect()
        return raised.value

    with serve(server) as url:
        error = asyncio.run(call(url))

    # Not an unknown outcome: the server answered that it would not serve the
    # request. (The transport itself may re-open a session on a 404.)
    assert not isinstance(error, MCPToolCallOutcomeUnknownError)


def test_native_tool_reports_a_gateway_error_as_a_tool_failure():
    """The ReAct path must not resend a call the gateway already accepted."""
    server = _server_that_fails_the_call_with(502)

    with serve(server) as url:
        tool = MCPNativeTool(
            client_factory=lambda: MCPClient(
                HTTPTransport(url=f"{url}/mcp"), execution_timeout=5
            ),
            tool_name="refund",
            tool_schema={"description": "refund an order"},
            server_name="pay",
        )
        result = tool.run(amount=10)

    assert isinstance(result, ToolFailure)
    assert result.reason is ToolFailureReason.OUTCOME_UNKNOWN
    assert len(server.calls("tools/call")) == 1


def _server_that_drops_the_connection_mid_reply() -> ScriptedServer:
    """Take the call, send a keepalive, then die with the answer unwritten."""

    def respond(request: Request) -> Reply:
        if request.json and request.json.get("method") == "tools/call":
            return Reply(events=[": keepalive\n\n"], abort=True)
        return minimal_mcp(request)

    return ScriptedServer(respond)


def test_client_reports_a_dropped_stream_after_the_send_as_unknown():
    """The server took the call and the stream died before it answered."""
    server = _server_that_drops_the_connection_mid_reply()

    async def call(url: str) -> MCPToolCallOutcomeUnknownError:
        client = MCPClient(HTTPTransport(url=f"{url}/mcp"), execution_timeout=5)
        try:
            with pytest.raises(MCPToolCallOutcomeUnknownError) as raised:
                await client.call_tool_result("refund", {"amount": 10})
        finally:
            await client.disconnect()
        return raised.value

    with serve(server) as url:
        error = asyncio.run(call(url))

    assert len(server.calls("tools/call")) == 1
    assert error.tool_name == "refund"


def test_native_tool_reports_a_dropped_stream_as_a_tool_failure():
    """The ReAct path must not resend a call whose answer was cut off."""
    server = _server_that_drops_the_connection_mid_reply()

    with serve(server) as url:
        tool = MCPNativeTool(
            client_factory=lambda: MCPClient(
                HTTPTransport(url=f"{url}/mcp"), execution_timeout=5
            ),
            tool_name="refund",
            tool_schema={"description": "refund an order"},
            server_name="pay",
        )
        result = tool.run(amount=10)

    assert isinstance(result, ToolFailure)
    assert result.reason is ToolFailureReason.OUTCOME_UNKNOWN
    assert len(server.calls("tools/call")) == 1


def _native_tool_error(cause: BaseException) -> BaseException:
    """The chain the native tool raises: RuntimeError wrapping the retry
    helper's ``ConnectionError`` wrapping the transport's own error."""
    try:
        try:
            try:
                raise cause
            except BaseException as transport:  # noqa: BLE001
                raise ConnectionError(
                    "Operation failed after 1 attempts: the reply never arrived"
                ) from transport
        except ConnectionError as retry:
            raise RuntimeError("Operation failed after 1 attempts") from retry
    except RuntimeError as error:
        return error


def test_a_wrapped_transport_error_is_read_through_its_cause():
    """The retry helper reports a plain ``ConnectionError``; the answer is in
    what it wraps, two frames down."""
    assert _is_post_send_failure(
        _native_tool_error(httpx.RemoteProtocolError("peer closed connection"))
    )


def test_a_wrapped_connection_that_never_opened_is_not_a_lost_reply():
    """The same shape with nothing written stays an ordinary failure."""
    assert not _is_post_send_failure(
        _native_tool_error(httpx.ConnectError("connection refused"))
    )


def test_a_status_the_server_sent_settles_it_wherever_it_sits():
    """A 4xx under the same wrappers ran nothing; a 500 may have."""
    assert not _is_post_send_failure(_native_tool_error(MCPHTTPError(404)))
    assert _is_post_send_failure(_native_tool_error(MCPHTTPError(500)))


def test_a_transport_that_could_not_answer_is_a_lost_reply():
    """The transport's own error for a stream that ended is not an answer."""
    assert _is_post_send_failure(
        MCPConnectionError("The MCP server closed the response stream before answering.")
    )


def _server_whose_resume_is_refused(status: int) -> ScriptedServer:
    """Accept the call and one event id, then refuse every resume."""

    def respond(request: Request) -> Reply:
        if request.method == "GET":
            return Reply(status=status, body=b"no")
        if request.json and request.json.get("method") == "tools/call":
            # An id with no answer: the client comes back to resume it.
            return Reply(events=[event(id="e1")])
        return minimal_mcp(request)

    return ScriptedServer(respond)


@pytest.mark.parametrize("status", [404, 405, 429, 503])
def test_a_refused_resume_after_an_accepted_call_is_an_unknown_outcome(status):
    """The POST was accepted, so the tool may have run.

    A status on the follow-up resume says the answer is gone, not that the call
    was rejected: reporting it as a refusal would send ``tools/call`` again.
    """
    server = _server_whose_resume_is_refused(status)

    async def call(url: str) -> MCPToolCallOutcomeUnknownError:
        client = MCPClient(HTTPTransport(url=f"{url}/mcp"), execution_timeout=5)
        try:
            with pytest.raises(MCPToolCallOutcomeUnknownError) as raised:
                await client.call_tool_result("refund", {"amount": 10})
        finally:
            await client.disconnect()
        return raised.value

    with serve(server) as url:
        error = asyncio.run(call(url))

    assert len(server.calls("tools/call")) == 1
    assert f"HTTP {status}" in str(error)
