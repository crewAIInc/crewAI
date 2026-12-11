"""One failed call must not cost more requests than the configured budget.

The shared rate-limit loop in ``crewai.llms.retry`` owns the retry count for
every provider call. When the SDK underneath is also allowed to retry, the two
budgets multiply: ``max_retries=2`` used to mean three attempts inside the loop,
each of them three HTTP requests, so a single throttled call reached the API
nine times.
"""

from collections.abc import AsyncIterator, Iterator
from typing import Any

import httpx
import openai
import pytest

from crewai.llms.providers.openai.completion import OpenAICompletion
from crewai.llms.retry import run_with_rate_limit_retry

BASE_URL = "https://api.openai.com/v1"


class _RequestCounter:
    """Answer every request with a fixed status and count how many arrived."""

    def __init__(self, status_code: int = 429) -> None:
        self.status_code = status_code
        self.requests: list[httpx.Request] = []

    def respond(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return httpx.Response(
            self.status_code,
            json={"error": {"message": "nope", "type": "error"}},
        )

    @property
    def count(self) -> int:
        return len(self.requests)


class _ChunkThenBreak:
    """Send two chunks of a stream, then fail the way a dropped body does."""

    def __init__(self) -> None:
        self.requests = 0

    def respond(self, request: httpx.Request) -> httpx.Response:
        self.requests += 1
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_sse_then_break(),
        )


class _AsyncChunkThenBreak:
    """The async twin: httpx reads a sync iterator eagerly, so the body has to
    be an AsyncByteStream for the failure to land mid-body rather than at
    connect time."""

    def __init__(self) -> None:
        self.requests = 0

    def respond(self, request: httpx.Request) -> httpx.Response:
        self.requests += 1
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_AsyncSseThenBreak(),
        )


class _AsyncSseThenBreak(httpx.AsyncByteStream):
    async def __aiter__(self) -> AsyncIterator[bytes]:
        chunk = (
            b'data: {"id":"chatcmpl-1","object":"chat.completion.chunk",'
            b'"created":0,"model":"gpt-4o-mini",'
            b'"choices":[{"index":0,"delta":{"content":"a"},"finish_reason":null}]}\n\n'
        )
        yield chunk
        yield chunk
        raise httpx.ReadTimeout("the body stopped mid-stream")


def _sse_then_break() -> Iterator[bytes]:
    chunk = (
        b'data: {"id":"chatcmpl-1","object":"chat.completion.chunk",'
        b'"created":0,"model":"gpt-4o-mini",'
        b'"choices":[{"index":0,"delta":{"content":"a"},"finish_reason":null}]}\n\n'
    )
    yield chunk
    yield chunk
    raise httpx.ReadTimeout("stream stalled")


class _DeadTransport:
    """Fail at the transport layer, the way a dropped connection does."""

    def __init__(self) -> None:
        self.attempts = 0

    def respond(self, request: httpx.Request) -> httpx.Response:
        self.attempts += 1
        raise httpx.ConnectError("connection refused", request=request)


@pytest.fixture(autouse=True)
def _no_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the retry loop from sleeping so the tests stay fast."""
    monkeypatch.setattr("crewai.llms.retry.get_retry_delay_seconds", lambda **_: 0)


def _make_llm(counter: _RequestCounter, **kwargs: Any) -> OpenAICompletion:
    """Build a provider whose sync client is pinned to the mock transport.

    The client is rebuilt from the provider's own client parameters, so the test
    sees the retry budget the provider actually asks the SDK for.
    """
    llm = OpenAICompletion(model="gpt-4o-mini", api_key="sk-test", **kwargs)
    llm._client = openai.OpenAI(
        **llm._get_client_params(),
        http_client=httpx.Client(transport=httpx.MockTransport(counter.respond)),
    )
    return llm


def _make_async_llm(counter: _RequestCounter, **kwargs: Any) -> OpenAICompletion:
    """Same as :func:`_make_llm` for the async client."""
    llm = OpenAICompletion(model="gpt-4o-mini", api_key="sk-test", **kwargs)
    llm._async_client = openai.AsyncOpenAI(
        **llm._get_client_params(),
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(counter.respond)),
    )
    return llm


def test_the_sdk_is_given_no_retry_budget() -> None:
    """The provider must not hand its retry count to the SDK as well."""
    llm = OpenAICompletion(model="gpt-4o-mini", api_key="sk-test")

    assert llm._get_client_params()["max_retries"] == 0


def test_one_call_stops_at_the_configured_budget() -> None:
    """Two retries mean three attempts, not three attempts of three."""
    counter = _RequestCounter()

    with pytest.raises(Exception):
        _make_llm(counter).call(messages=[{"role": "user", "content": "hi"}])

    assert counter.count == 3


def test_a_larger_budget_is_honoured() -> None:
    """Raising ``max_retries`` raises the number of attempts, once."""
    counter = _RequestCounter()

    with pytest.raises(Exception):
        _make_llm(counter, max_retries=4).call(
            messages=[{"role": "user", "content": "hi"}]
        )

    assert counter.count == 5


def test_an_explicit_client_override_is_left_to_the_caller() -> None:
    """A caller that asks the SDK to retry keeps that, on top of the loop."""
    counter = _RequestCounter()

    with pytest.raises(Exception):
        _make_llm(counter, client_params={"max_retries": 1}).call(
            messages=[{"role": "user", "content": "hi"}]
        )

    assert counter.count == 6


@pytest.mark.asyncio
async def test_the_async_path_is_bounded_too() -> None:
    """The async client obeys the same single budget."""
    counter = _RequestCounter()

    with pytest.raises(Exception):
        await _make_async_llm(counter).acall(
            messages=[{"role": "user", "content": "hi"}]
        )

    assert counter.count == 3


def test_a_server_error_is_retried_within_the_same_budget() -> None:
    """5xx used to be retried by the SDK; the loop has to cover it now."""
    counter = _RequestCounter(status_code=503)

    with pytest.raises(Exception):
        _make_llm(counter).call(messages=[{"role": "user", "content": "hi"}])

    assert counter.count == 3


def test_a_connection_error_is_retried_within_the_same_budget() -> None:
    """A dropped connection is worth another attempt, once per budget."""
    counter = _DeadTransport()

    with pytest.raises(Exception):
        _make_llm(counter).call(messages=[{"role": "user", "content": "hi"}])

    assert counter.attempts == 3


def test_a_client_error_is_not_retried() -> None:
    """A rejected request stays rejected; retrying it only costs requests."""
    counter = _RequestCounter(status_code=400)

    with pytest.raises(Exception):
        _make_llm(counter).call(messages=[{"role": "user", "content": "hi"}])

    assert counter.count == 1


def test_a_streaming_call_retries_before_the_body_arrives() -> None:
    """A refused connection happens inside create(), so nothing was emitted."""
    counter = _DeadTransport()

    with pytest.raises(Exception):
        _make_llm(counter, stream=True).call(
            messages=[{"role": "user", "content": "hi"}]
        )

    assert counter.attempts == 3


def test_a_streaming_call_is_not_replayed_once_the_body_is_reading() -> None:
    """A failure after the first chunk must not restart the answer."""
    counter = _ChunkThenBreak()

    with pytest.raises(Exception):
        _make_llm(counter, stream=True).call(
            messages=[{"role": "user", "content": "hi"}]
        )

    assert counter.requests == 1


def test_a_streaming_call_still_retries_a_throttle() -> None:
    """A throttle is rejected before the stream starts, so it is safe to retry."""
    counter = _RequestCounter()

    with pytest.raises(Exception):
        _make_llm(counter, stream=True).call(
            messages=[{"role": "user", "content": "hi"}]
        )

    assert counter.count == 3


@pytest.mark.asyncio
async def test_an_async_streaming_call_retries_before_the_body_arrives() -> None:
    """Nothing was emitted, so the async loop may try again."""
    counter = _DeadTransport()

    with pytest.raises(Exception):
        await _make_async_llm(counter, stream=True).acall(
            messages=[{"role": "user", "content": "hi"}]
        )

    assert counter.attempts == 3


@pytest.mark.asyncio
async def test_an_async_streaming_call_is_not_replayed_mid_body() -> None:
    """The stream marker has to reach the loop that awaits it, not just a copy."""
    counter = _AsyncChunkThenBreak()

    with pytest.raises(Exception):
        await _make_async_llm(counter, stream=True).acall(
            messages=[{"role": "user", "content": "hi"}]
        )

    assert counter.requests == 1


def test_the_loop_accepts_an_explicit_budget() -> None:
    """The shared loop takes the caller's count instead of a fixed one."""
    calls: list[int] = []

    def operation() -> None:
        calls.append(1)
        raise RuntimeError("429 Too Many Requests")

    with pytest.raises(RuntimeError):
        run_with_rate_limit_retry(operation, sleep=lambda _: None, max_attempts=1)

    assert len(calls) == 1
