"""Regression tests verifying AnthropicCompletion preserves exception causes."""

from __future__ import annotations

import asyncio
import traceback
from typing import Any
import zlib

import anthropic
from anthropic import Anthropic, AsyncAnthropic
from crewai.llms.providers.anthropic.completion import AnthropicCompletion
from crewai.utilities.exceptions.context_window_exceeding_exception import (
    LLMContextLengthExceededError,
)
import httpx
import pytest


def _make_anthropic_llm(respond: Any) -> AnthropicCompletion:
    llm = AnthropicCompletion(
        model="claude-3-5-sonnet-20241022",
        api_key="offline",
        max_tokens=1024,
    )
    llm._client = Anthropic(
        api_key="offline",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(respond)),
    )
    llm._async_client = AsyncAnthropic(
        api_key="offline",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
    )
    return llm


@pytest.mark.parametrize("method", ["call", "acall"])
@pytest.mark.parametrize("case", ["bad_request", "decoding_error"])
def test_anthropic_preserves_exception_cause_without_self_reference(
    method: str, case: str
) -> None:
    """Ensure call() and acall() preserve __cause__ without creating self-references."""

    def respond(_request: httpx.Request) -> httpx.Response:
        if case == "bad_request":
            return httpx.Response(
                400,
                json={
                    "type": "error",
                    "error": {
                        "type": "invalid_request_error",
                        "message": "Invalid request",
                    },
                },
            )
        return httpx.Response(
            200,
            headers={"Content-Encoding": "gzip"},
            content=b"invalid gzip data",
        )

    llm = _make_anthropic_llm(respond)
    expected_exc: type[Exception] = (
        anthropic.BadRequestError
        if case == "bad_request"
        else anthropic.APIConnectionError
    )

    with pytest.raises(expected_exc) as exc_info:
        if method == "call":
            llm.call("hello")
        else:
            asyncio.run(llm.acall("hello"))

    err = exc_info.value
    assert err.__cause__ is not err
    if case == "bad_request":
        assert err.__cause__ is None
    else:
        assert isinstance(err.__cause__, httpx.DecodingError)
        assert isinstance(err.__cause__.__cause__, zlib.error)
        formatted = "".join(traceback.format_exception(err))
        assert "httpx.DecodingError:" in formatted
        assert "zlib.error:" in formatted


@pytest.mark.parametrize("method", ["call", "acall"])
def test_anthropic_context_length_exceeded_preserves_original_cause(
    method: str,
) -> None:
    """Context-length errors should still raise LLMContextLengthExceededError."""

    def respond(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={
                "type": "error",
                "error": {
                    "type": "invalid_request_error",
                    "message": "prompt is too long: input is too long",
                },
            },
        )

    llm = _make_anthropic_llm(respond)

    with pytest.raises(LLMContextLengthExceededError) as exc_info:
        if method == "call":
            llm.call("hello")
        else:
            asyncio.run(llm.acall("hello"))

    assert isinstance(exc_info.value.__cause__, anthropic.BadRequestError)
