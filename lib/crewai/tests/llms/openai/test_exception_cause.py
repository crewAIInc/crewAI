"""Regression tests verifying OpenAICompletion preserves exception causes."""

from __future__ import annotations

import asyncio
import traceback
from typing import Any

from crewai.llms.providers.openai.completion import OpenAICompletion
from crewai.utilities.exceptions.context_window_exceeding_exception import (
    LLMContextLengthExceededError,
)
import httpx
import openai
from openai import AsyncOpenAI, OpenAI
import pytest


def _make_openai_llm(
    respond: Any,
) -> OpenAICompletion:
    llm = OpenAICompletion(model="gpt-4o-mini", api_key="offline")
    llm._client = OpenAI(
        api_key="offline",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(respond)),
    )
    llm._async_client = AsyncOpenAI(
        api_key="offline",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
    )
    return llm


@pytest.mark.parametrize("method", ["call", "acall"])
def test_openai_preserves_none_cause_without_self_reference(method: str) -> None:
    """HTTP 400 errors should keep __cause__ as None instead of self-referencing."""

    def respond(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={
                "error": {
                    "message": "Invalid request",
                    "type": "invalid_request_error",
                }
            },
        )

    llm = _make_openai_llm(respond)

    with pytest.raises(openai.BadRequestError) as exc_info:
        if method == "call":
            llm.call("hello")
        else:
            asyncio.run(llm.acall("hello"))

    err = exc_info.value
    assert err.__cause__ is not err
    assert err.__cause__ is None


@pytest.mark.parametrize("method", ["call", "acall"])
def test_openai_preserves_existing_exception_cause(method: str) -> None:
    """Exceptions with an explicit __cause__ should preserve their cause chain."""
    llm = OpenAICompletion(model="gpt-4o-mini", api_key="offline")

    def raise_chained_sync(*_args: Any, **_kwargs: Any) -> Any:
        try:
            raise ValueError("underlying decode failure")
        except ValueError as inner:
            raise RuntimeError("outer provider failure") from inner

    async def raise_chained_async(*_args: Any, **_kwargs: Any) -> Any:
        try:
            raise ValueError("underlying decode failure")
        except ValueError as inner:
            raise RuntimeError("outer provider failure") from inner

    llm._client.chat.completions.create = raise_chained_sync
    llm._async_client.chat.completions.create = raise_chained_async

    with pytest.raises(RuntimeError, match="outer provider failure") as exc_info:
        if method == "call":
            llm.call("hello")
        else:
            asyncio.run(llm.acall("hello"))

    err = exc_info.value
    assert err.__cause__ is not err
    assert isinstance(err.__cause__, ValueError)
    assert "ValueError: underlying decode failure" in "".join(
        traceback.format_exception(err)
    )


@pytest.mark.parametrize("method", ["call", "acall"])
def test_openai_context_length_exceeded_preserves_original_cause(method: str) -> None:
    """Context-length errors should still raise LLMContextLengthExceededError."""

    def respond(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={
                "error": {
                    "message": "This model's maximum context length is 8192 tokens.",
                    "type": "invalid_request_error",
                }
            },
        )

    llm = _make_openai_llm(respond)

    with pytest.raises(LLMContextLengthExceededError) as exc_info:
        if method == "call":
            llm.call("hello")
        else:
            asyncio.run(llm.acall("hello"))

    assert isinstance(exc_info.value.__cause__, openai.BadRequestError)
