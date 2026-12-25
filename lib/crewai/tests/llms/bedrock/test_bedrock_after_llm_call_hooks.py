"""Regression tests for after_llm_call hooks across all Bedrock Converse paths.

Verifies that both sync/async and streaming/non-streaming paths invoke
``after_llm_call`` hooks on the returned text response, and that ``HookAborted``
raised by an ``after_llm_call`` hook propagates directly to ``call()`` /
``acall()`` (emitting ``LLMCallDeniedEvent`` instead of being wrapped in
``RuntimeError``).
"""

from __future__ import annotations

import os
from typing import Any
from unittest.mock import MagicMock, patch

from crewai.hooks.dispatch import HookAborted
from crewai.hooks.llm_hooks import (
    LLMCallHookContext,
    clear_all_llm_call_hooks,
    register_after_llm_call_hook,
)
from crewai.llm import LLM
from crewai.llms.providers.bedrock import completion as bedrock_completion
from crewai.llms.providers.bedrock.completion import BedrockCompletion
import pytest


@pytest.fixture(autouse=True)
def _clean_llm_hooks() -> Any:
    """Save and restore global LLM hooks around each test."""
    from crewai.hooks import llm_hooks

    original_before = llm_hooks._before_llm_call_hooks.copy()
    original_after = llm_hooks._after_llm_call_hooks.copy()
    clear_all_llm_call_hooks()

    yield

    clear_all_llm_call_hooks()
    llm_hooks._before_llm_call_hooks.extend(original_before)
    llm_hooks._after_llm_call_hooks.extend(original_after)


def _build_completion(*, stream: bool) -> BedrockCompletion:
    """Build a BedrockCompletion with mocked AWS credentials/session."""
    with patch.dict(
        os.environ,
        {
            "AWS_ACCESS_KEY_ID": "test-access-key",
            "AWS_SECRET_ACCESS_KEY": "test-secret-key",
            "AWS_DEFAULT_REGION": "us-east-1",
        },
    ):
        with patch("crewai.llms.providers.bedrock.completion.Session"):
            llm = LLM(
                model="bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0",
                stream=stream,
            )
    assert isinstance(llm, BedrockCompletion)
    return llm


def _non_streaming_response(text: str = "hello") -> dict[str, Any]:
    return {
        "output": {"message": {"role": "assistant", "content": [{"text": text}]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 5, "outputTokens": 2, "totalTokens": 7},
    }


def _streaming_events(text: str = "hello") -> list[dict[str, Any]]:
    return [
        {"messageStart": {"role": "assistant"}},
        {"contentBlockStart": {"contentBlockIndex": 0, "start": {}}},
        {"contentBlockDelta": {"delta": {"text": text}}},
        {"contentBlockStop": {}},
        {"messageStop": {"stopReason": "end_turn"}},
    ]


class _AsyncStream:
    """Minimal async iterator wrapping fake ConverseStream events."""

    def __init__(self, events: list[dict[str, Any]]) -> None:
        self._events = events

    def __aiter__(self) -> _AsyncStream:
        self._it = iter(self._events)
        return self

    async def __anext__(self) -> dict[str, Any]:
        try:
            return next(self._it)
        except StopIteration:
            raise StopAsyncIteration from None


def _stub_async_client(
    llm: BedrockCompletion,
    monkeypatch: pytest.MonkeyPatch,
    *,
    stream: bool,
    text: str = "hello",
) -> None:
    async_client = MagicMock()
    if stream:

        async def _converse_stream(**kwargs: Any) -> dict[str, Any]:
            return {"stream": _AsyncStream(_streaming_events(text))}

        async_client.converse_stream = _converse_stream
    else:

        async def _converse(**kwargs: Any) -> dict[str, Any]:
            return _non_streaming_response(text)

        async_client.converse = _converse

    async def _ensure_async_client() -> Any:
        return async_client

    monkeypatch.setattr(bedrock_completion, "AIOBOTOCORE_AVAILABLE", True)
    monkeypatch.setattr(llm, "_ensure_async_client", _ensure_async_client)


def test_sync_non_streaming_runs_after_llm_call_hook() -> None:
    llm = _build_completion(stream=False)

    @register_after_llm_call_hook
    def append_suffix(context: LLMCallHookContext) -> str:
        return f"{context.response} [hooked]"

    with patch.object(
        llm._client, "converse", return_value=_non_streaming_response("hello")
    ):
        result = llm.call("Hi")

    assert result == "hello [hooked]"


def test_sync_streaming_runs_after_llm_call_hook() -> None:
    llm = _build_completion(stream=True)

    @register_after_llm_call_hook
    def append_suffix(context: LLMCallHookContext) -> str:
        return f"{context.response} [hooked]"

    with patch.object(
        llm._client,
        "converse_stream",
        return_value={"stream": _streaming_events("hello")},
    ):
        result = llm.call("Hi")

    assert result == "hello [hooked]"


@pytest.mark.asyncio
async def test_async_non_streaming_runs_after_llm_call_hook(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm = _build_completion(stream=False)
    _stub_async_client(llm, monkeypatch, stream=False, text="hello")

    @register_after_llm_call_hook
    def append_suffix(context: LLMCallHookContext) -> str:
        return f"{context.response} [hooked]"

    result = await llm.acall("Hi")

    assert result == "hello [hooked]"


@pytest.mark.asyncio
async def test_async_streaming_runs_after_llm_call_hook(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm = _build_completion(stream=True)
    _stub_async_client(llm, monkeypatch, stream=True, text="hello")

    @register_after_llm_call_hook
    def append_suffix(context: LLMCallHookContext) -> str:
        return f"{context.response} [hooked]"

    result = await llm.acall("Hi")

    assert result == "hello [hooked]"


def test_sync_non_streaming_after_hook_abort_propagates_hook_aborted() -> None:
    llm = _build_completion(stream=False)

    @register_after_llm_call_hook
    def block(context: LLMCallHookContext) -> None:
        raise HookAborted("blocked by policy")

    with (
        patch.object(
            llm._client, "converse", return_value=_non_streaming_response("hello")
        ),
        patch.object(llm, "_emit_call_denied_event") as mock_denied,
        patch.object(llm, "_emit_call_failed_event") as mock_failed,
    ):
        with pytest.raises(HookAborted, match="blocked by policy"):
            llm.call("Hi")

    mock_denied.assert_called_once()
    mock_failed.assert_not_called()


def test_sync_streaming_after_hook_abort_propagates_hook_aborted() -> None:
    llm = _build_completion(stream=True)

    @register_after_llm_call_hook
    def block(context: LLMCallHookContext) -> None:
        raise HookAborted("blocked by policy")

    with (
        patch.object(
            llm._client,
            "converse_stream",
            return_value={"stream": _streaming_events("hello")},
        ),
        patch.object(llm, "_emit_call_denied_event") as mock_denied,
        patch.object(llm, "_emit_call_failed_event") as mock_failed,
    ):
        with pytest.raises(HookAborted, match="blocked by policy"):
            llm.call("Hi")

    mock_denied.assert_called_once()
    mock_failed.assert_not_called()


@pytest.mark.asyncio
async def test_async_non_streaming_after_hook_abort_propagates_hook_aborted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm = _build_completion(stream=False)
    _stub_async_client(llm, monkeypatch, stream=False, text="hello")

    @register_after_llm_call_hook
    def block(context: LLMCallHookContext) -> None:
        raise HookAborted("blocked by policy")

    with (
        patch.object(llm, "_emit_call_denied_event") as mock_denied,
        patch.object(llm, "_emit_call_failed_event") as mock_failed,
    ):
        with pytest.raises(HookAborted, match="blocked by policy"):
            await llm.acall("Hi")

    mock_denied.assert_called_once()
    mock_failed.assert_not_called()


@pytest.mark.asyncio
async def test_async_streaming_after_hook_abort_propagates_hook_aborted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm = _build_completion(stream=True)
    _stub_async_client(llm, monkeypatch, stream=True, text="hello")

    @register_after_llm_call_hook
    def block(context: LLMCallHookContext) -> None:
        raise HookAborted("blocked by policy")

    with (
        patch.object(llm, "_emit_call_denied_event") as mock_denied,
        patch.object(llm, "_emit_call_failed_event") as mock_failed,
    ):
        with pytest.raises(HookAborted, match="blocked by policy"):
            await llm.acall("Hi")

    mock_denied.assert_called_once()
    mock_failed.assert_not_called()
