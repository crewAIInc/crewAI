"""Tests for Responses API structured output validation with stop sequences."""

from __future__ import annotations

from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any

from crewai.llms.providers.openai.completion import OpenAICompletion
from openai.types.responses import Response, ResponseStreamEvent
from pydantic import BaseModel, TypeAdapter
import pytest


_EVENT_ADAPTER: TypeAdapter[Any] = TypeAdapter(ResponseStreamEvent)
MESSAGES = [{"role": "user", "content": "Return JSON"}]


class Answer(BaseModel):
    answer: int


class TextAnswer(BaseModel):
    answer: str


def _make_response(text: str) -> Response:
    return Response.model_validate(
        {
            "id": "resp_1",
            "created_at": 0,
            "object": "response",
            "model": "gpt-5.5",
            "output": [
                {
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [
                        {"type": "output_text", "text": text, "annotations": []}
                    ],
                }
            ],
            "status": "completed",
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
        }
    )


def _make_stream_events(text: str) -> list[Any]:
    midpoint = max(1, len(text) // 2)
    chunks = [text[:midpoint], text[midpoint:]] if len(text) > 1 else [text]
    events: list[Any] = []
    for seq, chunk in enumerate(chunks):
        events.append(
            _EVENT_ADAPTER.validate_python(
                {
                    "type": "response.output_text.delta",
                    "sequence_number": seq,
                    "item_id": "msg_1",
                    "output_index": 0,
                    "content_index": 0,
                    "delta": chunk,
                    "logprobs": [],
                }
            )
        )
    events.append(
        _EVENT_ADAPTER.validate_python(
            {
                "type": "response.completed",
                "sequence_number": len(events),
                "response": _make_response(text).model_dump(),
            }
        )
    )
    return events


def _make_llm(
    *,
    stop: list[str] | None = None,
    stream: bool = False,
) -> OpenAICompletion:
    return OpenAICompletion(
        model="gpt-5.5",
        api_key="sk-test",
        api="responses",
        stop=stop,
        stream=stream,
    )


def _attach_fake_sync_client(
    llm: OpenAICompletion, text: str, *, stream: bool = False
) -> None:
    if stream:
        events = _make_stream_events(text)
        fake_client = SimpleNamespace(
            responses=SimpleNamespace(create=lambda **_kwargs: iter(events))
        )
    else:
        response = _make_response(text)
        fake_client = SimpleNamespace(
            responses=SimpleNamespace(create=lambda **_kwargs: response)
        )
    llm._client = fake_client


def _attach_fake_async_client(
    llm: OpenAICompletion, text: str, *, stream: bool = False
) -> None:
    if stream:
        events = _make_stream_events(text)

        async def _aiter() -> AsyncIterator[Any]:
            for event in events:
                yield event

        async def _create(**_kwargs: Any) -> AsyncIterator[Any]:
            return _aiter()

        fake_client = SimpleNamespace(responses=SimpleNamespace(create=_create))
    else:
        response = _make_response(text)

        async def _create_non_stream(**_kwargs: Any) -> Response:
            return response

        fake_client = SimpleNamespace(
            responses=SimpleNamespace(create=_create_non_stream)
        )
    llm._async_client = fake_client


class TestResponsesStructuredOutputStopFallback:
    """Verify structured output validation with trailing and embedded stop sequences."""

    @pytest.mark.parametrize("stream", [False, True])
    def test_sync_trailing_stop_sequence_returns_model(self, stream: bool) -> None:
        llm = _make_llm(stop=["STOP"], stream=stream)
        _attach_fake_sync_client(llm, '{"answer": 42}STOP', stream=stream)

        result = llm.call(MESSAGES, response_model=Answer)

        assert isinstance(result, Answer)
        assert result == Answer(answer=42)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("stream", [False, True])
    async def test_async_trailing_stop_sequence_returns_model(
        self, stream: bool
    ) -> None:
        llm = _make_llm(stop=["STOP"], stream=stream)
        _attach_fake_async_client(llm, '{"answer": 42}STOP', stream=stream)

        result = await llm.acall(MESSAGES, response_model=Answer)

        assert isinstance(result, Answer)
        assert result == Answer(answer=42)

    @pytest.mark.parametrize("stream", [False, True])
    def test_sync_stop_sequence_inside_json_string_preserved(
        self, stream: bool
    ) -> None:
        llm = _make_llm(stop=["STOP"], stream=stream)
        _attach_fake_sync_client(llm, '{"answer": "STOP"}', stream=stream)

        result = llm.call(MESSAGES, response_model=TextAnswer)

        assert isinstance(result, TextAnswer)
        assert result == TextAnswer(answer="STOP")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("stream", [False, True])
    async def test_async_stop_sequence_inside_json_string_preserved(
        self, stream: bool
    ) -> None:
        llm = _make_llm(stop=["STOP"], stream=stream)
        _attach_fake_async_client(llm, '{"answer": "STOP"}', stream=stream)

        result = await llm.acall(MESSAGES, response_model=TextAnswer)

        assert isinstance(result, TextAnswer)
        assert result == TextAnswer(answer="STOP")

    @pytest.mark.asyncio
    async def test_trailing_suffix_without_configured_stop_returns_string(
        self,
    ) -> None:
        llm = _make_llm(stop=[], stream=False)
        _attach_fake_async_client(llm, '{"answer": 42}STOP', stream=False)

        result = await llm.acall(MESSAGES, response_model=Answer)

        assert isinstance(result, str)
        assert result == '{"answer": 42}STOP'

    @pytest.mark.asyncio
    async def test_invalid_json_with_stop_falls_back_to_truncated_string(
        self,
    ) -> None:
        llm = _make_llm(stop=["STOP"], stream=False)
        _attach_fake_async_client(llm, "not valid json STOP", stream=False)

        result = await llm.acall(MESSAGES, response_model=Answer)

        assert isinstance(result, str)
        assert result == "not valid json"

    @pytest.mark.asyncio
    async def test_plain_valid_json_with_stop_returns_model(self) -> None:
        llm = _make_llm(stop=["STOP"], stream=False)
        _attach_fake_async_client(llm, '{"answer": 42}', stream=False)

        result = await llm.acall(MESSAGES, response_model=Answer)

        assert isinstance(result, Answer)
        assert result == Answer(answer=42)
