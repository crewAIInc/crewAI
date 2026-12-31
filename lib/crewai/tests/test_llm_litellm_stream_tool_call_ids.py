"""A tool call keeps the provider's id on LiteLLM's streaming path.

A streamed tool call carries its id only in its first delta. LiteLLM streaming
dropped it, so the completed-call event reported ``id=None``, the follow-up
turn sent a generated id, and the stream-chunk events still showed the
provider's: three ids for one call. These tests pin one id end to end, sync
and async, streaming and not, plus the generated-id fallback for providers
that send none.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import patch

import pytest

from crewai import Agent
from crewai.events.event_bus import crewai_event_bus
from crewai.events.types.llm_events import (
    LLMCallCompletedEvent,
    LLMCallType,
    LLMStreamChunkEvent,
)
from crewai.llm import LLM
from crewai.tools import tool


USAGE = {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]


@tool("get_weather")
def get_weather(city: str) -> str:
    """Get the weather for a city."""
    return f"sunny in {city}"


def _chunk(delta: dict[str, Any], finish_reason: str | None = None) -> dict[str, Any]:
    return {
        "id": "chatcmpl-stream",
        "choices": [{"delta": delta, "finish_reason": finish_reason}],
    }


def _tool_call_stream(ids: list[str | None]) -> list[Any]:
    """One streamed tool call per id, each split the way providers send it: the
    first delta carries the id and name, later deltas only argument pieces."""
    from litellm.types.utils import (
        ChatCompletionDeltaToolCall,
        Function,
        ModelResponseStream,
    )

    chunks: list[Any] = []
    for index, call_id in enumerate(ids):
        chunks.append(
            _chunk(
                {
                    "tool_calls": [
                        ChatCompletionDeltaToolCall(
                            index=index,
                            id=call_id,
                            function=Function(name="get_weather", arguments=""),
                        )
                    ]
                }
            )
        )
        for piece in ('{"city": ', f'"City{index}"}}'):
            chunks.append(
                _chunk(
                    {
                        "tool_calls": [
                            ChatCompletionDeltaToolCall(
                                index=index, function=Function(arguments=piece)
                            )
                        ]
                    }
                )
            )
    chunks.append(_chunk({}, finish_reason="tool_calls"))
    chunks.append(ModelResponseStream(id="chatcmpl-stream", choices=[], usage=USAGE))
    return chunks


def _answer_stream() -> list[Any]:
    from litellm.types.utils import ModelResponseStream

    return [
        _chunk({"content": "sunny"}),
        _chunk({}, finish_reason="stop"),
        ModelResponseStream(id="chatcmpl-stream", choices=[], usage=USAGE),
    ]


def _tool_call_response(ids: list[str | None]) -> Any:
    from litellm import ModelResponse

    return ModelResponse(
        id="chatcmpl-1",
        choices=[
            {
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "arguments": f'{{"city": "City{index}"}}',
                            },
                        }
                        for index, call_id in enumerate(ids)
                    ],
                },
            }
        ],
        usage=USAGE,
    )


def _answer_response() -> Any:
    from litellm import ModelResponse

    return ModelResponse(
        id="chatcmpl-2",
        choices=[
            {
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": "sunny",
                },
            }
        ],
        usage=USAGE,
    )


class FakeLiteLLM:
    """Stands in for ``litellm.completion``/``acompletion``: the first request
    gets the tool calls, every later one the final answer. Records each
    request's messages."""

    def __init__(self, ids: list[str | None], stream: bool) -> None:
        self.ids = ids
        self.stream = stream
        self.requests: list[list[dict[str, Any]]] = []

    def _next(self) -> Any:
        first = len(self.requests) == 1
        if self.stream:
            return _tool_call_stream(self.ids) if first else _answer_stream()
        return _tool_call_response(self.ids) if first else _answer_response()

    def completion(self, *_args: Any, **kwargs: Any) -> Any:
        self.requests.append(kwargs["messages"])
        response = self._next()
        return iter(response) if self.stream else response

    async def acompletion(self, *_args: Any, **kwargs: Any) -> Any:
        self.requests.append(kwargs["messages"])
        response = self._next()
        if not self.stream:
            return response

        async def _aiter() -> AsyncIterator[Any]:
            for chunk in response:
                yield chunk

        return _aiter()

    def follow_up_ids(self) -> tuple[list[str], list[str]]:
        """The tool-call ids the follow-up request's assistant message names,
        and the ids its tool results answer."""
        assert len(self.requests) == 2, f"expected 2 requests, got {len(self.requests)}"
        messages = self.requests[1]
        asked = [
            call["id"]
            for message in messages
            if message.get("role") == "assistant"
            for call in message.get("tool_calls") or []
        ]
        answered = [
            message["tool_call_id"] for message in messages if message.get("role") == "tool"
        ]
        return asked, answered


class EventIds:
    """Tool-call ids seen on the stream-chunk and completed-call events."""

    def __init__(self) -> None:
        self.chunk: list[str] = []
        self.completed: list[str | None] = []

    def on_chunk(self, _source: Any, event: LLMStreamChunkEvent) -> None:
        if event.tool_call is not None and event.tool_call.id:
            self.chunk.append(event.tool_call.id)

    def on_completed(self, _source: Any, event: LLMCallCompletedEvent) -> None:
        if event.call_type == LLMCallType.TOOL_CALL:
            self.completed.extend(call.id for call in event.response)


def _run_agent(fake: FakeLiteLLM, mode: str) -> tuple[str, EventIds]:
    events = EventIds()
    llm = LLM(model="gpt-4o-mini", is_litellm=True, stream=fake.stream)
    agent = Agent(
        role="Forecaster",
        goal="Report the weather",
        backstory="You check the weather.",
        llm=llm,
        tools=[get_weather],
        verbose=False,
    )
    with (
        crewai_event_bus.scoped_handlers(),
        patch("crewai.llm.litellm.completion", side_effect=fake.completion),
        patch("crewai.llm.litellm.acompletion", side_effect=fake.acompletion),
    ):
        crewai_event_bus.on(LLMStreamChunkEvent)(events.on_chunk)
        crewai_event_bus.on(LLMCallCompletedEvent)(events.on_completed)
        if mode == "sync":
            result = agent.kickoff("What's the weather?")
        else:
            result = asyncio.run(agent.kickoff_async("What's the weather?"))
        crewai_event_bus.flush()
    return result.raw, events


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("stream", [True, False], ids=["stream", "no_stream"])
def test_follow_up_turn_answers_the_provider_tool_call_id(
    stream: bool, mode: str
) -> None:
    fake = FakeLiteLLM(["call_provider_1"], stream=stream)

    answer, events = _run_agent(fake, mode)

    assert answer == "sunny"
    assert fake.follow_up_ids() == (["call_provider_1"], ["call_provider_1"])
    assert events.completed == ["call_provider_1"]
    if stream:
        assert set(events.chunk) == {"call_provider_1"}


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_parallel_streamed_tool_calls_keep_their_own_ids(mode: str) -> None:
    fake = FakeLiteLLM(["call_a", "call_b"], stream=True)

    _run_agent(fake, mode)

    asked, answered = fake.follow_up_ids()
    assert asked == ["call_a", "call_b"]
    assert sorted(answered) == ["call_a", "call_b"]


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_streamed_tool_call_without_an_id_gets_one_generated_id(mode: str) -> None:
    fake = FakeLiteLLM([None], stream=True)

    _run_agent(fake, mode)

    asked, answered = fake.follow_up_ids()
    assert len(asked) == 1
    assert asked[0].startswith("call_")
    assert answered == asked


def test_llm_call_returns_the_streamed_tool_call_id() -> None:
    llm = LLM(model="gpt-4o-mini", is_litellm=True, stream=True)

    with patch(
        "crewai.llm.litellm.completion",
        return_value=iter(_tool_call_stream(["call_provider_1"])),
    ):
        result = llm.call("What's the weather?", tools=TOOLS)

    assert [(call.id, call.function.name) for call in result] == [
        ("call_provider_1", "get_weather")
    ]
    assert result[0].function.arguments == '{"city": "City0"}'


def test_llm_acall_returns_the_streamed_tool_call_id() -> None:
    llm = LLM(model="gpt-4o-mini", is_litellm=True, stream=True)

    async def _acompletion(*_args: Any, **_kwargs: Any) -> AsyncIterator[Any]:
        async def _aiter() -> AsyncIterator[Any]:
            for chunk in _tool_call_stream(["call_provider_1"]):
                yield chunk

        return _aiter()

    with patch("crewai.llm.litellm.acompletion", side_effect=_acompletion):
        result = asyncio.run(llm.acall("What's the weather?", tools=TOOLS))

    assert [(call.id, call.function.name) for call in result] == [
        ("call_provider_1", "get_weather")
    ]
    assert result[0].function.arguments == '{"city": "City0"}'


def test_streamed_tool_call_run_by_the_llm_still_returns_the_tool_result() -> None:
    """With ``available_functions`` the LLM runs the tool itself and returns its
    output; the id is not part of that result."""
    llm = LLM(model="gpt-4o-mini", is_litellm=True, stream=True)

    with patch(
        "crewai.llm.litellm.completion",
        return_value=iter(_tool_call_stream(["call_provider_1"])),
    ):
        result = llm.call(
            "What's the weather?",
            tools=TOOLS,
            available_functions={"get_weather": lambda city: f"sunny in {city}"},
        )

    assert result == "sunny in City0"


def test_async_streamed_tool_call_run_by_the_llm_returns_the_tool_result() -> None:
    """The async sibling of the test above: with ``available_functions`` the
    LLM runs the streamed tool itself and returns its output, exactly once,
    with the arguments the deltas spelled out."""
    llm = LLM(model="gpt-4o-mini", is_litellm=True, stream=True)
    calls: list[str] = []

    def get_weather(city: str) -> str:
        calls.append(city)
        return f"sunny in {city}"

    async def _acompletion(*_args: Any, **_kwargs: Any) -> AsyncIterator[Any]:
        async def _aiter() -> AsyncIterator[Any]:
            for chunk in _tool_call_stream(["call_provider_1"]):
                yield chunk

        return _aiter()

    with patch("crewai.llm.litellm.acompletion", side_effect=_acompletion):
        result = asyncio.run(
            llm.acall(
                "What's the weather?",
                tools=TOOLS,
                available_functions={"get_weather": get_weather},
            )
        )

    assert result == "sunny in City0"
    assert calls == ["City0"]
