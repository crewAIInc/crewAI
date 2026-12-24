"""Streamed Responses function calls: assembly, execution and terminal states.

Streams are built from OpenAI SDK event models and served by fake clients,
so no network access or API key is needed.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from types import SimpleNamespace
from typing import Any

from crewai import Agent, Crew, Task
from crewai.events.event_bus import crewai_event_bus
from crewai.events.types.llm_events import (
    LLMCallCompletedEvent,
    LLMCallFailedEvent,
    LLMCallType,
)
from crewai.events.types.tool_usage_events import (
    ToolUsageErrorEvent,
    ToolUsageFinishedEvent,
    ToolUsageStartedEvent,
)
from crewai.llms.providers.openai.completion import OpenAICompletion
from crewai.tools import BaseTool
from openai.types.responses import Response, ResponseStreamEvent
from pydantic import Field, TypeAdapter
import pytest

from tests.utils import wait_for_event_handlers


MESSAGES = [{"role": "user", "content": "Look things up"}]
MODES = ["sync", "async"]

TOOL_SEARCH_ITEMS: list[dict[str, Any]] = [
    {
        "id": "ts_1",
        "type": "tool_search_call",
        "execution": "server",
        "call_id": None,
        "status": "completed",
        "arguments": {"paths": ["lookup", "weather"]},
    },
    {
        "id": "tso_1",
        "type": "tool_search_output",
        "execution": "server",
        "call_id": None,
        "status": "completed",
        "tools": [
            {
                "type": "function",
                "name": name,
                "description": "Discovered tool",
                "parameters": {"type": "object", "properties": {}},
                "strict": False,
                "defer_loading": True,
            }
            for name in ("lookup", "weather")
        ],
    },
]

STREAMED_CALLS: list[tuple[str, str, str, str]] = [
    ("fc_1", "call_lookup", "lookup", '{"query": "hello"}'),
    ("fc_2", "call_weather", "weather", '{"city": "Paris"}'),
]

_EVENT_ADAPTER: TypeAdapter[Any] = TypeAdapter(ResponseStreamEvent)


def _function_call(
    item_id: str, call_id: str, name: str, arguments: str, status: str
) -> dict[str, Any]:
    return {
        "id": item_id,
        "type": "function_call",
        "call_id": call_id,
        "name": name,
        "arguments": arguments,
        "status": status,
    }


def _message(text: str) -> dict[str, Any]:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }


def _response(
    output: list[dict[str, Any]],
    *,
    response_id: str = "resp_1",
    status: str = "completed",
    **extra: Any,
) -> Response:
    return Response.model_validate(
        {
            "id": response_id,
            "created_at": 0,
            "object": "response",
            "model": "gpt-5.5",
            "output": output,
            "status": status,
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            **extra,
        }
    )


class _EventBuilder:
    """Collect SDK stream events with increasing sequence numbers."""

    def __init__(self) -> None:
        self.events: list[Any] = []

    def add(self, event_type: str, **fields: Any) -> None:
        self.events.append(
            _EVENT_ADAPTER.validate_python(
                {"type": event_type, "sequence_number": len(self.events), **fields}
            )
        )


def _stream_prefix(
    chunk_size: int = 4, *, hosted: bool = False
) -> tuple[_EventBuilder, Response]:
    """Events up to, but excluding, the terminal event.

    Two function calls whose argument fragments are interleaved, as the API
    may do with parallel tool calls. With ``hosted``, hosted tool search
    items come first, as when the calls were discovered. Returns the builder and the matching completed response.
    """
    builder = _EventBuilder()
    search_items = TOOL_SEARCH_ITEMS if hosted else []
    final_output = [
        *search_items,
        *(_function_call(*call, "completed") for call in STREAMED_CALLS),
    ]
    builder.add(
        "response.created",
        response=_response([], status="in_progress").model_dump(),
    )
    for index, item in enumerate(search_items):
        builder.add("response.output_item.added", output_index=index, item=item)
        builder.add("response.output_item.done", output_index=index, item=item)

    first_call_index = len(search_items)
    fragments: list[list[str]] = []
    for offset, (item_id, call_id, name, arguments) in enumerate(STREAMED_CALLS):
        builder.add(
            "response.output_item.added",
            output_index=first_call_index + offset,
            item=_function_call(item_id, call_id, name, "", "in_progress"),
        )
        fragments.append(
            [
                arguments[i : i + chunk_size]
                for i in range(0, len(arguments), chunk_size)
            ]
        )

    for step in range(max(len(parts) for parts in fragments)):
        for offset, parts in enumerate(fragments):
            if step < len(parts):
                builder.add(
                    "response.function_call_arguments.delta",
                    item_id=STREAMED_CALLS[offset][0],
                    output_index=first_call_index + offset,
                    delta=parts[step],
                )

    for offset, call in enumerate(STREAMED_CALLS):
        item_id, _, name, arguments = call
        builder.add(
            "response.function_call_arguments.done",
            item_id=item_id,
            output_index=first_call_index + offset,
            name=name,
            arguments=arguments,
        )
        builder.add(
            "response.output_item.done",
            output_index=first_call_index + offset,
            item=_function_call(*call, "completed"),
        )
    return builder, _response(final_output)


def _completed_stream(*, hosted: bool = False) -> tuple[list[Any], Response]:
    builder, final_response = _stream_prefix(hosted=hosted)
    builder.add("response.completed", response=final_response.model_dump())
    return builder.events, final_response


def _text_stream(text: str, response_id: str) -> list[Any]:
    builder = _EventBuilder()
    builder.add(
        "response.output_text.delta",
        item_id="msg_1",
        output_index=0,
        content_index=0,
        delta=text,
        logprobs=[],
    )
    builder.add(
        "response.completed",
        response=_response([_message(text)], response_id=response_id).model_dump(),
    )
    return builder.events


def _sync_client(*streams: list[Any]) -> SimpleNamespace:
    pending = [iter(stream) for stream in streams]
    requests: list[dict[str, Any]] = []

    def create(**kwargs: Any) -> Any:
        requests.append(kwargs)
        return pending.pop(0)

    return SimpleNamespace(responses=SimpleNamespace(create=create), requests=requests)


def _async_client(*streams: list[Any]) -> SimpleNamespace:
    pending = list(streams)
    requests: list[dict[str, Any]] = []

    async def iterate(events: list[Any]) -> AsyncIterator[Any]:
        for event in events:
            yield event

    async def create(**kwargs: Any) -> AsyncIterator[Any]:
        requests.append(kwargs)
        return iterate(pending.pop(0))

    return SimpleNamespace(responses=SimpleNamespace(create=create), requests=requests)


def _build_llm(*, stream: bool = True, tool_search: bool = False) -> OpenAICompletion:
    return OpenAICompletion(
        model="gpt-5.5",
        api="responses",
        api_key="sk-test",
        stream=stream,
        tool_search=tool_search,
    )


async def _stream_once(
    llm: OpenAICompletion,
    mode: str,
    events: list[Any],
    available_functions: dict[str, Any] | None = None,
) -> Any:
    """Run one streamed Responses call through the public sync or async API."""
    if mode == "sync":
        llm._client = _sync_client(events)
        return llm.call(MESSAGES, available_functions=available_functions)
    llm._async_client = _async_client(events)
    return await llm.acall(MESSAGES, available_functions=available_functions)


class _EventLog:
    """Record LLM and tool events emitted while the context is active."""

    def __init__(self) -> None:
        self.events: list[Any] = []

    def of(self, event_type: type) -> list[Any]:
        return [event for event in self.events if isinstance(event, event_type)]


def _record_events() -> tuple[_EventLog, Callable[[], None]]:
    log = _EventLog()
    for event_type in (
        LLMCallCompletedEvent,
        LLMCallFailedEvent,
        ToolUsageStartedEvent,
        ToolUsageFinishedEvent,
        ToolUsageErrorEvent,
    ):

        @crewai_event_bus.on(event_type)
        def _record(_source: Any, event: Any) -> None:
            log.events.append(event)

    return log, wait_for_event_handlers


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
async def test_streamed_calls_are_returned_to_executor_without_available_functions(
    mode: str,
) -> None:
    llm = _build_llm()
    events, final_response = _completed_stream()

    with crewai_event_bus.scoped_handlers():
        log, flush = _record_events()
        result = await _stream_once(llm, mode, events)
        flush()

    assert result == llm._extract_function_calls_from_response(final_response)
    assert result == [
        {"id": call_id, "name": name, "arguments": arguments}
        for _, call_id, name, arguments in STREAMED_CALLS
    ]
    completed = log.of(LLMCallCompletedEvent)
    assert len(completed) == 1
    assert completed[0].call_type is LLMCallType.TOOL_CALL
    assert completed[0].response == result
    assert completed[0].messages == MESSAGES
    assert completed[0].finish_reason == "completed"
    assert completed[0].response_id == "resp_1"


@pytest.mark.parametrize(
    "arguments",
    ['{"city": "Paris"', "null", "[]", '"Paris"', 42, None, {"city": "Paris"}],
    ids=["malformed", "null", "array", "string", "int", "none", "dict"],
)
def test_parse_responses_function_args_only_passes_objects_through(
    arguments: Any,
) -> None:
    parsed = OpenAICompletion._parse_responses_function_args(
        {"id": "call_1", "name": "weather", "arguments": arguments}
    )

    assert parsed == ({"city": "Paris"} if isinstance(arguments, dict) else {})


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
async def test_only_catalog_functions_run(
    mode: str,
) -> None:
    llm = _build_llm()
    events, _ = _completed_stream()
    calls: list[dict[str, Any]] = []

    def weather(**kwargs: Any) -> str:
        calls.append(kwargs)
        return f"sunny in {kwargs['city']}"

    with crewai_event_bus.scoped_handlers():
        log, flush = _record_events()
        result = await _stream_once(
            llm, mode, events, available_functions={"weather": weather}
        )
        flush()

    assert result == "sunny in Paris"
    assert calls == [{"city": "Paris"}]
    assert [event.tool_name for event in log.of(ToolUsageStartedEvent)] == ["weather"]
    finished = log.of(ToolUsageFinishedEvent)
    assert [event.output for event in finished] == ["sunny in Paris"]
    tool_completions = [
        event
        for event in log.of(LLMCallCompletedEvent)
        if event.call_type is LLMCallType.TOOL_CALL
    ]
    assert [event.response for event in tool_completions] == ["sunny in Paris"]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
async def test_tool_failure_emits_failure_events(mode: str) -> None:
    llm = _build_llm()
    events, _ = _completed_stream()

    def lookup(**_kwargs: Any) -> str:
        raise RuntimeError("lookup unavailable")

    with crewai_event_bus.scoped_handlers():
        log, flush = _record_events()
        await _stream_once(llm, mode, events, available_functions={"lookup": lookup})
        flush()

    errors = log.of(ToolUsageErrorEvent)
    assert [event.tool_name for event in errors] == ["lookup"]
    assert "lookup unavailable" in errors[0].error
    assert any(
        "lookup unavailable" in event.error for event in log.of(LLMCallFailedEvent)
    )
    assert log.of(ToolUsageFinishedEvent) == []


def _failed_mid_arguments() -> list[Any]:
    builder, _ = _stream_prefix()
    del builder.events[-4:]
    builder.add(
        "response.failed",
        response=_response(
            [],
            status="failed",
            error={"code": "server_error", "message": "stream broke"},
        ).model_dump(),
    )
    return builder.events


def _incomplete_mid_arguments() -> list[Any]:
    builder, _ = _stream_prefix()
    del builder.events[-4:]
    builder.add(
        "response.incomplete",
        response=_response(
            [],
            status="incomplete",
            incomplete_details={"reason": "max_output_tokens"},
        ).model_dump(),
    )
    return builder.events


def _incomplete_after_completed_call() -> list[Any]:
    builder, _ = _stream_prefix()
    del builder.events[-2:]
    builder.add(
        "response.incomplete",
        response=_response(
            [],
            status="incomplete",
            incomplete_details={"reason": "max_output_tokens"},
        ).model_dump(),
    )
    return builder.events


def _truncated_without_terminal() -> list[Any]:
    builder, _ = _stream_prefix()
    del builder.events[-4:]
    return builder.events


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    ("make_events", "error"),
    [
        (_failed_mid_arguments, "stream broke"),
        (_incomplete_mid_arguments, "status: incomplete, reason: max_output_tokens"),
        (_incomplete_after_completed_call, "status: incomplete"),
        (_truncated_without_terminal, "no terminal event received"),
    ],
    ids=["failed", "incomplete", "incomplete-after-done", "truncated"],
)
async def test_unfinished_stream_never_runs_calls(
    mode: str, make_events: Callable[[], list[Any]], error: str
) -> None:
    llm = _build_llm()
    ran: list[str] = []

    def record(name: str) -> Callable[..., str]:
        def run(**_kwargs: Any) -> str:
            ran.append(name)
            return name

        return run

    available = {"lookup": record("lookup"), "weather": record("weather")}
    events = make_events()

    with crewai_event_bus.scoped_handlers():
        log, flush = _record_events()
        with pytest.raises(RuntimeError, match=error):
            await _stream_once(llm, mode, events, available_functions=available)
        flush()

    assert ran == []
    assert log.of(ToolUsageStartedEvent) == []
    assert len(log.of(LLMCallFailedEvent)) == 1
    assert log.of(LLMCallCompletedEvent) == []


class LookupTool(BaseTool):
    name: str = "lookup"
    description: str = "Look up a value."
    calls: list[str] = Field(default_factory=list)

    def _run(self, query: str = "default") -> str:
        self.calls.append(query)
        return f"value:{query}"


class WeatherTool(BaseTool):
    name: str = "weather"
    description: str = "Report the weather."
    calls: list[str] = Field(default_factory=list)

    def _run(self, city: str = "nowhere") -> str:
        self.calls.append(city)
        return f"sunny in {city}"


def test_crew_round_trips_streamed_calls_with_matching_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events, _ = _completed_stream()
    client = _sync_client(events, _text_stream("Done", "resp_2"))
    monkeypatch.setattr(OpenAICompletion, "_build_sync_client", lambda _self: client)
    lookup, weather = LookupTool(), WeatherTool()
    agent = Agent(
        role="Tester",
        goal="Look up values",
        backstory="Tests streamed tool calls",
        llm=_build_llm(),
        tools=[lookup, weather],
        max_retry_limit=0,
        cache=False,
        verbose=False,
    )
    task = Task(description="Look up hello", expected_output="A value", agent=agent)

    result = Crew(agents=[agent], tasks=[task], cache=False, verbose=False).kickoff()

    assert result.raw == "Done"
    assert lookup.calls == ["hello"]
    assert weather.calls == ["Paris"]
    assert len(client.requests) == 2
    assert all(request["stream"] is True for request in client.requests)
    followup = client.requests[1]["input"]
    calls = [item for item in followup if item.get("type") == "function_call"]
    outputs = [item for item in followup if item.get("type") == "function_call_output"]
    assert [item["call_id"] for item in calls] == ["call_lookup", "call_weather"]
    assert [item["call_id"] for item in outputs] == ["call_lookup", "call_weather"]
    assert [item["output"] for item in outputs] == ["value:hello", "sunny in Paris"]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
async def test_completed_response_output_wins_over_missing_done_event(
    mode: str,
) -> None:
    """A call whose done event was lost is still taken from the final response."""
    llm = _build_llm()
    builder, final_response = _stream_prefix()
    del builder.events[-1]
    builder.add("response.completed", response=final_response.model_dump())

    result = await _stream_once(llm, mode, builder.events)

    assert result == llm._extract_function_calls_from_response(final_response)
    assert [call["id"] for call in result] == ["call_lookup", "call_weather"]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
async def test_completed_response_without_streamed_calls_raises(mode: str) -> None:
    """A started call missing from response.completed is an error, not ``""``."""
    llm = _build_llm()
    builder, _ = _stream_prefix()
    builder.add("response.completed", response=_response([]).model_dump())
    ran: list[dict[str, Any]] = []

    def lookup(**kwargs: Any) -> str:
        ran.append(kwargs)
        return "value"

    with crewai_event_bus.scoped_handlers():
        log, flush = _record_events()
        with pytest.raises(RuntimeError, match="carried no function calls"):
            await _stream_once(
                llm, mode, builder.events, available_functions={"lookup": lookup}
            )
        flush()

    assert ran == []
    assert log.of(LLMCallCompletedEvent) == []
    assert len(log.of(LLMCallFailedEvent)) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
async def test_incomplete_text_stream_returns_partial_text(mode: str) -> None:
    """Without a function call, ``incomplete`` keeps the text streamed so far."""
    llm = _build_llm()
    builder = _EventBuilder()
    builder.add(
        "response.output_text.delta",
        item_id="msg_1",
        output_index=0,
        content_index=0,
        delta="partial",
        logprobs=[],
    )
    builder.add(
        "response.incomplete",
        response=_response(
            [],
            status="incomplete",
            incomplete_details={"reason": "max_output_tokens"},
        ).model_dump(),
    )

    with crewai_event_bus.scoped_handlers():
        log, flush = _record_events()
        result = await _stream_once(llm, mode, builder.events)
        flush()

    assert result == "partial"
    completed = log.of(LLMCallCompletedEvent)
    assert [event.response for event in completed] == ["partial"]
    assert completed[0].call_type is LLMCallType.LLM_CALL


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
async def test_parse_tool_outputs_does_not_bypass_incomplete_stream_check(
    mode: str,
) -> None:
    llm = OpenAICompletion(
        model="gpt-5.5",
        api="responses",
        api_key="sk-test",
        stream=True,
        parse_tool_outputs=True,
    )

    with crewai_event_bus.scoped_handlers():
        log, flush = _record_events()
        with pytest.raises(RuntimeError, match="before response.completed"):
            await _stream_once(llm, mode, _incomplete_mid_arguments())
        flush()

    assert log.of(LLMCallCompletedEvent) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
async def test_discovered_calls_skip_hosted_search_items(mode: str) -> None:
    llm = _build_llm(tool_search=True)
    events, final_response = _completed_stream(hosted=True)

    result = await _stream_once(llm, mode, events)

    assert result == llm._extract_function_calls_from_response(final_response)
    assert [call["name"] for call in result] == ["lookup", "weather"]


@pytest.mark.asyncio
async def test_async_streamed_tools_are_awaited() -> None:
    llm = _build_llm(tool_search=True)
    events, _ = _completed_stream(hosted=True)
    calls: list[dict[str, Any]] = []

    async def weather(**kwargs: Any) -> str:
        calls.append(kwargs)
        return f"sunny in {kwargs['city']}"

    with crewai_event_bus.scoped_handlers():
        log, flush = _record_events()
        result = await _stream_once(
            llm, "async", events, available_functions={"weather": weather}
        )
        flush()

    assert result == "sunny in Paris"
    assert calls == [{"city": "Paris"}]
    assert [event.output for event in log.of(ToolUsageFinishedEvent)] == [
        "sunny in Paris"
    ]


@pytest.mark.asyncio
async def test_async_streamed_tool_failure_emits_failure_events() -> None:
    llm = _build_llm(tool_search=True)
    events, _ = _completed_stream(hosted=True)

    async def lookup(**_kwargs: Any) -> str:
        raise RuntimeError("lookup unavailable")

    with crewai_event_bus.scoped_handlers():
        log, flush = _record_events()
        await _stream_once(llm, "async", events, available_functions={"lookup": lookup})
        flush()

    errors = log.of(ToolUsageErrorEvent)
    assert [event.tool_name for event in errors] == ["lookup"]
    assert "lookup unavailable" in errors[0].error
    assert log.of(ToolUsageFinishedEvent) == []


@pytest.mark.asyncio
async def test_async_non_streaming_responses_awaits_discovered_tool() -> None:
    llm = _build_llm(stream=False, tool_search=True)
    _, final_response = _completed_stream(hosted=True)

    async def create(**_kwargs: Any) -> Response:
        return final_response

    async def lookup(query: str) -> str:
        return f"value:{query}"

    llm._async_client = SimpleNamespace(responses=SimpleNamespace(create=create))

    result = await llm.acall(MESSAGES, available_functions={"lookup": lookup})

    assert result == "value:hello"


async def _call_non_streaming(
    llm: OpenAICompletion,
    mode: str,
    response: Response,
    *,
    available_functions: dict[str, Any] | None = None,
) -> Any:
    if mode == "sync":
        llm._client = SimpleNamespace(
            responses=SimpleNamespace(create=lambda **_kwargs: response)
        )
        return llm.call(MESSAGES, available_functions=available_functions)

    async def create(**_kwargs: Any) -> Response:
        return response

    llm._async_client = SimpleNamespace(responses=SimpleNamespace(create=create))
    return await llm.acall(MESSAGES, available_functions=available_functions)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    ("response_status", "item_status", "arguments", "incomplete_details", "error"),
    [
        (
            "incomplete",
            "incomplete",
            '{"city":"Par',
            {"reason": "max_output_tokens"},
            "status: incomplete, reason: max_output_tokens",
        ),
        (
            "incomplete",
            "incomplete",
            '{"city":"Paris"}',
            {"reason": "max_output_tokens"},
            "status: incomplete, reason: max_output_tokens",
        ),
        (
            "incomplete",
            "completed",
            '{"city":"Paris"}',
            {"reason": "max_output_tokens"},
            "status: incomplete, reason: max_output_tokens",
        ),
        (
            "completed",
            "incomplete",
            '{"city":"Par',
            None,
            "function call 'forecast' did not complete.*status: incomplete",
        ),
        (
            "completed",
            "in_progress",
            '{"city":"Paris"}',
            None,
            "function call 'forecast' did not complete.*status: in_progress",
        ),
    ],
    ids=[
        "cutoff-args",
        "incomplete-valid-json",
        "incomplete-response-after-completed-call",
        "incomplete-item-in-completed-response",
        "in-progress-item-in-completed-response",
    ],
)
async def test_non_streaming_incomplete_function_call_never_executes(
    mode: str,
    response_status: str,
    item_status: str,
    arguments: str,
    incomplete_details: dict[str, str] | None,
    error: str,
) -> None:
    llm = _build_llm(stream=False)
    llm.auto_chain = True
    llm._last_response_id = "resp_prev"
    ran: list[str] = []

    def forecast(city: str = "London") -> str:
        ran.append(city)
        return f"forecast for {city}"

    response = _response(
        [_function_call("fc_1", "call_1", "forecast", arguments, item_status)],
        response_id="resp_incomplete",
        status=response_status,
        incomplete_details=incomplete_details,
        usage={
            "input_tokens": 11,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": 7,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 18,
        },
    )

    with crewai_event_bus.scoped_handlers():
        log, flush = _record_events()
        with pytest.raises(RuntimeError, match=error):
            await _call_non_streaming(
                llm, mode, response, available_functions={"forecast": forecast}
            )
        flush()

    assert ran == []
    assert llm._last_response_id == "resp_prev"
    usage = llm.get_token_usage_summary()
    assert usage.prompt_tokens == 11
    assert usage.completion_tokens == 7
    assert usage.total_tokens == 18
    assert usage.successful_requests == 1
    assert log.of(ToolUsageStartedEvent) == []
    assert log.of(LLMCallCompletedEvent) == []
    assert log.of(LLMCallFailedEvent)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
async def test_non_streaming_incomplete_function_call_raises_without_available_functions(
    mode: str,
) -> None:
    llm = _build_llm(stream=False)
    response = _response(
        [_function_call("fc_1", "call_1", "forecast", '{"city":"Par', "incomplete")],
        status="incomplete",
        incomplete_details={"reason": "max_output_tokens"},
    )

    with crewai_event_bus.scoped_handlers():
        log, flush = _record_events()
        with pytest.raises(
            RuntimeError, match="status: incomplete, reason: max_output_tokens"
        ):
            await _call_non_streaming(llm, mode, response)
        flush()

    assert log.of(LLMCallCompletedEvent) == []
    assert log.of(LLMCallFailedEvent)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
async def test_non_streaming_parse_tool_outputs_does_not_bypass_incomplete_check(
    mode: str,
) -> None:
    llm = OpenAICompletion(
        model="gpt-5.5",
        api="responses",
        api_key="sk-test",
        stream=False,
        parse_tool_outputs=True,
    )
    response = _response(
        [_function_call("fc_1", "call_1", "forecast", '{"city":"Par', "incomplete")],
        status="incomplete",
        incomplete_details={"reason": "max_output_tokens"},
    )

    with crewai_event_bus.scoped_handlers():
        log, flush = _record_events()
        with pytest.raises(
            RuntimeError, match="status: incomplete, reason: max_output_tokens"
        ):
            await _call_non_streaming(llm, mode, response)
        flush()

    assert log.of(LLMCallCompletedEvent) == []
    assert log.of(LLMCallFailedEvent)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
async def test_non_streaming_completed_function_call_executes(mode: str) -> None:
    llm = _build_llm(stream=False)

    def forecast(city: str = "London") -> str:
        return f"forecast for {city}"

    response = _response(
        [_function_call("fc_1", "call_1", "forecast", '{"city":"Paris"}', "completed")],
        status="completed",
    )

    result = await _call_non_streaming(
        llm, mode, response, available_functions={"forecast": forecast}
    )

    assert result == "forecast for Paris"


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
async def test_non_streaming_incomplete_text_response_returns_partial_text(
    mode: str,
) -> None:
    llm = _build_llm(stream=False)
    response = _response(
        [_message("partial answer")],
        status="incomplete",
        incomplete_details={"reason": "max_output_tokens"},
    )

    result = await _call_non_streaming(llm, mode, response)

    assert result == "partial answer"


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
async def test_streamed_completed_response_with_incomplete_call_item_raises(
    mode: str,
) -> None:
    llm = _build_llm()
    llm.auto_chain = True
    llm._last_response_id = "resp_prev"
    llm.auto_chain_reasoning = True
    prev_reasoning = [{"id": "rs_prev", "type": "reasoning", "summary": []}]
    llm._last_reasoning_items = prev_reasoning
    builder = _EventBuilder()
    bad_reasoning = {"id": "rs_bad", "type": "reasoning", "summary": []}
    incomplete_call = _function_call(
        "fc_1", "call_1", "forecast", '{"city":"Par', "incomplete"
    )
    builder.add(
        "response.created",
        response=_response([], response_id="resp_bad", status="in_progress").model_dump(),
    )
    builder.add(
        "response.output_item.added",
        output_index=0,
        item=_function_call("fc_1", "call_1", "forecast", "", "in_progress"),
    )
    builder.add(
        "response.completed",
        response=_response(
            [bad_reasoning, incomplete_call],
            response_id="resp_bad",
            status="completed",
        ).model_dump(),
    )
    ran: list[str] = []

    def forecast(city: str = "London") -> str:
        ran.append(city)
        return f"forecast for {city}"

    followup_events = _text_stream("Recovered", "resp_ok")
    if mode == "sync":
        client = _sync_client(builder.events, followup_events)
        llm._client = client
        with pytest.raises(
            RuntimeError, match="function call 'forecast' did not complete"
        ):
            llm.call(MESSAGES, available_functions={"forecast": forecast})
    else:
        client = _async_client(builder.events, followup_events)
        llm._async_client = client
        with pytest.raises(
            RuntimeError, match="function call 'forecast' did not complete"
        ):
            await llm.acall(MESSAGES, available_functions={"forecast": forecast})

    assert ran == []
    assert llm._last_response_id == "resp_prev"
    assert llm._last_reasoning_items == prev_reasoning

    followup = (
        llm.call(MESSAGES) if mode == "sync" else await llm.acall(MESSAGES)
    )
    assert followup == "Recovered"
    assert client.requests[1]["previous_response_id"] == "resp_prev"
    assert llm._last_response_id == "resp_ok"
