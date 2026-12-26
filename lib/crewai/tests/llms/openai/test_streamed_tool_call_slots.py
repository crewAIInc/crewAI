import json
from typing import Any

from crewai.llms.providers.openai.completion import OpenAICompletion
import httpx
from openai import AsyncOpenAI, OpenAI
import pytest


def _delta(
    index: int | None = None,
    call_id: str | None = None,
    name: str | None = None,
    arguments: str | None = None,
) -> dict[str, Any]:
    function = {
        key: value
        for key, value in (("name", name), ("arguments", arguments))
        if value is not None
    }
    delta: dict[str, Any] = {"function": function}
    if index is not None:
        delta["index"] = index
    if call_id is not None:
        delta["id"] = call_id
        delta["type"] = "function"
    return delta


def _transport(deltas: list[dict[str, Any]]) -> httpx.MockTransport:
    chunks = [
        {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "test-model",
            "choices": [
                {"index": 0, "delta": {"tool_calls": [delta]}, "finish_reason": None}
            ],
        }
        for delta in deltas
    ]
    body = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
    body += "data: [DONE]\n\n"
    return httpx.MockTransport(
        lambda request: httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=body
        )
    )


def _llm() -> OpenAICompletion:
    return OpenAICompletion(model="gpt-4o", api_key="test-key", stream=True)


def _summary(result: Any) -> list[tuple[str, str, str]]:
    return [
        (call["id"], call["function"]["name"], call["function"]["arguments"])
        for call in result
    ]


TWO_CALLS = [
    ("call_a", "get_weather", '{"city":"Paris"}'),
    ("call_b", "get_time", '{"zone":"CET"}'),
]

CASES = {
    "no_index_whole_calls": (
        [
            _delta(None, "call_a", "get_weather", '{"city":"Paris"}'),
            _delta(None, "call_b", "get_time", '{"zone":"CET"}'),
        ],
        TWO_CALLS,
    ),
    "reused_index_whole_calls": (
        [
            _delta(0, "call_a", "get_weather", '{"city":"Paris"}'),
            _delta(0, "call_b", "get_time", '{"zone":"CET"}'),
        ],
        TWO_CALLS,
    ),
    "reused_index_split_arguments": (
        [
            _delta(0, "call_a", "get_weather", '{"city":'),
            _delta(0, arguments='"Paris"}'),
            _delta(0, "call_b", "get_time", '{"zone":'),
            _delta(0, arguments='"CET"}'),
        ],
        TWO_CALLS,
    ),
    "no_index_split_arguments_repeating_id": (
        [
            _delta(None, "call_a", "get_weather", '{"city":'),
            _delta(None, "call_b", "get_time", '{"zone":'),
            _delta(None, "call_a", arguments='"Paris"}'),
            _delta(None, "call_b", arguments='"CET"}'),
        ],
        TWO_CALLS,
    ),
    "interleaved_distinct_indexes": (
        [
            _delta(0, "call_a", "get_weather", '{"city":'),
            _delta(1, "call_b", "get_time", '{"zone":'),
            _delta(0, arguments='"Paris"}'),
            _delta(1, arguments='"CET"}'),
        ],
        TWO_CALLS,
    ),
    "new_index_after_reused_index": (
        [
            _delta(0, "call_a", "get_weather", '{"city":"Paris"}'),
            _delta(0, "call_b", "get_time", '{"zone":"CET"}'),
            _delta(1, "call_c", "get_date", "{}"),
        ],
        [*TWO_CALLS, ("call_c", "get_date", "{}")],
    ),
    "new_id_on_argument_fragment": (
        [
            _delta(0, "call_a", "get_weather", '{"city":'),
            _delta(0, "chunk_2", arguments='"Paris"}'),
        ],
        TWO_CALLS[:1],
    ),
    "id_arrives_after_arguments": (
        [
            _delta(None, name="get_weather", arguments='{"city":'),
            _delta(None, "call_a", arguments='"Paris"}'),
        ],
        TWO_CALLS[:1],
    ),
}


@pytest.mark.parametrize(("deltas", "expected"), CASES.values(), ids=CASES.keys())
def test_streamed_tool_calls_stay_separate(
    deltas: list[dict[str, Any]], expected: list[tuple[str, str, str]]
) -> None:
    llm = _llm()
    with httpx.Client(transport=_transport(deltas)) as http_client:
        llm._client = OpenAI(api_key="test-key", http_client=http_client)
        result = llm.call("hi")

    assert _summary(result) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(("deltas", "expected"), CASES.values(), ids=CASES.keys())
async def test_async_streamed_tool_calls_stay_separate(
    deltas: list[dict[str, Any]], expected: list[tuple[str, str, str]]
) -> None:
    llm = _llm()
    async with httpx.AsyncClient(transport=_transport(deltas)) as http_client:
        llm._async_client = AsyncOpenAI(api_key="test-key", http_client=http_client)
        result = await llm.acall("hi")

    assert _summary(result) == expected
