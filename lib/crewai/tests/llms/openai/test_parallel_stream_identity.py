"""Exercise parallel tool calls through the OpenAI SDK without network access."""

import json
from typing import Any

import httpx
import pytest
from openai import AsyncOpenAI, OpenAI

from crewai.llms.providers.openai.completion import OpenAICompletion


@pytest.mark.parametrize("async_mode", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    "indices",
    [(None, None), (0, 0), (0, 1), (None, 1)],
    ids=["omitted", "reused", "standard", "late-index"],
)
@pytest.mark.asyncio
async def test_parallel_tool_arguments(
    indices: tuple[int | None, int | None], async_mode: bool
) -> None:
    first, second = indices
    fragments = [
        (first, "left", "lookup", '{"code":'),
        (second, "right", "lookup", '{"code":'),
        (0 if indices == (None, 1) else first, "left", None, '"A"}'),
        (second, "right" if first == second else None, None, '"B"}'),
    ]
    events = []
    for index, call_id, name, args in fragments:
        call: dict[str, Any] = {"function": {"arguments": args}}
        if index is not None:
            call["index"] = index
        if call_id:
            call.update(id=call_id, type="function")
        if name:
            call["function"]["name"] = name
        event = {
            "id": "chatcmpl-test",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gpt-4o",
            "choices": [{"index": 0, "delta": {"tool_calls": [call]}}],
        }
        events.append(f"data: {json.dumps(event)}\n\n")

    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content="".join(events) + "data: [DONE]\n\n",
        )

    llm = OpenAICompletion(model="gpt-4o", api_key="test-key", stream=True)
    transport = httpx.MockTransport(respond)
    if async_mode:
        async with httpx.AsyncClient(transport=transport) as client:
            llm._async_client = AsyncOpenAI(api_key="test-key", http_client=client)
            result = await llm.acall("Look up both codes")
    else:
        with httpx.Client(transport=transport) as sync_client:
            llm._client = OpenAI(api_key="test-key", http_client=sync_client)
            result = llm.call("Look up both codes")

    assert isinstance(result, list)
    assert [
        (item["id"], item["function"]["name"], item["function"]["arguments"])
        for item in result
    ] == [
        ("left", "lookup", '{"code":"A"}'),
        ("right", "lookup", '{"code":"B"}'),
    ]
