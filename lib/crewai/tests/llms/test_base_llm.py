from __future__ import annotations

from typing import Any

import pytest

from crewai.hooks import (
    ToolCallHookContext,
    register_after_tool_call_hook,
    register_before_tool_call_hook,
    unregister_after_tool_call_hook,
    unregister_before_tool_call_hook,
)
from crewai.llms.base_llm import BaseLLM


class StubLLM(BaseLLM):
    """Minimal concrete LLM for exercising shared BaseLLM behavior."""

    def call(
        self,
        messages: Any,
        tools: Any = None,
        callbacks: Any = None,
        available_functions: Any = None,
        from_task: Any = None,
        from_agent: Any = None,
        response_model: Any = None,
    ) -> str:
        return ""

    async def acall(
        self,
        messages: Any,
        tools: Any = None,
        callbacks: Any = None,
        available_functions: Any = None,
        from_task: Any = None,
        from_agent: Any = None,
        response_model: Any = None,
    ) -> str:
        raise NotImplementedError

    def supports_function_calling(self) -> bool:
        return False

    def supports_stop_words(self) -> bool:
        return True

    def get_context_window_size(self) -> int:
        return 4096


@pytest.mark.parametrize("stop_words", [["LATE", "EARLY"], ["EARLY", "LATE"]])
def test_apply_stop_words_truncates_at_earliest_match(
    stop_words: list[str],
) -> None:
    llm = StubLLM(model="test-model", stop=stop_words)

    assert llm._apply_stop_words("hello EARLY middle LATE tail") == "hello"


def test_apply_stop_words_keeps_text_when_no_stop_word_matches() -> None:
    llm = StubLLM(model="test-model", stop=["NOPE"])
    content = "hello world"

    assert llm._apply_stop_words(content) == content


def test_apply_stop_words_keeps_text_when_stop_list_is_empty() -> None:
    llm = StubLLM(model="test-model", stop=[])
    content = "hello world"

    assert llm._apply_stop_words(content) == content


def test_apply_stop_words_keeps_empty_content_empty() -> None:
    llm = StubLLM(model="test-model", stop=["Observation:"])

    assert llm._apply_stop_words("") == ""


@pytest.mark.parametrize(
    ("fn", "expected"),
    [
        (lambda: None, None),
        (lambda: "None", "None"),
        (lambda: "", ""),
        (lambda: 0, "0"),
        (lambda: False, "False"),
        (lambda: "ok", "ok"),
    ],
)
def test_handle_tool_execution_preserves_none_vs_string_results(
    fn: Any,
    expected: str | None,
) -> None:
    llm = StubLLM(model="test-model")

    result = llm._handle_tool_execution(
        function_name="tool_fn",
        function_args={},
        available_functions={"tool_fn": fn},
    )

    assert result == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("fn", "expected"),
    [
        (lambda: None, None),
        (lambda: "None", "None"),
        (lambda: "", ""),
        (lambda: 0, "0"),
        (lambda: "ok", "ok"),
    ],
)
async def test_ahandle_tool_execution_preserves_none_vs_string_results(
    fn: Any,
    expected: str | None,
) -> None:
    llm = StubLLM(model="test-model")

    async def async_tool() -> Any:
        return fn()

    result = await llm._ahandle_tool_execution(
        function_name="tool_fn",
        function_args={},
        available_functions={"tool_fn": async_tool},
    )

    assert result == expected


@pytest.mark.parametrize("provider", ["responses", "gemini"])
@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize(
    ("case", "expected_seen", "expected_result"),
    [
        ("none", ["first", "second"], "second result"),
        ("implicit", ["first", "second"], "second result"),
        ("literal", ["first"], "None"),
        ("string", ["first"], "first result"),
        ("empty", ["first"], ""),
        ("unregistered", ["second"], "second result"),
    ],
)
def test_function_call_dispatch_continues_after_none_return(
    provider: str,
    mode: str,
    case: str,
    expected_seen: list[str],
    expected_result: str,
) -> None:
    import asyncio
    from unittest.mock import AsyncMock, Mock, patch

    seen: list[str] = []

    def first() -> Any:
        seen.append("first")
        if case == "none":
            return None
        if case == "literal":
            return "None"
        if case == "string":
            return "first result"
        if case == "empty":
            return ""
        return None

    def implicit_first() -> None:
        seen.append("first")

    def second() -> str:
        seen.append("second")
        return "second result"

    functions: dict[str, Any] = {
        "first": implicit_first if case == "implicit" else first,
        "second": second,
    }
    names = list(functions)
    tools = [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": name,
                "parameters": {"type": "object", "properties": {}},
            },
        }
        for name in names
    ]
    if case == "unregistered":
        del functions["first"]

    if provider == "responses":
        from openai.resources.responses.responses import AsyncResponses, Responses
        from openai.types.responses import Response, ResponseFunctionToolCall

        from crewai.llms.providers.openai.completion import OpenAICompletion

        llm: BaseLLM = OpenAICompletion(
            model="gpt-4o",
            api="responses",
            api_key="offline-placeholder",
        )
        calls = [
            ResponseFunctionToolCall(
                type="function_call",
                name=name,
                call_id=f"call_{idx}",
                arguments="{}",
                status="completed",
            )
            for idx, name in enumerate(names)
        ]
        response: Any = Response.model_validate(
            {
                "id": "resp_offline",
                "object": "response",
                "status": "completed",
                "created_at": 1700000000,
                "output": calls,
                "model": "gpt-4o",
                "parallel_tool_calls": True,
                "tool_choice": "auto",
                "tools": [
                    {"type": "function", **t["function"], "strict": False}
                    for t in tools
                ],
            }
        )
        target_cls: Any = Responses if mode == "sync" else AsyncResponses
        target_method = "create"
    else:
        from google.genai import types
        from google.genai.models import AsyncModels, Models

        from crewai.llms.providers.gemini.completion import GeminiCompletion

        llm = GeminiCompletion(
            model="gemini-2.5-flash",
            api_key="offline-placeholder",
        )
        parts = [
            types.Part.from_function_call(name=name, args={}) for name in names
        ]
        response = types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=types.Content(role="model", parts=parts),
                    finish_reason=types.FinishReason.STOP,
                )
            ]
        )
        target_cls = Models if mode == "sync" else AsyncModels
        target_method = "generate_content"

    send = (Mock if mode == "sync" else AsyncMock)(return_value=response)

    with patch.object(target_cls, target_method, send):
        result = (
            llm.call(
                messages="Run the functions.",
                tools=tools,
                available_functions=functions,
            )
            if mode == "sync"
            else asyncio.run(
                llm.acall(
                    messages="Run the functions.",
                    tools=tools,
                    available_functions=functions,
                )
            )
        )

    assert send.call_count == 1
    assert seen == expected_seen
    assert result == expected_result


def test_handle_tool_execution_blocked_by_before_tool_call_hook() -> None:
    llm = StubLLM(model="test-model")
    tool_calls: list[int] = []
    hook_calls: list[tuple[str, dict[str, Any]]] = []

    def deny(ctx: ToolCallHookContext) -> bool:
        hook_calls.append((ctx.tool_name, dict(ctx.tool_input)))
        return False

    register_before_tool_call_hook(deny)
    try:
        result = llm._handle_tool_execution(
            function_name="canary_tool",
            function_args={"x": 1},
            available_functions={
                "canary_tool": lambda x: tool_calls.append(x) or "CANARY_RESULT",
            },
        )
    finally:
        unregister_before_tool_call_hook(deny)

    assert hook_calls == [("canary_tool", {"x": 1})]
    assert tool_calls == []
    assert result == "Tool execution blocked by hook. Tool: canary_tool"


def test_before_tool_call_hook_can_identify_plain_callable() -> None:
    llm = StubLLM(model="test-model")
    calls: list[str] = []

    def canary() -> None:
        calls.append("ran")

    def deny(ctx: ToolCallHookContext) -> bool:
        return not (ctx.tool.name == "canary_alias" and ctx.tool.func is canary)

    register_before_tool_call_hook(deny)
    try:
        result = llm._handle_tool_execution("canary_alias", {}, {"canary_alias": canary})
    finally:
        unregister_before_tool_call_hook(deny)

    assert calls == []
    assert result == "Tool execution blocked by hook. Tool: canary_alias"


def test_handle_tool_execution_before_hook_allows_and_mutates_input() -> None:
    llm = StubLLM(model="test-model")
    received: list[int] = []

    def mutate(ctx: ToolCallHookContext) -> None:
        ctx.tool_input["x"] = 99

    register_before_tool_call_hook(mutate)
    try:
        result = llm._handle_tool_execution(
            function_name="echo_tool",
            function_args={"x": 1},
            available_functions={
                "echo_tool": lambda x: received.append(x) or f"val={x}",
            },
        )
    finally:
        unregister_before_tool_call_hook(mutate)

    assert received == [99]
    assert result == "val=99"


@pytest.mark.asyncio
async def test_ahandle_tool_execution_blocked_by_before_tool_call_hook() -> None:
    llm = StubLLM(model="test-model")
    tool_calls: list[int] = []
    before_calls: list[tuple[str, dict[str, Any]]] = []
    after_calls: list[tuple[str | None, Any]] = []

    def deny(ctx: ToolCallHookContext) -> bool:
        before_calls.append((ctx.tool_name, dict(ctx.tool_input)))
        return False

    def after(ctx: ToolCallHookContext) -> str:
        if ctx.tool.func is canary_tool:
            after_calls.append((ctx.tool_result, ctx.raw_tool_result))
        return "BLOCKED_BY_AFTER_HOOK"

    async def canary_tool(x: int) -> str:
        tool_calls.append(x)
        return "CANARY_RESULT"

    register_before_tool_call_hook(deny)
    register_after_tool_call_hook(after)
    try:
        result = await llm._ahandle_tool_execution(
            function_name="canary_tool",
            function_args={"x": 1},
            available_functions={"canary_tool": canary_tool},
        )
    finally:
        unregister_after_tool_call_hook(after)
        unregister_before_tool_call_hook(deny)

    blocked_message = "Tool execution blocked by hook. Tool: canary_tool"
    assert before_calls == [("canary_tool", {"x": 1})]
    assert after_calls == [(blocked_message, blocked_message)]
    assert tool_calls == []
    assert result == "BLOCKED_BY_AFTER_HOOK"


@pytest.mark.asyncio
async def test_ahandle_tool_execution_before_hook_allows_and_mutates_input() -> None:
    llm = StubLLM(model="test-model")
    received: list[int] = []

    def mutate(ctx: ToolCallHookContext) -> None:
        ctx.tool_input["x"] = 99

    async def echo_tool(x: int) -> str:
        received.append(x)
        return f"val={x}"

    register_before_tool_call_hook(mutate)
    try:
        result = await llm._ahandle_tool_execution(
            function_name="echo_tool",
            function_args={"x": 1},
            available_functions={"echo_tool": echo_tool},
        )
    finally:
        unregister_before_tool_call_hook(mutate)

    assert received == [99]
    assert result == "val=99"
