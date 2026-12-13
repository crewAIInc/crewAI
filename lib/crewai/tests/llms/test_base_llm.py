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
