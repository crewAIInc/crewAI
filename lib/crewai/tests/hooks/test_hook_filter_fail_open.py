"""Regression tests for hook ``agents=`` / ``tools=`` filters failing open (#9671)."""

from types import SimpleNamespace
from unittest.mock import Mock

from crewai.hooks import (
    before_llm_call,
    before_tool_call,
    get_before_llm_call_hooks,
    get_before_tool_call_hooks,
)
from crewai.hooks.dispatch import InterceptionPoint, on
from crewai.hooks.llm_hooks import LLMCallHookContext
from crewai.hooks.tool_hooks import ToolCallHookContext


def _agent(role: str) -> SimpleNamespace:
    return SimpleNamespace(role=role)


def test_agent_scoped_llm_hook_skips_context_without_agent() -> None:
    seen: list[str] = []

    @before_llm_call(agents=["Researcher"])
    def researcher_only(context: LLMCallHookContext) -> None:
        seen.append("called")

    hook = get_before_llm_call_hooks()[-1]
    hook(LLMCallHookContext(executor=None, messages=[], agent=None))
    assert seen == []

    hook(LLMCallHookContext(executor=None, messages=[], agent=_agent("Writer")))
    assert seen == []

    hook(LLMCallHookContext(executor=None, messages=[], agent=_agent("Researcher")))
    assert seen == ["called"]


def test_agent_scoped_llm_hook_uses_standalone_executor_role() -> None:
    seen: list[str] = []

    @before_llm_call(agents=["Solo"])
    def solo_only(context: LLMCallHookContext) -> None:
        seen.append("called")

    hook = get_before_llm_call_hooks()[-1]
    executor = SimpleNamespace(role="Solo")
    hook(LLMCallHookContext(executor=None, messages=[], agent=None))
    assert seen == []

    ctx = LLMCallHookContext(executor=None, messages=[], agent=None)
    ctx.executor = executor  # type: ignore[assignment]
    hook(ctx)
    assert seen == ["called"]


def test_empty_tool_allowlist_matches_nothing() -> None:
    seen: list[str | None] = []

    @before_tool_call(tools=[])
    def empty_allowlist(context: ToolCallHookContext) -> None:
        seen.append(context.tool_name)

    hook = get_before_tool_call_hooks()[-1]
    hook(ToolCallHookContext(tool_name="delete_file", tool_input={}, tool=Mock()))
    assert seen == []


def test_empty_agent_allowlist_matches_nothing() -> None:
    seen: list[str] = []

    @before_llm_call(agents=[])
    def empty_agents(context: LLMCallHookContext) -> None:
        seen.append("called")

    hook = get_before_llm_call_hooks()[-1]
    hook(LLMCallHookContext(executor=None, messages=[], agent=_agent("Researcher")))
    assert seen == []


def test_tool_scoped_hook_skips_context_without_tool_name() -> None:
    seen: list[str] = []

    @before_tool_call(tools=["delete_file"])
    def delete_only(context: ToolCallHookContext) -> None:
        seen.append("called")

    hook = get_before_tool_call_hooks()[-1]
    hook(ToolCallHookContext(tool_name=None, tool_input={}, tool=Mock()))
    assert seen == []

    hook(ToolCallHookContext(tool_name="search", tool_input={}, tool=Mock()))
    assert seen == []

    hook(ToolCallHookContext(tool_name="delete_file", tool_input={}, tool=Mock()))
    assert seen == ["called"]


def test_unscoped_hook_still_runs_without_agent() -> None:
    seen: list[str] = []

    @before_llm_call
    def unscoped(context: LLMCallHookContext) -> None:
        seen.append("called")

    hook = get_before_llm_call_hooks()[-1]
    hook(LLMCallHookContext(executor=None, messages=[], agent=None))
    assert seen == ["called"]


def test_on_decorator_empty_allowlist_matches_nothing() -> None:
    from crewai.hooks.dispatch import get_hooks

    seen: list[str] = []

    @on(InterceptionPoint.PRE_TOOL_CALL, tools=[])
    def empty_tools(ctx: ToolCallHookContext) -> None:
        seen.append("called")

    hooks = get_hooks(InterceptionPoint.PRE_TOOL_CALL)
    hooks[-1](ToolCallHookContext(tool_name="delete_file", tool_input={}, tool=Mock()))
    assert seen == []
