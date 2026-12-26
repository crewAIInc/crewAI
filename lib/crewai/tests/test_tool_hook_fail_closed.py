"""Tests for Crew(tool_hook_fail_closed) and ToolCallHookContext.tool_call_id.

Covers crewAIInc/crewAI #9434 (tool hook exceptions fail open by default)
and #8649 (ToolCallHookContext has no tool call id).

The runner tests use a lightweight crew with the policy flag. The field
default is checked on a real Crew.
"""

from types import SimpleNamespace
from typing import Literal

from crewai.agent import Agent
from crewai.crew import Crew
from crewai.hooks.dispatch import HookAborted, InterceptionPoint, clear
from crewai.hooks.tool_hooks import (
    ToolCallHookContext,
    register_after_tool_call_hook,
    register_before_tool_call_hook,
    run_after_tool_call_hooks,
    run_before_tool_call_hooks,
)
from crewai.tools import tool
from crewai.utilities.agent_utils import (
    build_tool_calls_assistant_message,
    execute_single_native_tool_call,
)
import pytest


def _context(*, crew=None, tool_result=None):
    return ToolCallHookContext(
        tool_name="search",
        tool_input={"q": "x"},
        tool=SimpleNamespace(name="search"),  # type: ignore[arg-type]
        crew=crew,
        tool_result=tool_result,
    )


@pytest.fixture(autouse=True)
def _clear_hooks():
    yield
    clear(InterceptionPoint.PRE_TOOL_CALL)
    clear(InterceptionPoint.POST_TOOL_CALL)


def _crew(**kwargs):
    # Current main's Crew validator requires agents/tasks/config; a bare
    # Crew() no longer validates, so build the lightest valid crew.
    return Crew(agents=[Agent(role="r", goal="g", backstory="b")], tasks=[], **kwargs)


def test_crew_field_defaults_to_fail_open():
    assert _crew().tool_hook_fail_closed is False
    assert _crew(tool_hook_fail_closed=True).tool_hook_fail_closed is True


def test_before_hook_error_fail_open_by_default():
    def boom(context):
        raise RuntimeError("boom")

    register_before_tool_call_hook(boom)
    assert run_before_tool_call_hooks(_context()) is False


def test_before_hook_error_fail_closed_blocks():
    def boom(context):
        raise RuntimeError("boom")

    register_before_tool_call_hook(boom)
    crew = SimpleNamespace(tool_hook_fail_closed=True)
    assert run_before_tool_call_hooks(_context(crew=crew)) is True


def test_before_hook_error_fail_closed_explicit_on_error():
    def boom(context):
        raise RuntimeError("boom")

    register_before_tool_call_hook(boom)
    assert run_before_tool_call_hooks(_context(), on_error="abort") is True


def test_after_hook_error_fail_open_by_default():
    def boom(context):
        raise RuntimeError("boom")

    register_after_tool_call_hook(boom)
    result = run_after_tool_call_hooks(_context(tool_result="real result"))
    assert result == "real result"


def test_after_hook_error_fail_closed_withholds_result() -> None:
    def boom(context: ToolCallHookContext) -> None:
        raise RuntimeError("example hook failure")

    register_after_tool_call_hook(boom)
    crew = SimpleNamespace(tool_hook_fail_closed=True)
    result = run_after_tool_call_hooks(_context(crew=crew, tool_result="real result"))
    assert result == "Tool result withheld: an after_tool_call hook failed."


@pytest.mark.parametrize(
    ("crew_fail_closed", "on_error"),
    [(False, None), (True, None), (False, "abort")],
    ids=["default", "crew-fail-closed", "explicit-on-error"],
)
def test_after_hook_explicit_abort_propagates(
    crew_fail_closed: bool, on_error: Literal["abort"] | None
) -> None:
    stopped = HookAborted("blocked by policy")

    def abort(context: ToolCallHookContext) -> None:
        raise stopped from ValueError("hook context")

    register_after_tool_call_hook(abort)
    crew = SimpleNamespace(tool_hook_fail_closed=crew_fail_closed)
    with pytest.raises(HookAborted) as caught:
        run_after_tool_call_hooks(
            _context(crew=crew, tool_result="real result"), on_error=on_error
        )
    assert caught.value is stopped
    assert caught.value.source is abort


@pytest.mark.parametrize(
    "provider_id", ["gemini-lookup-1", None], ids=["provided", "generated"]
)
def test_gemini_call_id_matches_hooks_and_tool_message(provider_id: str | None) -> None:
    @tool
    def lookup(term: str) -> str:
        """Return the requested term."""
        return term

    part = SimpleNamespace(
        function_call=SimpleNamespace(
            id=provider_id, name="lookup", args={"term": "one"}
        )
    )
    _, calls = build_tool_calls_assistant_message([part])
    seen: list[tuple[str | None, str | None]] = []

    def record(context: ToolCallHookContext) -> None:
        seen.append((context.tool_call_id, context.tool_result))

    register_before_tool_call_hook(record)
    register_after_tool_call_hook(record)
    result = execute_single_native_tool_call(
        part,
        available_functions={"lookup": lookup.run},
        original_tools=[lookup],
        structured_tools=None,
        tools_handler=None,
        agent=None,
        task=None,
        crew=None,
        event_source=lookup,
    )

    call_id = calls[0]["id"]
    assert call_id
    if provider_id is not None:
        assert call_id == provider_id
    assert result.result == "one"
    assert seen == [(call_id, None), (call_id, "one")]
    assert result.tool_message["tool_call_id"] == call_id
