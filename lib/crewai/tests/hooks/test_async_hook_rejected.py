"""Hooks are synchronous: an ``async def`` hook must fail loudly, never open."""

from __future__ import annotations

import gc
import warnings

from crewai.hooks.dispatch import InterceptionPoint, clear_all, dispatch
from crewai.hooks.tool_hooks import (
    ToolCallHookContext,
    register_before_tool_call_hook,
    run_before_tool_call_hooks,
)
import pytest


@pytest.fixture(autouse=True)
def _clean_hooks():
    clear_all()
    yield
    clear_all()


def _ctx() -> ToolCallHookContext:
    return ToolCallHookContext(
        tool_name="delete_db", tool_input={"table": "users"}, tool=None
    )


def test_async_deny_hook_raises_instead_of_failing_open() -> None:
    async def async_deny(context):
        return False

    register_before_tool_call_hook(async_deny)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(TypeError, match="must be synchronous.*async_deny"):
            run_before_tool_call_hooks(_ctx())
        gc.collect()

    # The coroutine was closed, so no "never awaited" RuntimeWarning is left over.
    assert not [w for w in caught if "never awaited" in str(w.message)]


def test_async_payload_hook_raises_instead_of_storing_coroutine() -> None:
    async def async_payload(context):
        return "new"

    from crewai.hooks.dispatch import register

    register(InterceptionPoint.PRE_STEP, async_payload)

    class Ctx:
        payload = "old"

    ctx = Ctx()
    with pytest.raises(TypeError, match="async_payload"):
        dispatch(InterceptionPoint.PRE_STEP, ctx)
    assert ctx.payload == "old"


def test_sync_deny_hook_still_blocks() -> None:
    register_before_tool_call_hook(lambda context: False)
    assert run_before_tool_call_hooks(_ctx()) is True


def test_sync_allow_hook_still_works() -> None:
    register_before_tool_call_hook(lambda context: None)
    assert run_before_tool_call_hooks(_ctx()) is False
