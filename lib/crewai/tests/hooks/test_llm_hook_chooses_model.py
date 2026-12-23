"""A before_llm_call hook can choose the model that handles one call."""

from __future__ import annotations

from typing import Any

from crewai import Agent
from crewai.hooks import InterceptionPoint, LLMCallHookContext, on
from crewai.llms.base_llm import BaseLLM
from crewai.tools import BaseTool
import pytest


CALL_ECHO = 'Thought: use the tool\nAction: Echo\nAction Input: {"text": "x"}'


class ScriptedLLM(BaseLLM):
    """Replies from a script in ReAct text and records every request."""

    def __init__(self, name: str, replies: list[str] | None = None):
        super().__init__(model=name)
        self.replies = replies or []
        self.calls: list[list[dict[str, Any]]] = []
        self.stops: list[list[str]] = []

    def call(self, messages: Any, **kwargs: Any) -> str:
        self.calls.append([dict(m) for m in messages])
        self.stops.append(self.stop_sequences)
        index = len(self.calls) - 1
        if index < len(self.replies):
            return self.replies[index]
        return f"Thought: done\nFinal Answer: answer from {self.model}"

    async def acall(self, messages: Any, **kwargs: Any) -> str:
        return self.call(messages, **kwargs)

    def supports_function_calling(self) -> bool:
        return False

    def get_context_window_size(self) -> int:
        return 8192


class EchoTool(BaseTool):
    name: str = "Echo"
    description: str = "Echoes its input."

    def _run(self, text: str = "") -> str:
        return f"echo: {text}"


@pytest.fixture(autouse=True)
def clear_hooks():
    from crewai.hooks import llm_hooks

    before = llm_hooks._before_llm_call_hooks.copy()
    after = llm_hooks._after_llm_call_hooks.copy()
    llm_hooks._before_llm_call_hooks.clear()
    llm_hooks._after_llm_call_hooks.clear()
    yield
    llm_hooks._before_llm_call_hooks[:] = before
    llm_hooks._after_llm_call_hooks[:] = after


def _agent(llm: BaseLLM, **kwargs: Any) -> Agent:
    return Agent(role="r", goal="g", backstory="b", llm=llm, **kwargs)


def test_hook_chooses_the_model_for_every_call():
    own = ScriptedLLM("own")
    other = ScriptedLLM("other")

    @on(InterceptionPoint.PRE_MODEL_CALL)
    def route(context: LLMCallHookContext) -> None:
        context.llm = other

    result = _agent(own).kickoff("hi")

    assert result.raw == "answer from other"
    assert len(other.calls) == 1
    assert own.calls == []


def test_choice_lasts_one_call():
    own = ScriptedLLM("own")
    other = ScriptedLLM("other", [CALL_ECHO])
    seen: list[str] = []

    @on(InterceptionPoint.PRE_MODEL_CALL)
    def route(context: LLMCallHookContext) -> None:
        # every call starts from the agent's own model again
        seen.append(context.llm.model)
        if context.iterations == 0:
            context.llm = other

    result = _agent(own, tools=[EchoTool()]).kickoff("hi")

    assert seen == ["own", "own"]
    assert len(other.calls) == 1
    assert len(own.calls) == 1
    # the agent's own model continues the run the other model started
    assert "echo: x" in "\n".join(str(m.get("content")) for m in own.calls[0])
    assert result.raw == "answer from own"


def test_chosen_model_gets_the_stop_words_of_the_run():
    own = ScriptedLLM("own")
    other = ScriptedLLM("other")

    @on(InterceptionPoint.PRE_MODEL_CALL)
    def route(context: LLMCallHookContext) -> None:
        context.llm = other

    _agent(own, tools=[EchoTool()]).kickoff("hi")

    assert other.stop == []
    assert any("Observation:" in stop for stop in other.stops[0])


def test_after_hook_sees_the_model_that_answered():
    own = ScriptedLLM("own")
    other = ScriptedLLM("other")
    answered: list[str] = []

    @on(InterceptionPoint.PRE_MODEL_CALL)
    def route(context: LLMCallHookContext) -> None:
        context.llm = other

    @on(InterceptionPoint.POST_MODEL_CALL)
    def record(context: LLMCallHookContext) -> None:
        answered.append(context.llm.model)

    _agent(own).kickoff("hi")

    assert answered == ["other"]


def test_choosing_something_that_is_not_a_model_fails_clearly():
    own = ScriptedLLM("own")

    @on(InterceptionPoint.PRE_MODEL_CALL)
    def route(context: LLMCallHookContext) -> None:
        context.llm = "other"

    with pytest.raises(TypeError, match="must be an LLM instance"):
        _agent(own).kickoff("hi")

    assert own.calls == []
