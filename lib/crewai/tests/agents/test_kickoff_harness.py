"""Behavior of the standalone ``Agent.kickoff`` loop, driven by a stub LLM."""

from __future__ import annotations

import asyncio
import time
from typing import Any
from unittest.mock import patch

import pytest

from crewai import Agent
from crewai.knowledge.source.string_knowledge_source import StringKnowledgeSource
from crewai.llms.base_llm import BaseLLM
from crewai.tools import BaseTool
from crewai.tools.plan_tools import UpdatePlanTool


class ScriptedLLM(BaseLLM):
    """Replies from a script in ReAct text and records every request."""

    def __init__(self, replies: list[str] | None = None, delay: float = 0.0):
        super().__init__(model="stub-model")
        self.replies = replies or []
        self.delay = delay
        self.calls: list[list[dict[str, Any]]] = []

    def call(self, messages: Any, **kwargs: Any) -> str:
        if self.delay:
            time.sleep(self.delay)
        self.calls.append([dict(m) for m in messages])
        index = len(self.calls) - 1
        if index < len(self.replies):
            return self.replies[index]
        return f"Thought: done\nFinal Answer: answer {len(self.calls)}"

    async def acall(self, messages: Any, **kwargs: Any) -> str:
        return self.call(messages, **kwargs)

    def supports_function_calling(self) -> bool:
        return False

    def supports_stop_words(self) -> bool:
        return False

    def get_context_window_size(self) -> int:
        return 8192


class EchoTool(BaseTool):
    name: str = "Echo"
    description: str = "Echoes its input."

    def _run(self, text: str = "") -> str:
        return f"echo: {text}"


def _text(messages: list[dict[str, Any]]) -> str:
    return "\n".join(str(m.get("content")) for m in messages)


def _system(llm: ScriptedLLM) -> str:
    return str(llm.calls[0][0]["content"])


def _reject_first_answer(output: Any) -> tuple[bool, Any]:
    if output.raw == "answer 1":
        return (False, "Mention Argentina in the answer.")
    return (True, output.raw)


class TestGuardrailRetry:
    def test_retry_shows_the_model_its_rejected_answer_and_the_feedback(self):
        llm = ScriptedLLM()
        agent = Agent(
            role="r", goal="g", backstory="b", llm=llm, guardrail=_reject_first_answer
        )

        result = agent.kickoff("Who is the best player?")

        assert result.raw == "answer 2"
        retry = _text(llm.calls[1])
        assert "Who is the best player?" in retry
        assert "answer 1" in retry
        assert "Mention Argentina in the answer." in retry

    def test_async_retry_shows_the_model_the_feedback(self):
        llm = ScriptedLLM()
        agent = Agent(
            role="r", goal="g", backstory="b", llm=llm, guardrail=_reject_first_answer
        )

        result = asyncio.run(agent.kickoff_async("Who is the best player?"))

        assert result.raw == "answer 2"
        assert "Mention Argentina in the answer." in _text(llm.calls[1])


class TestKickoffTimeout:
    def test_kickoff_stops_at_max_execution_time(self):
        agent = Agent(
            role="r",
            goal="g",
            backstory="b",
            llm=ScriptedLLM(delay=3),
            max_execution_time=1,
        )

        start = time.monotonic()
        with pytest.raises(TimeoutError, match="timed out after 1 seconds"):
            agent.kickoff("hi")
        assert time.monotonic() - start < 2.5

    def test_kickoff_async_stops_at_max_execution_time(self):
        agent = Agent(
            role="r",
            goal="g",
            backstory="b",
            llm=ScriptedLLM(delay=3),
            max_execution_time=1,
        )

        async def run() -> float:
            start = time.monotonic()
            with pytest.raises(TimeoutError):
                await agent.kickoff_async("hi")
            return time.monotonic() - start

        assert asyncio.run(run()) < 2.5


class FakeKnowledge:
    def __init__(self) -> None:
        self.queries: list[list[str]] = []

    def query(
        self, queries: list[str], results_limit: int = 5, score_threshold: float = 0.6
    ) -> list[dict[str, Any]]:
        self.queries.append(queries)
        return [{"content": "The capital of Zubrowka is Lutz.", "score": 0.9}]


def test_kickoff_searches_knowledge_sources_through_a_tool():
    knowledge = FakeKnowledge()
    llm = ScriptedLLM(
        [
            "Thought: look it up\nAction: Search knowledge\n"
            'Action Input: {"queries": ["capital of Zubrowka"]}',
            "Thought: done\nFinal Answer: Lutz",
        ]
    )
    agent = Agent(
        role="r",
        goal="g",
        backstory="b",
        llm=llm,
        knowledge_sources=[StringKnowledgeSource(content="unused")],
    )

    def build_knowledge(self: Agent, crew_embedder: Any = None) -> None:
        self.knowledge = knowledge

    with patch.object(Agent, "set_knowledge", build_knowledge):
        result = agent.kickoff("What is the capital of Zubrowka?")

    assert knowledge.queries == [["capital of Zubrowka"]]
    assert "Lutz" in _text(llm.calls[1])
    assert result.raw == "Lutz"


class TestPlanTool:
    def test_agent_with_tools_is_offered_the_plan_tool(self):
        llm = ScriptedLLM()
        Agent(role="r", goal="g", backstory="b", llm=llm, tools=[EchoTool()]).kickoff(
            "hi"
        )

        assert "update_plan" in _system(llm)

    def test_agent_without_tools_is_not_offered_the_plan_tool(self):
        llm = ScriptedLLM()
        Agent(role="r", goal="g", backstory="b", llm=llm).kickoff("hi")

        assert "update_plan" not in _system(llm)

    def test_plan_tool_can_be_turned_off(self):
        llm = ScriptedLLM()
        Agent(
            role="r",
            goal="g",
            backstory="b",
            llm=llm,
            tools=[EchoTool()],
            plan_tool=False,
        ).kickoff("hi")

        assert "update_plan" not in _system(llm)

    def test_plan_tool_renders_a_checklist(self):
        result = UpdatePlanTool().run(
            steps=[
                {"step": "Find the data", "status": "completed"},
                {"step": "Write the report", "status": "in_progress"},
                {"step": "Check it"},
            ]
        )

        assert "[x] Find the data" in result
        assert "[>] Write the report" in result
        assert "[ ] Check it" in result
        assert "2 step(s) left" in result


def test_agent_with_tools_gets_working_rules():
    llm = ScriptedLLM()
    Agent(role="r", goal="g", backstory="b", llm=llm, tools=[EchoTool()]).kickoff("hi")

    assert "Check every tool result" in _system(llm)


def test_model_is_warned_once_before_max_iter():
    call_echo = 'Thought: keep going\nAction: Echo\nAction Input: {"text": "x"}'
    llm = ScriptedLLM([call_echo] * 20)
    agent = Agent(
        role="r",
        goal="g",
        backstory="b",
        llm=llm,
        tools=[EchoTool()],
        max_iter=8,
    )

    with patch(
        "crewai.agents.agent_executor.repeated_tool_call_limit_reached",
        return_value=False,
    ):
        agent.kickoff("Loop forever")

    warnings = [
        m
        for m in llm.calls[-1]
        if m["role"] == "user" and "step(s) left before" in str(m["content"])
    ]
    assert len(warnings) == 1


def _tool_call(name: str, arguments: str, call_id: str = "call_1") -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


class NativeScriptedLLM(ScriptedLLM):
    """Replies from a script with native tool calls, as GPT and Claude do."""

    def __init__(self, replies: list[Any] | None = None, delay: float = 0.0):
        super().__init__(delay=delay)
        self.replies = replies or []
        self.tools_offered: list[list[str]] = []

    def call(self, messages: Any, tools: Any = None, **kwargs: Any) -> Any:
        self.tools_offered.append(
            [t.get("function", t).get("name", "") for t in (tools or [])]
        )
        self.calls.append([dict(m) for m in messages])
        index = len(self.calls) - 1
        if index < len(self.replies):
            return self.replies[index]
        return f"answer {len(self.calls)}"

    def supports_function_calling(self) -> bool:
        return True


class TestNativeToolCalling:
    def test_guardrail_retry_shows_the_feedback(self):
        llm = NativeScriptedLLM()
        agent = Agent(
            role="r",
            goal="g",
            backstory="b",
            llm=llm,
            tools=[EchoTool()],
            guardrail=_reject_first_answer,
        )

        result = agent.kickoff("Who is the best player?")

        assert result.raw == "answer 2"
        retry = _text(llm.calls[1])
        assert "answer 1" in retry
        assert "Mention Argentina in the answer." in retry

    def test_plan_tool_and_working_rules_are_offered(self):
        llm = NativeScriptedLLM()
        Agent(role="r", goal="g", backstory="b", llm=llm, tools=[EchoTool()]).kickoff(
            "hi"
        )

        assert "update_plan" in llm.tools_offered[0]
        assert "Check every tool result" in _system(llm)

    def test_kickoff_searches_knowledge(self):
        knowledge = FakeKnowledge()
        llm = NativeScriptedLLM(
            [
                [_tool_call("search_knowledge", '{"queries": ["capital of Zubrowka"]}')],
                "Lutz",
            ]
        )
        agent = Agent(
            role="r",
            goal="g",
            backstory="b",
            llm=llm,
            knowledge_sources=[StringKnowledgeSource(content="unused")],
        )

        def build_knowledge(self: Agent, crew_embedder: Any = None) -> None:
            self.knowledge = knowledge

        with patch.object(Agent, "set_knowledge", build_knowledge):
            result = agent.kickoff("What is the capital of Zubrowka?")

        assert knowledge.queries == [["capital of Zubrowka"]]
        assert "Lutz" in _text(llm.calls[1])
        assert result.raw == "Lutz"

    def test_model_is_warned_once_before_max_iter(self):
        llm = NativeScriptedLLM(
            [[_tool_call("echo", '{"text": "x"}', f"call_{i}")] for i in range(20)]
        )
        agent = Agent(
            role="r",
            goal="g",
            backstory="b",
            llm=llm,
            tools=[EchoTool()],
            max_iter=8,
        )

        with patch(
            "crewai.agents.agent_executor.repeated_tool_call_limit_reached",
            return_value=False,
        ):
            agent.kickoff("Loop forever")

        warnings = [
            m
            for m in llm.calls[-1]
            if m["role"] == "user" and "step(s) left before" in str(m["content"])
        ]
        assert len(warnings) == 1
