"""A restored standalone Agent settles the work its checkpoint caught in flight.

All offline: a scripted stub LLM answers every call and is registered as an
LLM type, so a restored agent gets the stub back. A model call that raises
``Killed`` stands in for the process dying mid-run.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from crewai.agent.core import Agent
from crewai.agent.planning_config import PlanningConfig
from crewai.agents.agent_builder import base_agent
from crewai.events.event_bus import crewai_event_bus
from crewai.events.types.llm_events import LLMCallType
from crewai.llms.base_llm import BaseLLM, llm_call_context
from crewai.state.checkpoint_config import CheckpointConfig
from crewai.tools import BaseTool, tool
from crewai.utilities.planning_types import PlanStep
from crewai.utilities.reasoning_handler import (
    AgentReasoning,
    AgentReasoningOutput,
    ReasoningPlan,
)


# What each model call returns, in order. "KILL" raises Killed instead.
SCRIPT: list[Any] = []
# The messages each model call was sent.
PROMPTS: list[list[dict[str, Any]]] = []
RUNS: dict[str, int] = {}


class Killed(BaseException):
    """The process died during this model call; nothing catches it."""


class ScriptedLLM(BaseLLM):
    llm_type: str = "agent_checkpoint_stub"
    native_tools: bool = False

    def call(
        self,
        messages: Any,
        tools: Any = None,
        callbacks: Any = None,
        available_functions: Any = None,
        from_task: Any = None,
        from_agent: Any = None,
        response_model: Any = None,
    ) -> Any:
        with llm_call_context():
            self._emit_call_started_event(
                messages=messages,
                tools=tools,
                callbacks=callbacks,
                available_functions=available_functions,
                from_task=from_task,
                from_agent=from_agent,
            )
            PROMPTS.append([dict(message) for message in messages])
            reply = SCRIPT.pop(0)
            if reply == "KILL":
                raise Killed
            self._emit_call_completed_event(
                response=reply,
                call_type=LLMCallType.LLM_CALL,
                from_task=from_task,
                from_agent=from_agent,
                messages=messages,
            )
            return reply

    def supports_function_calling(self) -> bool:
        return self.native_tools

    def supports_stop_words(self) -> bool:
        return False

    def get_context_window_size(self) -> int:
        return 8192


class Search(BaseTool):
    name: str = "search"
    description: str = "Search for sources on a topic."

    def _run(self, topic: str) -> str:
        RUNS["search"] = RUNS.get("search", 0) + 1
        return f"3 sources about {topic}"


@tool("publish")
def publish(text: str) -> str:
    """Publish the final text."""
    RUNS["publish"] = RUNS.get("publish", 0) + 1
    return "published at /posts/1"


def _action(tool_name: str, args: dict[str, Any]) -> str:
    return (
        f"Thought: I should use {tool_name}.\n"
        f"Action: {tool_name}\n"
        f"Action Input: {json.dumps(args)}"
    )


def _native_call(call_id: str, tool_name: str, args: dict[str, Any]) -> list[Any]:
    return [
        {
            "id": call_id,
            "type": "function",
            "function": {"name": tool_name, "arguments": json.dumps(args)},
        }
    ]


def _agent(location: Path, on_events: list[str], **kwargs: Any) -> Agent:
    return Agent(
        role="Writer",
        goal="Research and publish",
        backstory="Careful.",
        llm=ScriptedLLM(model="stub", native_tools=kwargs.pop("native", False)),
        tools=[Search(), publish],
        checkpoint=CheckpointConfig(location=str(location), on_events=on_events),
        **kwargs,
    )


def _checkpoints(location: Path) -> list[dict[str, Any]]:
    """Every checkpoint written, oldest first, with the file it is in."""
    found = []
    for path in sorted(location.rglob("*.json"), key=lambda p: p.stat().st_mtime_ns):
        data = json.loads(path.read_text())
        data["path"] = str(path)
        found.append(data)
    return found


def _last(location: Path, trigger: str) -> str:
    return next(
        c["path"] for c in reversed(_checkpoints(location)) if c["trigger"] == trigger
    )


def _text(messages: list[dict[str, Any]]) -> str:
    return "\n".join(str(m.get("content") or "") for m in messages)


@pytest.fixture(autouse=True)
def _isolated(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setitem(
        base_agent._LLM_TYPE_REGISTRY,
        "agent_checkpoint_stub",
        f"{__name__}.ScriptedLLM",
    )
    monkeypatch.setattr("crewai.state.checkpoint_listener._handlers_registered", False)
    crewai_event_bus.reset_runtime_state()
    SCRIPT.clear()
    PROMPTS.clear()
    RUNS.clear()
    yield
    crewai_event_bus.reset_runtime_state()


def test_restored_agent_continues_after_its_finished_tool_call(tmp_path: Path) -> None:
    request = "Write and publish a post about durable agents"
    SCRIPT.extend([_action("search", {"topic": "durable agents"}), "KILL"])
    agent = _agent(tmp_path, ["tool_usage_finished"])

    with pytest.raises(Killed):
        agent.kickoff(request)

    SCRIPT.extend([_action("publish", {"text": "draft"}), "Final Answer: done"])
    PROMPTS.clear()
    result = agent.kickoff(
        request,
        from_checkpoint=CheckpointConfig(restore_from=_last(tmp_path, "tool_usage_finished")),
    )

    assert result.raw == "done"
    assert RUNS == {"search": 1, "publish": 1}
    first_prompt = _text(PROMPTS[0])
    assert "3 sources about durable agents" in first_prompt
    assert first_prompt.count(request) == 1


def test_restored_agent_does_not_rerun_a_finished_native_tool_call(
    tmp_path: Path,
) -> None:
    SCRIPT.extend([_native_call("call_1", "search", {"topic": "durable agents"}), "KILL"])
    agent = _agent(tmp_path, ["tool_usage_finished"], native=True)

    with pytest.raises(Killed):
        agent.kickoff("Write a post about durable agents")

    SCRIPT.append("All done.")
    PROMPTS.clear()
    restored = Agent.from_checkpoint(
        CheckpointConfig(restore_from=_last(tmp_path, "tool_usage_finished"))
    )
    result = restored.kickoff("Write a post about durable agents")

    assert result.raw == "All done."
    assert RUNS == {"search": 1}
    answers = [m for m in PROMPTS[0] if m.get("role") == "tool"]
    assert [(m["tool_call_id"], m["content"]) for m in answers] == [
        ("call_1", "3 sources about durable agents")
    ]


def test_a_tool_call_cut_off_before_its_result_is_reported_as_interrupted(
    tmp_path: Path,
) -> None:
    SCRIPT.extend([_native_call("call_1", "search", {"topic": "durable agents"}), "KILL"])
    agent = _agent(tmp_path, ["tool_usage_started"], native=True)

    with pytest.raises(Killed):
        agent.kickoff("Write a post about durable agents")

    SCRIPT.append("All done.")
    PROMPTS.clear()
    restored = Agent.from_checkpoint(
        CheckpointConfig(restore_from=_last(tmp_path, "tool_usage_started"))
    )
    restored.kickoff("Write a post about durable agents")

    answers = [m for m in PROMPTS[0] if m.get("role") == "tool"]
    assert len(answers) == 1
    assert answers[0]["tool_call_id"] == "call_1"
    assert "interrupted" in answers[0]["content"]



def test_an_agent_with_tool_functions_checkpoints_and_restores_them(
    tmp_path: Path,
) -> None:
    SCRIPT.append("Final Answer: done")
    _agent(tmp_path, ["llm_call_completed"]).kickoff("Say done")

    restored = Agent.from_checkpoint(
        CheckpointConfig(restore_from=_last(tmp_path, "llm_call_completed"))
    )

    by_name = {t.name: t for t in restored.tools or []}
    assert by_name["publish"].run(text="draft") == "published at /posts/1"
    assert RUNS == {"publish": 1}


def test_a_tool_function_that_cannot_be_found_again_fails_when_called(
    tmp_path: Path,
) -> None:
    @tool("nested")
    def nested(text: str) -> str:
        """A tool defined inside a function."""
        return text

    SCRIPT.append("Final Answer: done")
    agent = _agent(tmp_path, ["llm_call_completed"])
    agent.tools = [nested]
    agent.kickoff("Say done")

    restored = Agent.from_checkpoint(
        CheckpointConfig(restore_from=_last(tmp_path, "llm_call_completed"))
    )

    with pytest.raises(RuntimeError, match="not restored from the checkpoint"):
        restored.tools[0].run(text="hi")



def test_a_restored_plan_keeps_its_finished_steps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plans: list[str] = []

    def plan(self: AgentReasoning) -> AgentReasoningOutput:
        plans.append("made")
        return AgentReasoningOutput(
            plan=ReasoningPlan(
                plan="Search, then write.",
                ready=True,
                steps=[
                    PlanStep(step_number=1, description="Search for sources"),
                    PlanStep(step_number=2, description="Write it", depends_on=[1]),
                ],
            )
        )

    monkeypatch.setattr(AgentReasoning, "handle_agent_reasoning", plan)
    SCRIPT.extend(
        [
            _action("search", {"topic": "durable agents"}),
            "Final Answer: found 3 sources",
            "KILL",
        ]
    )
    agent = _agent(
        tmp_path,
        ["*"],
        planning_config=PlanningConfig(reasoning_effort="low"),
    )

    with pytest.raises(Killed):
        agent.kickoff("Write a post about durable agents")

    SCRIPT.extend(["Final Answer: the post", "Final Answer: the post"])
    PROMPTS.clear()
    agent.kickoff(
        "Write a post about durable agents",
        from_checkpoint=CheckpointConfig(
            restore_from=_last(tmp_path, "plan_step_completed")
        ),
    )

    # Only step 2 and the final synthesis call the model; step 1's result is
    # carried over rather than searched for again.
    assert plans == ["made"]
    assert RUNS == {"search": 1}
    assert len(PROMPTS) == 2
    assert "Write it" in _text(PROMPTS[0])
    assert "found 3 sources" in _text(PROMPTS[-1])
