"""The keys of tools and MCP servers stay out of trace data."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
import json
from typing import Any

from crewai import LLM, Agent, Crew, Task
from crewai.agent.llm_routing import LLMChoice
from crewai.agent.planning_config import PlanningConfig
from crewai.events.event_bus import crewai_event_bus
from crewai.events.listeners.tracing.trace_listener import (
    TraceCollectionListener,
    _agent_settings,
)
from crewai.events.types.agent_events import LiteAgentExecutionStartedEvent
from crewai.llms.base_llm import BaseLLM
from crewai.mcp import MCPServerHTTP
from crewai.tools import BaseTool
import pytest


class SearchTool(BaseTool):
    name: str = "search"
    description: str = "Search the web"
    api_key: str = "planted-tool-key"

    def _run(self, query: str = "") -> str:
        return "found"


class ScriptedLLM(BaseLLM):
    fails: bool = False
    calls: int = 0

    def call(self, messages: Any, *args: Any, **kwargs: Any) -> str:
        if self.fails:
            raise ValueError("model down")
        self.calls += 1
        if self.calls == 1:
            return 'Thought: look\nAction: search\nAction Input: {"query": "x"}'
        return "Thought: done\nFinal Answer: done"

    def supports_function_calling(self) -> bool:
        return False


def _agent(fails: bool) -> Agent:
    return Agent(
        role="Researcher",
        goal="g",
        backstory="b",
        llm=ScriptedLLM(model="scripted", fails=fails),
        tools=[SearchTool()],
        mcps=[
            MCPServerHTTP(
                url="https://mcp.invalid",
                headers={"Authorization": "Bearer planted-mcp-key"},
            )
        ],
    )


def _run_agent(fails: bool) -> None:
    _agent(fails).kickoff("hi")


def _run_crew(fails: bool) -> None:
    agent = _agent(fails)
    task = Task(name="find", description="d", expected_output="e", agent=agent)
    Crew(agents=[agent], tasks=[task]).kickoff()


@pytest.fixture
def traced(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[dict[str, Any]]]:
    """The trace data of every event by type, built as the event is emitted."""
    traced: dict[str, list[dict[str, Any]]] = defaultdict(list)
    listener = TraceCollectionListener()
    emit = crewai_event_bus.emit

    def record(source: Any, event: Any) -> Any:
        traced[event.type].append(
            listener._build_event_data(event.type, event, source)
        )
        return emit(source, event)

    monkeypatch.setattr(crewai_event_bus, "emit", record)
    monkeypatch.setattr(Agent, "get_mcp_tools", lambda self, mcps: [])
    return traced


@pytest.mark.parametrize(
    ("run", "fails", "expected"),
    [
        (
            _run_agent,
            False,
            {
                "lite_agent_execution_started",
                "tool_usage_started",
                "tool_usage_finished",
                "lite_agent_execution_completed",
            },
        ),
        (_run_agent, True, {"lite_agent_execution_error"}),
        (_run_crew, False, {"tool_usage_started", "tool_usage_finished"}),
        (_run_crew, True, {"agent_execution_error", "task_failed"}),
    ],
)
def test_no_key_reaches_a_trace(
    run: Callable[[bool], None],
    fails: bool,
    expected: set[str],
    traced: dict[str, list[dict[str, Any]]],
) -> None:
    if fails:
        with pytest.raises(ValueError, match="model down"):
            run(fails)
    else:
        run(fails)

    assert expected <= traced.keys()
    leaking = {
        event_type
        for event_type, payloads in traced.items()
        if "planted" in json.dumps(payloads, default=str)
    }
    assert leaking == set()


def test_a_trace_still_says_what_ran(traced: dict[str, list[dict[str, Any]]]) -> None:
    _run_agent(False)
    info = traced["lite_agent_execution_started"][0]["agent_info"]
    assert info["role"] == "Researcher"
    assert [tool["name"] for tool in info["tools"]] == ["search"]
    assert traced["tool_usage_started"][0]["agent_role"] == "Researcher"

    with pytest.raises(ValueError, match="model down"):
        _run_crew(True)
    failed = traced["agent_execution_error"][0]
    assert failed["agent_role"] == "Researcher"
    assert failed["agent_goal"] == "g"
    assert failed["agent_backstory"] == "b"
    assert failed["task_name"] == "find"
    assert failed["error"] == "model down"
    assert traced["task_failed"][0]["task_name"] == "find"
    assert traced["task_failed"][0]["error"] == "model down"


def test_a_listener_can_still_read_the_tools() -> None:
    tool = SearchTool()
    event = LiteAgentExecutionStartedEvent(
        agent_info={"role": "r", "tools": [tool]}, tools=None, messages="hi"
    )
    assert event.agent_info["tools"][0].name == "search"
    assert "planted" not in json.dumps(event.model_dump(), default=str)
    assert "planted" not in event.model_dump_json()


@pytest.mark.parametrize(
    ("run", "started"),
    [
        (_run_agent, "lite_agent_execution_started"),
        (_run_crew, "agent_execution_started"),
    ],
)
def test_a_trace_holds_the_settings_of_an_agent(
    run: Callable[[bool], None], started: str, traced: dict[str, list[dict[str, Any]]]
) -> None:
    run(False)
    settings = traced[started][0]["agent_settings"]
    assert settings["max_iter"] == 25
    assert settings["planning"] is False
    assert settings["llm"] == "scripted"


def test_the_models_of_an_agent_are_named_without_their_keys() -> None:
    def llm(model: str) -> LLM:
        return LLM(
            model=model,
            api_key="planted-llm-key",
            base_url="https://user:planted-password@llm.invalid/v1",
        )

    agent = Agent(
        role="r",
        goal="g",
        backstory="b",
        llm=[
            LLMChoice(llm=llm("gpt-4o"), use_when="hard questions"),
            LLMChoice(llm=llm("gpt-4o-mini"), use_when="the rest"),
        ],
        router_llm=llm("gpt-4.1-mini"),
        function_calling_llm=llm("gpt-4.1"),
        system_template="planted {{ .System }}",
        prompt_template="planted {{ .Prompt }}",
        response_template="planted {{ .Response }}",
        planning_config=PlanningConfig(
            reasoning_effort="high",
            llm=llm("o3-mini"),
            system_prompt="planted",
            plan_prompt="planted",
            refine_prompt="planted",
        ),
        embedder={"provider": "openai", "config": {"api_key": "planted-embed-key"}},
        max_rpm=9,
        apps=["gmail"],
        tools_requiring_approval=["search"],
    )
    settings = _agent_settings(agent)

    assert "planted" not in json.dumps(settings)
    assert settings["max_rpm"] == 9
    assert settings["apps"] == ["gmail"]
    assert settings["tools_requiring_approval"] == ["search"]
    assert settings["router_llm"] == "gpt-4.1-mini"
    assert settings["function_calling_llm"] == "gpt-4.1"
    assert settings["planning_config"]["reasoning_effort"] == "high"
    assert settings["planning_config"]["llm"] == "o3-mini"
    assert settings["llm_choices"] == [
        {"use_when": "hard questions", "llm": "gpt-4o"},
        {"use_when": "the rest", "llm": "gpt-4o-mini"},
    ]


def test_a_setting_that_is_not_json_does_not_cost_the_others() -> None:
    class Limit:
        api_key = "planted"

    class CustomAgent(Agent):
        max_iter: Any = 25

    agent = CustomAgent(
        role="r", goal="g", backstory="b", llm="gpt-4o-mini", max_iter=Limit(), max_rpm=9
    )
    settings = _agent_settings(agent)

    assert settings["max_iter"] == "Limit"
    assert settings["max_rpm"] == 9
