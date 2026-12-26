"""The keys of tools and MCP servers stay out of trace data."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
import json
from typing import Any

from crewai import LLM, Agent, Crew, Task
from crewai.agent.llm_routing import LLMChoice
from crewai.agent.planning_config import PlanningConfig
from crewai.events.base_events import BaseEvent
from crewai.events.event_bus import crewai_event_bus
from crewai.events.listeners.tracing.trace_listener import TraceCollectionListener
from crewai.events.listeners.tracing.utils import describe_without_credentials
from crewai.events.types.agent_events import LiteAgentExecutionStartedEvent
from crewai.events.types.tool_usage_events import (
    ToolExecutionErrorEvent,
    ToolUsageStartedEvent,
)
from crewai.llms.base_llm import BaseLLM
from crewai.mcp import MCPServerHTTP
from crewai.tools import BaseTool
from crewai.utilities.streaming import stream_frame_from_event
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
    assert failed["agent"]["role"] == "Researcher"
    assert failed["agent"]["goal"] == "g"
    assert failed["agent"]["backstory"] == "b"
    assert failed["task"]["name"] == "find"
    assert failed["error"] == "model down"
    assert traced["task_failed"][0]["task"]["name"] == "find"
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
    "export",
    [
        lambda event: event.model_dump(),
        lambda event: event.to_json(),
        lambda event: stream_frame_from_event(event).data,
    ],
    ids=["model_dump", "to_json", "stream"],
)
@pytest.mark.parametrize(
    "event_type", [ToolUsageStartedEvent, ToolExecutionErrorEvent]
)
def test_an_exported_tool_event_names_its_agent_without_carrying_it(
    event_type: type[BaseEvent], export: Callable[[BaseEvent], dict[str, Any]]
) -> None:
    agent = _agent(fails=False)
    details: dict[str, Any] = (
        {"agent_role": agent.role}
        if event_type is ToolUsageStartedEvent
        else {"error": "e", "tool_class": SearchTool}
    )
    event = event_type(
        agent=agent, tool_name="search", tool_args={"query": "x"}, **details
    )
    exported = export(event)

    assert event.agent is agent
    assert "agent" not in exported
    assert "planted" not in json.dumps(exported, default=str)
    assert exported["tool_name"] == "search"
    assert exported["agent_role"] == details.get("agent_role")


@pytest.mark.parametrize(
    ("run", "started"),
    [
        (_run_agent, "lite_agent_execution_started"),
        (_run_crew, "agent_execution_started"),
    ],
)
def test_a_trace_holds_how_the_agent_was_set_up(
    run: Callable[[bool], None], started: str, traced: dict[str, list[dict[str, Any]]]
) -> None:
    run(False)
    agent = traced[started][0]["agent"]
    assert agent["max_iter"] == 25
    assert agent["planning"] is False
    assert agent["llm"]["model"] == "scripted"
    assert agent["llm"]["provider"] == "openai"
    assert agent["mcps"][0]["url"] == "https://mcp.invalid"
    assert [tool["name"] for tool in agent["tools"]] == ["search"]


@pytest.mark.parametrize("fails", [False, True])
def test_a_trace_holds_how_the_crew_and_its_tasks_were_set_up(
    fails: bool, traced: dict[str, list[dict[str, Any]]]
) -> None:
    if fails:
        with pytest.raises(ValueError, match="model down"):
            _run_crew(fails)
    else:
        _run_crew(fails)

    crew = traced["crew_kickoff_started"][0]["crew"]
    assert crew["process"] == "sequential"
    assert crew["memory"] is False
    ended = traced["task_failed" if fails else "task_completed"][0]["task"]
    for task in (crew["tasks"][0], ended):
        assert task["name"] == "find"
        assert task["human_input"] is False
        assert task["async_execution"] is False
    assert ended["start_time"]
    assert ended["used_tools"] == (0 if fails else 1)


def test_only_the_keys_of_an_agent_are_hidden() -> None:
    def llm(model: str) -> LLM:
        return LLM(
            model=model,
            api_key="planted-llm-key",
            base_url="https://user:planted-password@llm.invalid/v1",
            additional_params={"top_k": 7, "extra_headers": {"X-Key": "planted-key"}},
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
        system_template="Be brief. {{ .System }}",
        planning_config=PlanningConfig(reasoning_effort="high", llm=llm("o3-mini")),
        embedder={"provider": "openai", "config": {"api_key": "planted-embed-key"}},
        max_rpm=9,
        apps=["gmail"],
    )
    described = describe_without_credentials(agent)

    assert "planted" not in json.dumps(described)
    assert described["llm"]["base_url"] == "https://${env:}:${env:}@llm.invalid/v1"
    assert described["llm"]["additional_params"]["top_k"] == 7
    assert described["router_llm"]["model"] == "gpt-4.1-mini"
    assert described["function_calling_llm"]["model"] == "gpt-4.1"
    assert described["system_template"] == "Be brief. {{ .System }}"
    assert described["planning_config"]["reasoning_effort"] == "high"
    assert described["planning_config"]["llm"]["model"] == "o3-mini"
    assert described["max_rpm"] == 9
    assert described["apps"] == ["gmail"]
    assert [
        (choice["llm"]["model"], choice["use_when"])
        for choice in described["llm_choices"]
    ] == [("gpt-4o", "hard questions"), ("gpt-4o-mini", "the rest")]


def test_a_setting_that_is_not_json_does_not_cost_the_others() -> None:
    class Limit:
        api_key = "planted"

    class CustomAgent(Agent):
        max_iter: Any = 25

    agent = CustomAgent(
        role="r", goal="g", backstory="b", llm="gpt-4o-mini", max_iter=Limit(), max_rpm=9
    )
    described = describe_without_credentials(agent)

    assert described["max_iter"] == "Limit"
    assert described["max_rpm"] == 9
