"""Trace data keeps what it held in 1.15.54, with only the keys in it replaced."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
import dataclasses
import json
from typing import Any

from crewai import LLM, Agent, Crew, Task
from crewai.agent.llm_routing import LLMChoice
from crewai.agent.planning_config import PlanningConfig
from crewai.events.base_events import BaseEvent
from crewai.events.event_bus import crewai_event_bus
from crewai.events.listeners.tracing.trace_listener import TraceCollectionListener
from crewai.events.types.agent_events import (
    AgentExecutionCompletedEvent,
    AgentExecutionStartedEvent,
    LiteAgentExecutionStartedEvent,
)
from crewai.events.types.task_events import TaskCompletedEvent, TaskStartedEvent
from crewai.events.types.tool_usage_events import (
    ToolExecutionErrorEvent,
    ToolUsageStartedEvent,
)
from crewai.llms.base_llm import BaseLLM
from crewai.mcp import MCPServerHTTP, MCPServerStdio
from crewai.tasks.task_output import TaskOutput
from crewai.tools import BaseTool
from crewai.utilities.saved_credentials import hide_credentials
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
    assert event.model_dump()["agent_info"]["tools"][0]["name"] == "search"
    assert "planted" not in event.model_dump_json()


@pytest.mark.parametrize(
    "event_type", [ToolUsageStartedEvent, ToolExecutionErrorEvent]
)
def test_a_tool_event_carries_its_agent(event_type: type[BaseEvent]) -> None:
    agent = _agent(fails=False)
    details: dict[str, Any] = (
        {"agent_role": agent.role}
        if event_type is ToolUsageStartedEvent
        else {"error": "e", "tool_class": SearchTool}
    )
    event = event_type(
        agent=agent, tool_name="search", tool_args={"query": "x"}, **details
    )

    assert event.agent is agent
    for exported in (event.model_dump(), event.to_json()):
        assert exported["agent"]["role"] == "Researcher"
        assert exported["tool_name"] == "search"


def test_a_trace_of_a_tool_call_describes_its_agent_without_the_keys(
    traced: dict[str, list[dict[str, Any]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SEARCH_KEY", "planted-tool-key")
    _run_crew(False)
    started = traced["tool_usage_started"][0]
    agent = started["agent"]
    tool = agent["tools"][0]

    assert (started["tool_name"], started["agent_role"]) == ("search", "Researcher")
    assert (agent["role"], agent["goal"], agent["max_iter"]) == ("Researcher", "g", 25)
    assert (tool["name"], tool["description"]) == ("search", "Search the web")
    # The name of the variable that holds a key says which key it was.
    assert tool["api_key"] == "${env:SEARCH_KEY}"
    assert agent["mcps"][0]["url"] == "https://mcp.invalid"
    assert agent["llm"]["model"] == "scripted"
    assert agent["crew"]["tasks"][0]["name"] == "find"


def test_a_trace_of_a_failure_describes_its_agent_and_task_without_the_keys(
    traced: dict[str, list[dict[str, Any]]],
) -> None:
    with pytest.raises(ValueError, match="model down"):
        _run_crew(True)

    for failed in (traced["agent_execution_error"][0], traced["task_failed"][0]):
        task = failed["task"]
        assert (task["name"], task["description"]) == ("find", "d")
        assert task["agent"]["role"] == "Researcher"
        assert task["agent"]["tools"][0]["api_key"] == "${env:}"


def test_a_trace_of_an_agent_run_lists_its_tools_without_the_keys(
    traced: dict[str, list[dict[str, Any]]],
) -> None:
    _run_agent(False)
    for kind in ("lite_agent_execution_started", "lite_agent_execution_completed"):
        tool = traced[kind][0]["agent_info"]["tools"][0]
        assert (tool["name"], tool["api_key"]) == ("search", "${env:}")
        assert {"description", "args_schema", "max_usage_count"} <= tool.keys()


def test_only_the_keys_of_an_agent_are_replaced() -> None:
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
    event = ToolUsageStartedEvent(
        agent=agent, tool_name="search", tool_args={"query": "x"}
    )
    described = TraceCollectionListener()._build_event_data(event.type, event, None)[
        "agent"
    ]

    assert "planted" not in json.dumps(described, default=str)
    assert described["llm"]["base_url"] == "https://${env:}:${env:}@llm.invalid/v1"
    assert described["llm"]["additional_params"]["top_k"] == 7
    assert described["router_llm"]["model"] == "gpt-4.1-mini"
    assert described["function_calling_llm"]["model"] == "gpt-4.1"
    assert described["system_template"] == "Be brief. {{ .System }}"
    assert described["planning_config"]["reasoning_effort"] == "high"
    assert described["planning_config"]["llm"]["model"] == "o3-mini"
    assert described["embedder"]["provider"] == "openai"
    assert described["max_rpm"] == 9
    assert described["apps"] == ["gmail"]
    # A model this deep is there as text, where its key is replaced too.
    first, second = described["llm_choices"]
    assert first["use_when"] == "hard questions" and "'gpt-4o'" in first["llm"]
    assert second["use_when"] == "the rest" and "'gpt-4o-mini'" in second["llm"]


def test_a_key_is_replaced_under_its_name_and_wherever_else_it_is_written() -> None:
    settings = {
        "tools": [{"name": "search", "api_key": "planted-tool-key"}],
        "llm": {"provider": "ollama", "api_key": "ollama"},
    }
    data = {
        "agent": {
            "tools": "[SearchTool(name='search', api_key='planted-tool-key')]",
            "llm": {"provider": "ollama", "api_key": "ollama"},
        },
        "tool_args": {"query": "is planted-tool-key valid?", "page_token": "page-0002"},
    }

    assert hide_credentials(data, settings) == {
        "agent": {
            "tools": "[SearchTool(name='search', api_key='${env:}')]",
            # A short key is also an ordinary word, so only its own setting hides it.
            "llm": {"provider": "ollama", "api_key": "${env:}"},
        },
        "tool_args": {"query": "is ${env:} valid?", "page_token": "page-0002"},
    }
    assert hide_credentials(data, {"llm": {"provider": "ollama"}}) is data


def test_what_a_run_said_is_not_read_as_a_key() -> None:
    agent = _agent(fails=False)
    agent.tools_results = [{"result": "r", "next_page_token": "page-0002-of-0009"}]
    event = ToolUsageStartedEvent(
        agent=agent, tool_name="search", tool_args={"page_token": "page-0002-of-0009"}
    )
    data = TraceCollectionListener()._build_event_data(event.type, event, None)

    assert data["tool_args"] == {"page_token": "page-0002-of-0009"}
    assert "planted" not in json.dumps(data, default=str)


def _said(text: str) -> dict[str, BaseEvent]:
    """Each event whose trace data is put together by hand, with ``text`` in it."""
    agent = _agent(fails=False)
    task = Task(name="find", description="d", expected_output="e", agent=agent)
    output = TaskOutput(description="d", raw=text, agent="Researcher")
    return {
        "task_started": TaskStartedEvent(context=text, task=task),
        "task_completed": TaskCompletedEvent(output=output, task=task),
        "agent_execution_started": AgentExecutionStartedEvent(
            agent=agent, task=task, tools=None, task_prompt=text
        ),
        "agent_execution_completed": AgentExecutionCompletedEvent(
            agent=agent, task=task, output=text
        ),
    }


@pytest.mark.parametrize(
    ("kind", "field"),
    [
        ("task_started", "context"),
        ("task_completed", "output_raw"),
        ("agent_execution_started", "task_prompt"),
        ("agent_execution_completed", "output"),
    ],
)
def test_a_key_in_what_a_run_said_is_replaced(kind: str, field: str) -> None:
    listener = TraceCollectionListener()
    event = _said("401 for https://a.test/v1?api_key=planted-tool-key")[kind]
    plain = _said("no key in this")[kind]

    data = listener._build_event_data(kind, event, event.task)
    same = listener._build_event_data(kind, plain, plain.task)

    assert data[field] == "401 for https://a.test/v1?api_key=${env:}"
    assert same[field] == "no key in this"
    assert data.keys() == same.keys()
    assert {name: data[name] for name in data if name not in (field, "task_id")} == {
        name: same[name] for name in same if name not in (field, "task_id")
    }


@dataclasses.dataclass(slots=True)
class Limits:
    per_minute: int = 5
    token: str = "planted-limits-token"


class LimitedTool(SearchTool):
    limits: Any = None
    password: str = "abc123"


def test_a_tool_with_any_kind_of_setting_is_traced_without_its_keys() -> None:
    agent = _agent(fails=False)
    agent.tools = [LimitedTool(limits=Limits())]
    task = Task(name="find", description="d", expected_output="e", agent=agent)
    agent.crew = Crew(agents=[agent], tasks=[task])
    event = ToolUsageStartedEvent(
        agent=agent, tool_name="search", tool_args={"query": "x"}
    )

    data = TraceCollectionListener()._build_event_data(event.type, event, None)

    assert data["agent"]["tools"][0]["limits"] == {"per_minute": 5, "token": "${env:}"}
    assert data["agent"]["tools"][0]["password"] == "${env:}"
    # Under the crew the tool is there as text, where a short password is replaced
    # after its name.
    text = json.dumps(data["agent"]["crew"], default=str)
    assert "Limits(per_minute=5, token='${env:}')" in text
    assert "password='${env:}'" in text
    assert "planted" not in text and "abc123" not in text


def test_a_short_credential_is_replaced_only_after_its_name() -> None:
    settings = {"name": "abc123", "password": "abc123", "limit": 10}
    data = {
        "password": "abc123",
        "tool": "DbTool(name='abc123', password='abc123', old_password='abc123')",
        "config": '{"password": "abc123", "user": "abc123"}',
        "said": "abc123 is the name, and password=abc1234 is another one",
    }

    assert hide_credentials(data, settings) == {
        "password": "${env:}",
        "tool": "DbTool(name='abc123', password='${env:}', old_password='abc123')",
        "config": '{"password": "${env:}", "user": "abc123"}',
        "said": "abc123 is the name, and password=abc1234 is another one",
    }


def test_a_short_credential_in_command_arguments_is_replaced_after_its_flag() -> None:
    settings = {"args": ["--token", "abc123", "TOKEN=abc124", "--port", "8080"]}
    data = {
        "args": "['--token', 'abc123', 'TOKEN=abc124', '--port', '8080']",
        "command": "srv --token abc123 --port 8080",
        "said": "abc123 and 8080 are in no setting here",
    }

    assert hide_credentials(data, settings) == {
        "args": "['--token', '${env:}', 'TOKEN=${env:}', '--port', '8080']",
        "command": "srv --token ${env:} --port 8080",
        "said": "abc123 and 8080 are in no setting here",
    }


def test_the_login_of_a_url_that_a_variable_holds_is_replaced_on_its_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    url = "postgres://dbuser:planted-password@db.invalid/app"
    monkeypatch.setenv("PLANTED_DB_URL", url)
    data = {
        "db_url": url,
        "tool": f"DbTool(db_url='{url}')",
        "output": "connected to db.invalid as dbuser with planted-password",
    }

    assert hide_credentials(data, {"db_url": url}) == {
        "db_url": "${env:PLANTED_DB_URL}",
        "tool": "DbTool(db_url='${env:PLANTED_DB_URL}')",
        "output": "connected to db.invalid as dbuser with ${env:}",
    }


@pytest.mark.parametrize(
    "key", ["planted\\with-a-backslash", "planted'with\"both-quotes", "planted\nline"]
)
def test_a_credential_is_replaced_as_repr_writes_it(key: str) -> None:
    data = {"api_key": key, "tool": f"SearchTool(name='search', api_key={key!r})"}

    assert hide_credentials(data, {"api_key": key}) == {
        "api_key": "${env:}",
        "tool": "SearchTool(name='search', api_key='${env:}')",
    }


def test_a_plain_value_among_credentials_is_replaced_only_under_its_name() -> None:
    env = {"REGION": "eu-north-9", "API_TOKEN": "planted-env-token"}
    headers = {"X-Tenant": "acme-east", "X-Upstream": "Bearer planted-upstream"}
    data = {
        "env": env,
        "server": f"Server(env={env!r}, headers={headers!r})",
        "tool_args": {"query": "machines of acme-east in eu-north-9"},
        "output": "eu-north-9a has 3, says planted-env-token and planted-upstream",
    }

    assert hide_credentials(data, {"env": env, "headers": headers}) == {
        "env": {"REGION": "${env:}", "API_TOKEN": "${env:}"},
        "server": (
            "Server(env={'REGION': '${env:}', 'API_TOKEN': '${env:}'}, "
            "headers={'X-Tenant': '${env:}', 'X-Upstream': '${env:}'})"
        ),
        "tool_args": {"query": "machines of acme-east in eu-north-9"},
        "output": "eu-north-9a has 3, says ${env:} and ${env:}",
    }


def test_a_trace_and_a_frame_of_a_tool_call_keep_what_is_no_credential() -> None:
    agent = _agent(fails=False)
    agent.mcps = [
        MCPServerStdio(
            command="srv",
            args=["--token", "abc123"],
            env={"REGION": "eu-north-9", "API_TOKEN": "planted-env-token"},
        )
    ]
    event = ToolUsageStartedEvent(
        agent=agent, tool_name="search", tool_args={"query": "machines in eu-north-9"}
    )

    for data in (
        TraceCollectionListener()._build_event_data(event.type, event, None),
        stream_frame_from_event(event).data,
    ):
        text = json.dumps(data, default=str)
        assert data["tool_args"] == {"query": "machines in eu-north-9"}
        assert data["agent"]["mcps"][0]["command"] == "srv"
        assert "planted" not in text and "abc123" not in text
