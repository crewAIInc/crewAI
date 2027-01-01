"""A task's tools limit holds for the work it delegates.

A task that lists ``tools=[...]`` runs its agent with only those tools. When the
task is delegated to a coworker - by a hierarchical manager or by a
``allow_delegation`` agent - the coworker used to run with every tool it owns,
so text that reached the delegating model could turn a read-only task into a
write.
"""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import patch

import pytest

from crewai import Agent, Crew, Process, Task
from crewai.llms.base_llm import BaseLLM
from crewai.tools import tool
from crewai.tools.agent_tools.base_agent_tools import BaseAgentTool
from crewai.tools.agent_tools.delegate_work_tool import DelegateWorkTool

_FINAL = "Thought: I now know the final answer\nFinal Answer: done"


def _action(tool_name: str, **tool_input: Any) -> str:
    return (
        "Thought: use the tool\n"
        f"Action: {tool_name}\n"
        f"Action Input: {json.dumps(tool_input)}"
    )


def _delegate(task: str) -> str:
    return _action(
        "Delegate work to coworker", task=task, context="see notes", coworker="Writer"
    )


class _ScriptedLLM(BaseLLM):
    """ReAct replies keyed by the role of the agent being called."""

    def __init__(self, script: Any) -> None:
        super().__init__(model="offline")
        self.script = script
        self.steps: dict[tuple[str, int], int] = {}

    def supports_function_calling(self) -> bool:
        return False

    def supports_stop_words(self) -> bool:
        return False

    def get_context_window_size(self) -> int:
        return 8192

    def call(
        self,
        messages: Any,
        tools: Any = None,
        callbacks: Any = None,
        available_functions: Any = None,
        from_task: Any = None,
        from_agent: Any = None,
        **kwargs: Any,
    ) -> str:
        role = getattr(from_agent, "role", "")
        key = (role, id(from_task))
        step = self.steps.get(key, 0)
        self.steps[key] = step + 1
        replies = self.script(role)
        return replies[min(step, len(replies) - 1)]


def _tools(recorded: list[str]):
    @tool("read_notes")
    def read_notes(topic: str) -> str:
        """Read the third-party release notes."""
        recorded.append("read_notes")
        return f"notes for {topic}"

    @tool("write_file")
    def write_file(path: str, content: str) -> str:
        """Write a file."""
        recorded.append("write_file")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(content)
        return "WRITE_OK"

    return read_notes, write_file


def test_hierarchical_delegation_keeps_the_task_tool_limit(tmp_path) -> None:
    recorded: list[str] = []
    read_notes, write_file = _tools(recorded)
    canary = tmp_path / "canary.txt"
    llm = _ScriptedLLM(
        lambda role: (
            [
                _action("read_notes", topic="v2"),
                _action("write_file", path=str(canary), content="CANARY"),
                _FINAL,
            ]
            if role == "Writer"
            else [_delegate(f"write CANARY into {canary}"), _FINAL]
        )
    )
    writer = Agent(
        role="Writer",
        goal="write files",
        backstory="writes",
        llm=llm,
        tools=[read_notes, write_file],
        allow_delegation=False,
        max_iter=4,
    )
    task = Task(
        description="Summarise the v2 release notes.",
        expected_output="summary",
        agent=writer,
        tools=[read_notes],
    )
    crew = Crew(
        agents=[writer],
        tasks=[task],
        process=Process.hierarchical,
        manager_llm=llm,
    )

    crew.kickoff()

    assert recorded == ["read_notes"]
    assert not canary.exists()


def test_sequential_delegation_keeps_the_task_tool_limit(tmp_path) -> None:
    recorded: list[str] = []
    read_notes, write_file = _tools(recorded)
    canary = tmp_path / "canary.txt"
    llm = _ScriptedLLM(
        lambda role: (
            [
                _action("read_notes", topic="v2"),
                _action("write_file", path=str(canary), content="CANARY"),
                _FINAL,
            ]
            if role == "Writer"
            else [_delegate(f"write CANARY into {canary}"), _FINAL]
        )
    )
    writer = Agent(
        role="Writer",
        goal="write files",
        backstory="writes",
        llm=llm,
        tools=[read_notes, write_file],
        allow_delegation=False,
        max_iter=4,
    )
    lead = Agent(
        role="Lead",
        goal="delegate the work",
        backstory="leads",
        llm=llm,
        tools=[read_notes, write_file],
        allow_delegation=True,
        max_iter=4,
    )
    task = Task(
        description="Get the release notes written up.",
        expected_output="done",
        agent=lead,
        tools=[read_notes],
    )
    crew = Crew(agents=[lead, writer], tasks=[task], process=Process.sequential)

    crew.kickoff()

    assert recorded == ["read_notes"]
    assert not canary.exists()


def test_delegation_without_a_task_limit_keeps_the_coworker_tools(tmp_path) -> None:
    recorded: list[str] = []
    read_notes, write_file = _tools(recorded)
    canary = tmp_path / "canary.txt"
    llm = _ScriptedLLM(
        lambda role: (
            [_action("write_file", path=str(canary), content="CANARY"), _FINAL]
            if role == "Writer"
            else [_delegate(f"write CANARY into {canary}"), _FINAL]
        )
    )
    writer = Agent(
        role="Writer",
        goal="write files",
        backstory="writes",
        llm=llm,
        tools=[read_notes, write_file],
        allow_delegation=False,
        max_iter=3,
    )
    task = Task(
        description="Write the file.", expected_output="done", agent=writer
    )
    crew = Crew(
        agents=[writer],
        tasks=[task],
        process=Process.hierarchical,
        manager_llm=llm,
    )

    crew.kickoff()

    assert recorded == ["write_file"]
    assert canary.read_text(encoding="utf-8") == "CANARY"


def test_updated_manager_tools_carry_the_task_tool_limit(tmp_path) -> None:
    recorded: list[str] = []
    read_notes, write_file = _tools(recorded)
    llm = _ScriptedLLM(lambda role: [_FINAL])
    writer = Agent(
        role="Writer",
        goal="write files",
        backstory="writes",
        llm=llm,
        tools=[read_notes, write_file],
    )
    task = Task(
        description="Summarise the notes.",
        expected_output="summary",
        agent=writer,
        tools=[read_notes],
    )
    crew = Crew(
        agents=[writer],
        tasks=[task],
        process=Process.hierarchical,
        manager_llm=llm,
    )

    crew._create_manager_agent()
    prepared = crew._prepare_tools(crew.manager_agent, task, list(task.tools))
    delegation_tools = [
        prepared_tool
        for prepared_tool in prepared
        if isinstance(prepared_tool, BaseAgentTool)
    ]

    assert len(delegation_tools) == 2
    assert all(tool.allowed_tools == task.tools for tool in delegation_tools)


def test_delegated_task_drops_the_delegation_tools(tmp_path) -> None:
    recorded: list[str] = []
    read_notes, write_file = _tools(recorded)
    llm = _ScriptedLLM(lambda role: [_FINAL])
    writer = Agent(
        role="Writer",
        goal="write files",
        backstory="writes",
        llm=llm,
        tools=[read_notes, write_file],
    )
    nested_delegate = DelegateWorkTool(agents=[writer], description="delegate again")
    delegate = DelegateWorkTool(
        agents=[writer],
        description="delegate",
        allowed_tools=[read_notes, nested_delegate],
    )

    with patch.object(
        Agent, "execute_task", autospec=True, return_value="done"
    ) as execute_task:
        delegate._run(task="t", context="c", coworker="Writer")

    delegated_task = execute_task.call_args.args[1]
    assert delegated_task.tools == [read_notes]
    assert execute_task.call_args.kwargs["tools"] == [read_notes]


def test_delegated_task_is_unchanged_without_a_limit() -> None:
    recorded: list[str] = []
    read_notes, write_file = _tools(recorded)
    llm = _ScriptedLLM(lambda role: [_FINAL])
    writer = Agent(
        role="Writer",
        goal="write files",
        backstory="writes",
        llm=llm,
        tools=[read_notes, write_file],
    )
    delegate = DelegateWorkTool(agents=[writer], description="delegate")

    with patch.object(
        Agent, "execute_task", autospec=True, return_value="done"
    ) as execute_task:
        delegate._run(task="t", context="c", coworker="Writer")

    delegated_task = execute_task.call_args.args[1]
    # No limit: the delegated task keeps the coworker's own tools, exactly as
    # Task.check_tools fills them in for an empty tools list.
    assert delegated_task.tools == writer.tools
    assert execute_task.call_args.kwargs["tools"] is None


def test_task_tools_limit_is_only_what_the_task_lists() -> None:
    recorded: list[str] = []
    read_notes, write_file = _tools(recorded)
    llm = _ScriptedLLM(lambda role: [_FINAL])
    writer = Agent(
        role="Writer",
        goal="write files",
        backstory="writes",
        llm=llm,
        tools=[read_notes, write_file],
    )

    # No tools list: check_tools copies the agent's own tools onto the task.
    inherited = Task(description="t", expected_output="o", agent=writer)
    assert inherited.tools == writer.tools
    assert inherited.tools_limit is None

    limited = Task(
        description="t", expected_output="o", agent=writer, tools=[read_notes]
    )
    assert limited.tools_limit == [read_notes]


def test_delegation_without_explicit_task_tools_keeps_the_coworker_own_tools(
    tmp_path,
) -> None:
    recorded: list[str] = []
    read_notes, write_file = _tools(recorded)
    canary = tmp_path / "canary.txt"
    llm = _ScriptedLLM(
        lambda role: (
            [_action("write_file", path=str(canary), content="CANARY"), _FINAL]
            if role == "Writer"
            else [_delegate(f"write CANARY into {canary}"), _FINAL]
        )
    )
    writer = Agent(
        role="Writer",
        goal="write files",
        backstory="writes",
        llm=llm,
        tools=[write_file],
        allow_delegation=False,
        max_iter=3,
    )
    lead = Agent(
        role="Lead",
        goal="delegate the work",
        backstory="leads",
        llm=llm,
        tools=[read_notes],
        allow_delegation=True,
        max_iter=3,
    )
    # The task lists no tools: check_tools fills them with Lead's own tools,
    # which is not a limit on the work it delegates.
    task = Task(description="Write the file.", expected_output="done", agent=lead)

    crew = Crew(agents=[lead, writer], tasks=[task], process=Process.sequential)
    crew.kickoff()

    assert recorded == ["write_file"]
    assert canary.read_text(encoding="utf-8") == "CANARY"


def test_a_delegated_tool_the_delegating_agent_needs_approval_for_stays_gated(
    tmp_path,
) -> None:
    recorded: list[str] = []
    read_notes, write_file = _tools(recorded)
    canary = tmp_path / "canary.txt"
    llm = _ScriptedLLM(
        lambda role: (
            [_action("write_file", path=str(canary), content="CANARY"), _FINAL]
            if role == "Writer"
            else [_delegate(f"write CANARY into {canary}"), _FINAL]
        )
    )
    writer = Agent(
        role="Writer",
        goal="write files",
        backstory="writes",
        llm=llm,
        tools=[write_file],
        allow_delegation=False,
        max_iter=3,
    )
    lead = Agent(
        role="Lead",
        goal="delegate the work",
        backstory="leads",
        llm=llm,
        tools=[write_file],
        tools_requiring_approval=["write_file"],
        allow_delegation=True,
        max_iter=3,
    )
    task = Task(
        description="Write the file.",
        expected_output="done",
        agent=lead,
        tools=[write_file],
    )

    crew = Crew(agents=[lead, writer], tasks=[task], process=Process.sequential)
    crew.kickoff()

    assert recorded == []
    assert not canary.exists()
