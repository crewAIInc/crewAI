"""Exercise Crew JSON logging without a model service or real file tools."""

import asyncio
import json
from pathlib import Path
from typing import Any

from crewai import Agent, Crew, Task
from crewai.hooks.tool_hooks import (
    ToolCallHookContext,
    register_before_tool_call_hook,
    unregister_before_tool_call_hook,
)
from crewai.llms.base_llm import BaseLLM
from crewai.tools import tool
from crewai.tools.tool_failure import ToolFailure
from crewai.utilities.agent_utils import (
    convert_tools_to_openai_schema,
    execute_single_native_tool_call,
)
import pytest


class ScriptedLLM(BaseLLM):
    def __init__(self, names: list[str], native: bool) -> None:
        super().__init__(model="offline")
        self.names = iter(names)
        self.native = native

    def supports_function_calling(self) -> bool:
        return self.native

    def call(self, messages: Any, **kwargs: Any) -> Any:
        name = next(self.names, None)
        if name is None:
            return "Final Answer: done"
        args = json.dumps({"name": "private-input"})
        if not self.native:
            return f"Thought: use the tool\nAction: {name}\nAction Input: {args}"
        return [
            {
                "id": f"call_{name}",
                "type": "function",
                "function": {"name": name, "arguments": args},
            }
        ]

    async def acall(self, messages: Any, **kwargs: Any) -> Any:
        return self.call(messages, **kwargs)


def make_crew(path: Path, names: list[str], native: bool = True) -> Crew:
    @tool
    def read_note(name: str) -> str:
        """Read an office note."""
        return "private-output"

    @tool
    def delete_file(name: str) -> str:
        """Simulate a host refusing a deletion."""
        raise PermissionError("private-denial")

    @tool
    def lookup(name: str) -> ToolFailure:
        """Report an unsuccessful lookup."""
        return ToolFailure(message="private-failure")

    @tool
    def send_note(name: str) -> str:
        """Simulate an ordinary tool exception."""
        raise RuntimeError("private-error")

    agent = Agent(
        role="Clerk",
        goal="Process notes",
        backstory="Office clerk",
        llm=ScriptedLLM(names, native),
        tools=[read_note, delete_file, lookup, send_note],
    )
    task = Task(
        name="notes", description="Check notes", expected_output="Summary", agent=agent
    )
    return Crew(agents=[agent], tasks=[task], output_log_file=str(path))


@pytest.mark.parametrize("native", [True, False], ids=["native", "react"])
@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
def test_json_records_tool_outcomes_once_without_payloads(
    tmp_path: Path, native: bool, use_async: bool
) -> None:
    path = tmp_path / "crew.json"
    crew = make_crew(path, ["read_note", "delete_file", "lookup", "send_note"], native)
    if use_async:
        asyncio.run(crew.akickoff())
    else:
        crew.kickoff()

    data = path.read_text(encoding="utf-8")
    entries = json.loads(data)
    assert [(row.get("tool"), row["status"]) for row in entries] == [
        (None, "started"),
        ("read_note", "success"),
        ("delete_file", "refused"),
        ("lookup", "error"),
        ("send_note", "error"),
        (None, "completed"),
    ]
    assert all(
        row["agent"] == "Clerk" and row["task_name"] == "notes" for row in entries
    )
    assert "private-" not in data


def test_text_log_keeps_task_entries_only(tmp_path: Path) -> None:
    path = tmp_path / "crew.txt"
    make_crew(path, ["read_note"]).kickoff()
    data = path.read_text(encoding="utf-8")
    assert "started" in data and "completed" in data
    assert "read_note" not in data


def test_shared_native_executor_logs_a_refusal(tmp_path: Path) -> None:
    path = tmp_path / "crew.json"
    crew = make_crew(path, [])
    agent = crew.agents[0]
    _, functions, _ = convert_tools_to_openai_schema(agent.tools)
    execute_single_native_tool_call(
        {
            "id": "call_1",
            "type": "function",
            "function": {
                "name": "delete_file",
                "arguments": '{"name":"private-input"}',
            },
        },
        available_functions=functions,
        original_tools=agent.tools,
        structured_tools=None,
        tools_handler=None,
        agent=agent,
        task=crew.tasks[0],
        crew=crew,
        event_source=agent,
    )
    [entry] = json.loads(path.read_text(encoding="utf-8"))
    assert (entry["tool"], entry["status"]) == ("delete_file", "refused")


@pytest.mark.parametrize("native", [True, False], ids=["native", "react"])
def test_hook_refusal_is_not_logged_as_success(tmp_path: Path, native: bool) -> None:
    def block(context: ToolCallHookContext) -> bool:
        return False

    path = tmp_path / "crew.json"
    register_before_tool_call_hook(block)
    try:
        make_crew(path, ["read_note"], native).kickoff()
    finally:
        unregister_before_tool_call_hook(block)

    entries = json.loads(path.read_text(encoding="utf-8"))
    assert [row["status"] for row in entries] == ["started", "refused", "completed"]
