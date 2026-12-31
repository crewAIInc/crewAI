from pathlib import Path

from crewai import Agent, CheckpointConfig, Crew, Task
from crewai.state.runtime import RuntimeState
import pytest

from crewai_tools import WaitTool


def test_crew_with_a_wait_tool_restores_without_the_callback_opt_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CREWAI_DESERIALIZE_CALLBACKS", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    agent = Agent(
        role="Operator",
        goal="Run jobs",
        backstory="Patient.",
        llm="gpt-4o-mini",
        tools=[WaitTool(max_seconds=60)],
    )
    task = Task(description="Wait for the job", expected_output="done", agent=agent)
    crew = Crew(agents=[agent], tasks=[task])
    location = RuntimeState(root=[crew]).checkpoint(str(tmp_path))

    restored = Crew.from_checkpoint(CheckpointConfig(restore_from=location))

    tool = restored.agents[0].tools[0]
    assert isinstance(tool, WaitTool)
    assert tool.max_seconds == 60
    assert tool.cache_function({}, "Waited 1 second.") is False
