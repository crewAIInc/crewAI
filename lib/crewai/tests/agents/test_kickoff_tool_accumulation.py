"""Agent.kickoff() does not accumulate platform tools across runs."""

from typing import Any

import pytest

from crewai import Agent
from crewai.llms.base_llm import BaseLLM
from crewai.tools import BaseTool


class _PlatformTool(BaseTool):
    name: str = "platform_tool"
    description: str = "A tool resolved from the agent's platform apps."

    def _run(self) -> str:
        return "ok"


class _ScriptedLLM(BaseLLM):
    def call(
        self,
        messages: Any,
        tools: Any = None,
        callbacks: Any = None,
        available_functions: Any = None,
        from_task: Any = None,
        from_agent: Any = None,
        response_model: Any = None,
    ) -> str:
        if "Thought:" in str(messages):
            return "Thought: done\nFinal Answer: done"
        return "Final Answer: done"

    def supports_function_calling(self) -> bool:
        return False

    def supports_stop_words(self) -> bool:
        return False

    def get_context_window_size(self) -> int:
        return 4096


def test_platform_tools_do_not_accumulate_across_kickoffs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each kickoff gets the platform tools once; the agent keeps none of them."""
    agent = Agent(
        role="Researcher",
        goal="Use connected apps",
        backstory="Reads from the team's tools.",
        apps=["gmail"],
        llm=_ScriptedLLM(model="scripted"),
    )
    resolved: list[list[str]] = []

    def get_platform_tools(self: Agent, apps: list[str]) -> list[BaseTool]:
        resolved.append(list(apps))
        return [_PlatformTool()]

    monkeypatch.setattr(Agent, "get_platform_tools", get_platform_tools)

    first = agent.kickoff("first request")
    second = agent.kickoff("second request")

    assert len(resolved) == 2
    assert first.raw == "done"
    assert second.raw == "done"
    assert agent.tools is None or agent.tools == []
