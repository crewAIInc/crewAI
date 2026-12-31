"""Resuming from automatic checkpoints: signals, crews in a flow, structured output.

All offline: a stub LLM answers every call, and is registered as an LLM type
so a restored agent gets the stub back instead of a provider LLM.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
import signal
import time
from typing import Any

from pydantic import BaseModel
import pytest

from crewai.agent.core import Agent
from crewai.agents.agent_builder import base_agent
from crewai.crew import Crew
from crewai.events.event_bus import crewai_event_bus
from crewai.events.types.checkpoint_events import CheckpointCompletedEvent
from crewai.flow.flow import Flow, listen, start
from crewai.llms.base_llm import BaseLLM
from crewai.state.checkpoint_config import CheckpointConfig
from crewai.state.checkpoint_listener import _do_checkpoint
from crewai.state.runtime import RuntimeState
from crewai.task import Task
from crewai.telemetry.telemetry import Telemetry


class Verdict(BaseModel):
    verdict: str


# Names of the tasks the stub answered, in order.
CALLS: list[str] = []
# Seconds the stub sleeps per task name, to decide which async task finishes first.
DELAY: dict[str, float] = {}
# The prompt each task's LLM call received.
PROMPTS: dict[str, str] = {}
# Task names whose LLM call sends this process a SIGTERM (once each).
SIGTERM_DURING: set[str] = set()


class StubLLM(BaseLLM):
    """Answers every call with a final answer naming the task."""

    llm_type: str = "checkpoint_resume_stub"

    def call(
        self,
        messages: Any,
        tools: Any = None,
        callbacks: Any = None,
        available_functions: Any = None,
        from_task: Task | None = None,
        from_agent: Any = None,
        response_model: Any = None,
    ) -> str:
        name = from_task.name if from_task is not None else "no task"
        CALLS.append(name)
        PROMPTS[name] = str(messages)
        if name in DELAY:
            time.sleep(DELAY[name])
        if name in SIGTERM_DURING:
            SIGTERM_DURING.discard(name)
            os.kill(os.getpid(), signal.SIGTERM)
        return f'Final Answer: {{"verdict": "{name}"}}'

    def supports_function_calling(self) -> bool:
        return False

    def supports_stop_words(self) -> bool:
        return False

    def get_context_window_size(self) -> int:
        return 8192


def _crew(
    prefix: str,
    location: Path,
    on_events: list[str],
    output_pydantic: type[BaseModel] | None = None,
) -> Crew:
    agent = Agent(role=f"{prefix} reviewer", goal="g", backstory="b", llm=StubLLM(model="stub"))
    tasks = [
        Task(
            name=f"{prefix}{n}",
            description=f"{prefix} step {n}",
            expected_output="a verdict",
            agent=agent,
            output_pydantic=output_pydantic,
        )
        for n in (1, 2)
    ]
    return Crew(
        agents=[agent],
        tasks=tasks,
        verbose=False,
        checkpoint=CheckpointConfig(location=str(location), on_events=on_events),
    )


def _saved_after(task_name: str) -> list[str]:
    """Record where each checkpoint written after ``task_name`` completes went."""
    saved: list[str] = []

    @crewai_event_bus.on(CheckpointCompletedEvent)
    def _record(source: Any, event: CheckpointCompletedEvent) -> None:
        if event.task_name == task_name:
            saved.append(event.location)

    return saved


@pytest.fixture(autouse=True)
def _isolated(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setitem(
        base_agent._LLM_TYPE_REGISTRY,
        "checkpoint_resume_stub",
        f"{__name__}.StubLLM",
    )
    # The listener registers on the bus once; the root conftest clears the
    # bus after each test, so let this test register it again.
    monkeypatch.setattr("crewai.state.checkpoint_listener._handlers_registered", False)
    crewai_event_bus.reset_runtime_state()
    CALLS.clear()
    DELAY.clear()
    PROMPTS.clear()
    SIGTERM_DURING.clear()
    yield
    crewai_event_bus.reset_runtime_state()


class TestSignalCheckpoint:
    @pytest.fixture
    def sigterm_exits(self, monkeypatch: pytest.MonkeyPatch) -> Any:
        """Make SIGTERM raise SystemExit, and undo crewAI's signal handlers after."""
        signals = [
            getattr(signal, name)
            for name in ("SIGTERM", "SIGINT", "SIGHUP", "SIGTSTP", "SIGCONT")
            if hasattr(signal, name)
        ]
        saved = {sig: signal.getsignal(sig) for sig in signals}

        def _exit(signum: int, frame: Any) -> None:
            raise SystemExit(128 + signum)

        signal.signal(signal.SIGTERM, _exit)
        monkeypatch.setattr(Telemetry, "_instance", None)
        yield
        for sig, handler in saved.items():
            signal.signal(sig, handler)
        Telemetry._instance = None

    def test_sigterm_checkpoint_resumes_the_interrupted_task(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sigterm_exits: Any
    ) -> None:
        monkeypatch.setenv("CREWAI_DISABLE_TELEMETRY", "true")
        crew = _crew("a", tmp_path, on_events=["SIGTERM"])
        SIGTERM_DURING.add("a2")

        with pytest.raises(SystemExit):
            crew.kickoff()

        saved = sorted(tmp_path.rglob("*.json"))
        assert len(saved) == 1
        CALLS.clear()

        restored = Crew.from_checkpoint(CheckpointConfig(restore_from=str(saved[0])))
        result = restored.kickoff()

        assert CALLS == ["a2"]
        assert [t.raw for t in result.tasks_output] == [
            '{"verdict": "a1"}',
            '{"verdict": "a2"}',
        ]


class TestRestoreTheEntityThatCheckpointed:
    def test_crew_restore_picks_the_crew_that_wrote_the_checkpoint(
        self, tmp_path: Path
    ) -> None:
        class TwoCrews(Flow):
            @start()
            def first(self) -> str:
                return _crew("a", tmp_path / "a", ["task_completed"]).kickoff().raw

            @listen(first)
            def second(self, _: str) -> str:
                return _crew("b", tmp_path / "b", ["task_completed"]).kickoff().raw

        saved = _saved_after("b1")
        TwoCrews().kickoff()
        crewai_event_bus.flush()
        assert len(saved) == 1
        CALLS.clear()

        restored = Crew.from_checkpoint(CheckpointConfig(restore_from=saved[0]))
        result = restored.kickoff()

        assert [t.name for t in restored.tasks] == ["b1", "b2"]
        assert CALLS == ["b2"]
        assert result.raw == '{"verdict": "b2"}'

    def test_agent_restore_picks_the_agent_that_wrote_the_checkpoint(
        self, tmp_path: Path
    ) -> None:
        first = Agent(role="first", goal="g", backstory="b", llm=StubLLM(model="stub"))
        second = Agent(role="second", goal="g", backstory="b", llm=StubLLM(model="stub"))
        cfg = CheckpointConfig(location=str(tmp_path), on_events=["task_completed"])
        state = RuntimeState(root=[first, second])

        _do_checkpoint(state, cfg, source=second)
        (saved,) = tmp_path.rglob("*.json")

        restored = Agent.from_checkpoint(CheckpointConfig(restore_from=str(saved)))
        assert restored.role == "second"


class TestStructuredOutputAcrossRestore:
    def test_restored_task_returns_the_original_output_pydantic_class(
        self, tmp_path: Path
    ) -> None:
        crew = _crew("c", tmp_path, ["task_completed"], output_pydantic=Verdict)
        saved = _saved_after("c1")
        crew.kickoff()
        crewai_event_bus.flush()

        restored = Crew.from_checkpoint(CheckpointConfig(restore_from=saved[0]))
        result = restored.kickoff()

        assert restored.tasks[1].output_pydantic is Verdict
        assert isinstance(result.pydantic, Verdict)
        assert result.pydantic.verdict == "c2"

    def test_class_that_cannot_be_imported_is_rebuilt_from_its_schema(
        self, tmp_path: Path
    ) -> None:
        class LocalVerdict(BaseModel):
            verdict: str

        crew = _crew("d", tmp_path, ["task_completed"], output_pydantic=LocalVerdict)
        saved = _saved_after("d1")
        crew.kickoff()
        crewai_event_bus.flush()

        restored = Crew.from_checkpoint(CheckpointConfig(restore_from=saved[0]))
        result = restored.kickoff()

        assert restored.tasks[1].output_pydantic is not LocalVerdict
        assert result.pydantic is not None
        assert result.pydantic.model_dump() == {"verdict": "d2"}


def _async_crew(
    prefix: str, location: Path, on_events: list[str], checkpoint: bool = True
) -> Crew:
    """Two async tasks feeding a briefing task that takes every earlier output."""
    agent = Agent(
        role=f"{prefix} analyst",
        goal="g",
        backstory="b",
        llm=StubLLM(model="stub"),
        max_iter=1,
    )
    tasks = [
        Task(
            name=f"{prefix}_{name}",
            description=f"{prefix} {name}",
            expected_output="notes",
            agent=agent,
            async_execution=True,
        )
        for name in ("research", "industry")
    ]
    tasks.append(
        Task(
            name=f"{prefix}_briefing",
            description=f"{prefix} briefing",
            expected_output="briefing",
            agent=agent,
        )
    )
    return Crew(
        agents=[agent],
        tasks=tasks,
        verbose=False,
        checkpoint=(
            CheckpointConfig(location=str(location), on_events=on_events)
            if checkpoint
            else None
        ),
    )


class TestResumedAsyncTasks:
    @pytest.mark.parametrize(
        ("first_done", "delays", "resumed_calls"),
        [
            (
                "a_research",
                {"a_research": 0.0, "a_industry": 0.4},
                ["a_industry", "a_briefing"],
            ),
            (
                "a_industry",
                {"a_research": 0.4, "a_industry": 0.0},
                ["a_research", "a_briefing"],
            ),
        ],
        ids=["first async task finished first", "second async task finished first"],
    )
    def test_completed_async_task_is_not_run_again(
        self,
        tmp_path: Path,
        first_done: str,
        delays: dict[str, float],
        resumed_calls: list[str],
    ) -> None:
        DELAY.update(delays)
        saved = _saved_after(first_done)
        _async_crew("a", tmp_path / "run", ["task_completed"]).kickoff()
        crewai_event_bus.flush()
        assert len(saved) == 1, saved

        restored = Crew.from_checkpoint(CheckpointConfig(restore_from=saved[0]))
        assert [t.name for t in restored.tasks if t.output is not None] == [first_done]

        CALLS.clear()
        PROMPTS.clear()
        DELAY.clear()
        result = restored.kickoff()

        assert CALLS == resumed_calls
        assert [t.description for t in result.tasks_output] == [
            "a research",
            "a industry",
            "a briefing",
        ]
        briefing_prompt = PROMPTS["a_briefing"]
        assert "a_research" in briefing_prompt
        assert "a_industry" in briefing_prompt
        assert briefing_prompt.index("a_research") < briefing_prompt.index("a_industry")

    def test_completed_async_task_is_not_run_again_on_akickoff(
        self, tmp_path: Path
    ) -> None:
        DELAY.update({"a_research": 0.4, "a_industry": 0.0})
        saved = _saved_after("a_industry")
        _async_crew("a", tmp_path / "run", ["task_completed"]).kickoff()
        crewai_event_bus.flush()
        assert len(saved) == 1, saved

        restored = Crew.from_checkpoint(CheckpointConfig(restore_from=saved[0]))
        CALLS.clear()
        PROMPTS.clear()
        DELAY.clear()
        result = asyncio.run(restored.akickoff())

        assert CALLS == ["a_research", "a_briefing"]
        assert [t.description for t in result.tasks_output] == [
            "a research",
            "a industry",
            "a briefing",
        ]

    def test_second_kickoff_without_checkpointing_runs_every_task_again(
        self, tmp_path: Path
    ) -> None:
        crew = _async_crew("a", tmp_path / "run", ["task_completed"], checkpoint=False)
        crew.kickoff()
        CALLS.clear()

        crew.kickoff()

        assert all(name in CALLS for name in ("a_research", "a_industry", "a_briefing"))
