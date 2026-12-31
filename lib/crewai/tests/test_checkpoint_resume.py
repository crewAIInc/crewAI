"""Resuming from automatic checkpoints: signals, crews in a flow, structured output.

All offline: a stub LLM answers every call, and is registered as an LLM type
so a restored agent gets the stub back instead of a provider LLM.
"""

from __future__ import annotations

import os
from pathlib import Path
import signal
import threading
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


class TestFlowOutputsAcrossRestore:
    def test_listener_gets_the_output_of_the_start_method_it_listens_to(
        self, tmp_path: Path
    ) -> None:
        summarizing = threading.Event()
        customers_recorded = threading.Event()
        received: list[str] = []
        failures = [RuntimeError("provider unavailable")]

        class ReportFlow(Flow):
            @start()
            def load_orders(self) -> str:
                return "orders"

            @start()
            def load_customers(self) -> str:
                # Finishes last: summarize_orders runs once orders are recorded.
                assert summarizing.wait(10)
                return "customers"

            @listen(load_customers)
            def note_customers(self) -> None:
                customers_recorded.set()

            @listen(load_orders)
            def summarize_orders(self, orders: str) -> str:
                received.append(orders)
                summarizing.set()
                assert customers_recorded.wait(10)
                if failures:
                    raise failures.pop()
                return f"summary of {orders}"

        saved: list[str] = []

        @crewai_event_bus.on(CheckpointCompletedEvent)
        def _record(source: Any, event: CheckpointCompletedEvent) -> None:
            saved.append(event.location)

        flow = ReportFlow(
            checkpoint=CheckpointConfig(
                location=str(tmp_path), on_events=["method_execution_failed"]
            )
        )
        with pytest.raises(RuntimeError, match="provider unavailable"):
            flow.kickoff()
        crewai_event_bus.flush()
        assert received == ["orders"]
        assert len(saved) == 1

        restored = ReportFlow.from_checkpoint(CheckpointConfig(restore_from=saved[0]))
        restored.kickoff()

        assert received == ["orders", "orders"]

    @pytest.mark.parametrize(
        ("recorded", "expected"),
        [
            pytest.param(["customers", "orders"], "orders", id="older-checkpoint"),
            pytest.param(
                [{"method": "load_customers", "output": "customers"}],
                None,
                id="only-another-method",
            ),
        ],
    )
    def test_listener_when_its_start_method_has_no_recorded_output(
        self, recorded: list[Any], expected: str | None
    ) -> None:
        received: list[str | None] = []

        class ReportFlow(Flow):
            @start()
            def load_orders(self) -> str:
                raise AssertionError("already completed")

            @listen(load_orders)
            def summarize_orders(self, orders: str | None) -> None:
                received.append(orders)

        flow = ReportFlow()
        flow.checkpoint_completed_methods = {"load_orders"}
        flow.checkpoint_method_outputs = recorded
        flow._restore_from_checkpoint()
        flow.kickoff()

        assert received == [expected]
