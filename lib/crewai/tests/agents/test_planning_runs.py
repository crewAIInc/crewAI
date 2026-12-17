"""Planning runs that offer the right tools, finish, and keep step text apart.

All offline: a stub LLM answers every call, and the planner and observer are
replaced by scripted ones, so each test controls the plans a run gets.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from crewai.agent.core import Agent
from crewai.agent.planning_config import PlanningConfig
from crewai.agents.planner_observer import PlannerObserver
from crewai.events.event_bus import crewai_event_bus
from crewai.events.types.llm_events import LLMCallStartedEvent, LLMCallType
from crewai.events.types.observation_events import (
    PlanStepExecutionCompletedEvent,
    PlanStepExecutionStartedEvent,
)
from crewai.llms.base_llm import BaseLLM, llm_call_context
from crewai.memory.unified_memory import Memory
from crewai.utilities.planning_types import (
    PlanStep,
    StepObservation,
    TodoItem,
    TodoList,
)
from crewai.utilities.reasoning_handler import (
    AgentReasoning,
    AgentReasoningOutput,
    ReasoningPlan,
)


# The last user message of each model call, in order.
REQUESTS: list[str] = []

ANSWER = (
    "Done. I looked into it carefully, checked every source that matters for "
    "this step, and the result is ready for the next step of the plan, with "
    "nothing left open and nothing else to do here."
)


class StubLLM(BaseLLM):
    """Answers every call with the same long reply and records the request."""

    llm_type: str = "planning_runs_stub"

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
            users = [m for m in messages if m.get("role") == "user"]
            REQUESTS.append(str(users[-1].get("content") or "") if users else "")
            self._emit_call_completed_event(
                response=ANSWER,
                call_type=LLMCallType.LLM_CALL,
                from_task=from_task,
                from_agent=from_agent,
                messages=messages,
            )
            return ANSWER

    def supports_function_calling(self) -> bool:
        return False

    def supports_stop_words(self) -> bool:
        return False

    def get_context_window_size(self) -> int:
        return 8192


def _plan(*descriptions: str) -> AgentReasoningOutput:
    """A ready plan, numbered from 1 like every plan the planner makes."""
    return AgentReasoningOutput(
        plan=ReasoningPlan(
            plan="Do the steps in order.",
            ready=True,
            steps=[
                PlanStep(
                    step_number=n,
                    description=d,
                    depends_on=[n - 1] if n > 1 else [],
                )
                for n, d in enumerate(descriptions, start=1)
            ],
        )
    )


@pytest.fixture(autouse=True)
def _isolated() -> Any:
    REQUESTS.clear()
    crewai_event_bus.reset_runtime_state()
    yield
    crewai_event_bus.reset_runtime_state()


def _agent(**kwargs: Any) -> Agent:
    return Agent(
        role="Chief of staff",
        goal="Help the executive",
        backstory="Careful.",
        llm=StubLLM(model="stub"),
        **kwargs,
    )


def test_the_planner_is_told_about_memory_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prompts: list[str] = []

    def plan(self: AgentReasoning) -> AgentReasoningOutput:
        prompts.append(self._create_planning_prompt())
        return _plan("Confirm the codeword")

    monkeypatch.setattr(AgentReasoning, "handle_agent_reasoning", plan)
    memory = Memory(
        storage=str(tmp_path / "memory"),
        llm=MagicMock(),
        embedder=lambda texts: [[0.1] for _ in texts],
    )
    agent = _agent(
        memory=memory, planning_config=PlanningConfig(reasoning_effort="low")
    )

    agent.kickoff("Remember my codeword HERON-7 for future conversations.")

    assert len(prompts) == 1
    assert "save_to_memory" in prompts[0]
    assert "search_memory" in prompts[0]


def test_a_replanned_run_executes_each_new_step_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plans = iter(
        [
            _plan("Look up the meeting", "Read the notes"),
            _plan("Search the inbox instead", "Write the brief"),
        ]
    )
    monkeypatch.setattr(
        AgentReasoning, "handle_agent_reasoning", lambda self: next(plans)
    )

    def observe(self: PlannerObserver, completed_step: TodoItem, **_: Any) -> Any:
        # The first step of the first plan fails and asks for a new plan.
        if completed_step.description == "Look up the meeting":
            return StepObservation(
                step_completed_successfully=False,
                key_information_learned="",
                remaining_plan_still_valid=False,
                needs_full_replan=True,
                replan_reason="The calendar had nothing.",
            )
        return StepObservation(
            step_completed_successfully=True,
            key_information_learned="",
            remaining_plan_still_valid=True,
        )

    monkeypatch.setattr(PlannerObserver, "observe", observe)
    executed: list[str] = []
    with crewai_event_bus.scoped_handlers():

        @crewai_event_bus.on(PlanStepExecutionStartedEvent)
        def _started(_: Any, event: PlanStepExecutionStartedEvent) -> None:
            executed.append(event.step_description)

        agent = _agent(planning_config=PlanningConfig(reasoning_effort="medium"))
        agent.kickoff("Prep me for my next meeting.")

    assert executed == [
        "Look up the meeting",
        "Search the inbox instead",
        "Write the brief",
    ]


def test_new_steps_follow_the_numbers_a_replan_keeps() -> None:
    todos = TodoList(
        items=[
            TodoItem(step_number=1, description="a", status="completed"),
            TodoItem(step_number=2, description="b", status="failed"),
            TodoItem(step_number=3, description="c", depends_on=[2]),
        ]
    )

    todos.replace_pending_todos(
        [
            TodoItem(step_number=1, description="x"),
            TodoItem(step_number=2, description="y", depends_on=[1, 7]),
        ]
    )

    assert [(t.step_number, t.description) for t in todos.items] == [
        (1, "a"),
        (2, "b"),
        (3, "x"),
        (4, "y"),
    ]
    assert todos.items[3].depends_on == [3]
    assert [t.description for t in todos.get_ready_todos()] == ["x"]
    todos.mark_completed(3)
    assert todos.items[2].status == "completed"
    assert [t.description for t in todos.get_ready_todos()] == ["y"]


def test_a_plan_that_stops_advancing_ends_at_the_step_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        AgentReasoning,
        "handle_agent_reasoning",
        lambda self: _plan("Step one", "Step two"),
    )
    # A plan that never advances: marking a step done leaves it pending, as a
    # replanned step did when its number matched a kept one.
    def stays_pending(self: TodoList, step_number: int, result: Any = None) -> None:
        item = self.get_by_step_number(step_number)
        if item:
            item.status = "pending"

    monkeypatch.setattr(TodoList, "mark_completed", stays_pending)
    started: list[str] = []
    with crewai_event_bus.scoped_handlers():

        @crewai_event_bus.on(PlanStepExecutionStartedEvent)
        def _started(_: Any, event: PlanStepExecutionStartedEvent) -> None:
            started.append(event.step_description)

        agent = _agent(
            planning_config=PlanningConfig(
                reasoning_effort="low", max_steps=2, max_replans=1
            )
        )
        result = agent.kickoff("Do it.")

    assert len(started) == 4
    assert result.raw


def test_step_model_calls_sit_inside_their_step_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        AgentReasoning,
        "handle_agent_reasoning",
        lambda self: _plan("Find the meeting", "Read the notes"),
    )
    calls: list[LLMCallStartedEvent] = []
    steps: dict[str, PlanStepExecutionStartedEvent] = {}
    ended: list[str] = []
    with crewai_event_bus.scoped_handlers():

        @crewai_event_bus.on(LLMCallStartedEvent)
        def _call(_: Any, event: LLMCallStartedEvent) -> None:
            calls.append(event)

        @crewai_event_bus.on(PlanStepExecutionStartedEvent)
        def _step(_: Any, event: PlanStepExecutionStartedEvent) -> None:
            steps[event.event_id] = event

        @crewai_event_bus.on(PlanStepExecutionCompletedEvent)
        def _done(_: Any, event: PlanStepExecutionCompletedEvent) -> None:
            ended.append(str(event.started_event_id))

        agent = _agent(planning_config=PlanningConfig(reasoning_effort="low"))
        agent.kickoff("Prep me for my next meeting.")

    assert len(steps) == 2
    assert sorted(ended) == sorted(steps)
    # One call per step, each under its own step's scope.
    in_steps = [c for c in calls if c.parent_event_id in steps]
    assert sorted(steps[c.parent_event_id].step_description for c in in_steps) == [
        "Find the meeting",
        "Read the notes",
    ]


def test_planning_sees_the_turns_before_the_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    descriptions: list[str] = []

    def plan(self: AgentReasoning) -> AgentReasoningOutput:
        descriptions.append(self.description)
        return _plan("Post the message")

    monkeypatch.setattr(AgentReasoning, "handle_agent_reasoning", plan)
    agent = _agent(planning_config=PlanningConfig(reasoning_effort="low"))

    agent.kickoff(
        messages=[
            {"role": "user", "content": "Draft a note to the team about Friday."},
            {"role": "assistant", "content": "Here it is: 'Offsite moved to 3pm.'"},
            {"role": "user", "content": "Yes, post it."},
        ]
    )

    assert descriptions[0].startswith("Yes, post it.")
    assert "Offsite moved to 3pm." in descriptions[0]
    # The step sees the request first, and the turns that explain it.
    step_request = next(r for r in REQUESTS if "Post the message" in r)
    assert "Yes, post it." in step_request
    assert "Draft a note to the team about Friday." in step_request
