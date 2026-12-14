"""Resuming a standalone Agent's kickoff mid-run from a checkpoint."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from crewai import Agent
from crewai.agent.conversation import agent_flow
from crewai.events.event_bus import crewai_event_bus
from crewai.llms.base_llm import BaseLLM
from crewai.state.checkpoint_config import CheckpointConfig
from crewai.tools import BaseTool


_TOOL_RUNS: list[str] = []


@pytest.fixture(autouse=True)
def _fresh_runtime_state() -> None:
    """Drop runtime state and tool runs an earlier test left behind."""
    crewai_event_bus.reset_runtime_state()
    _TOOL_RUNS.clear()


class _EchoTool(BaseTool):
    name: str = "echo"
    description: str = "Echo text back."

    def _run(self, text: str) -> str:
        _TOOL_RUNS.append(text)
        return f"echoed:{text}"


class _EchoThenAnswerLLM(BaseLLM):
    """Calls the echo tool until its result is in the history, then answers.

    Emits ``llm_call_started`` the way provider LLMs do, so checkpoints can
    be taken at each LLM call.
    """

    def __init__(self) -> None:
        super().__init__(model="stub")
        self.calls: list[list[Any]] = []

    def call(self, messages: Any, *args: Any, **kwargs: Any) -> str:
        self._emit_call_started_event(
            messages=messages,
            from_agent=kwargs.get("from_agent"),
            from_task=kwargs.get("from_task"),
        )
        history = messages if isinstance(messages, list) else [messages]
        self.calls.append(history)
        if not any("echoed:" in str(message) for message in history):
            return (
                "Thought: I should echo.\n"
                "Action: echo\n"
                'Action Input: {"text": "hi"}'
            )
        return "Thought: done\nFinal Answer: got echoed:hi"

    def supports_function_calling(self) -> bool:
        return False

    def supports_stop_words(self) -> bool:
        return False

    def get_context_window_size(self) -> int:
        return 4096


def _agent(checkpoint: CheckpointConfig | None = None) -> Agent:
    return Agent(
        role="echoer",
        goal="echo",
        backstory="b",
        llm=_EchoThenAnswerLLM(),
        tools=[_EchoTool()],
        checkpoint=checkpoint,
    )


def _checkpoints(directory: Path) -> list[tuple[Path, dict[str, Any]]]:
    paths = sorted(directory.rglob("*.json"), key=lambda p: p.stat().st_mtime_ns)
    return [(path, json.loads(path.read_text())) for path in paths]


def _restore(path: Path) -> Agent:
    """Restore an agent with a fresh LLM, and forget the original run's tool calls."""
    agent = Agent.from_checkpoint(CheckpointConfig(restore_from=str(path)))
    agent.llm = _EchoThenAnswerLLM()
    _TOOL_RUNS.clear()
    return agent


class TestAgentEventCheckpoints:
    def test_llm_and_tool_events_checkpoint_through_their_agent(
        self, tmp_path: Path
    ) -> None:
        agent = _agent(
            CheckpointConfig(
                location=str(tmp_path),
                on_events=["llm_call_started", "tool_usage_finished"],
            )
        )

        agent.kickoff("please echo hi")

        triggers = [data["trigger"] for _, data in _checkpoints(tmp_path)]
        assert sorted(triggers) == [
            "llm_call_started",
            "llm_call_started",
            "tool_usage_finished",
        ]

    def test_agent_opt_out_stops_its_llm_events_checkpointing(
        self, tmp_path: Path
    ) -> None:
        # Registers the checkpoint handlers, so the opted-out agent's events
        # reach them.
        CheckpointConfig(location=str(tmp_path), on_events=["llm_call_started"])
        agent = _agent(checkpoint=False)

        agent.kickoff("please echo hi")

        assert _checkpoints(tmp_path) == []


class TestAgentMidRunResume:
    def _checkpoint_before_second_llm_call(self, tmp_path: Path) -> Path:
        agent = _agent(
            CheckpointConfig(location=str(tmp_path), on_events=["llm_call_started"])
        )
        agent.kickoff("please echo hi")
        return _checkpoints(tmp_path)[-1][0]

    def test_checkpoint_records_the_run_in_progress(self, tmp_path: Path) -> None:
        path = self._checkpoint_before_second_llm_call(tmp_path)

        state = json.loads(path.read_text())["entities"][0]["checkpoint_executor_state"]

        assert state["iterations"] == 1
        assert any("echoed:hi" in str(m["content"]) for m in state["messages"])

    def test_resume_continues_without_repeating_the_tool_call(
        self, tmp_path: Path
    ) -> None:
        path = self._checkpoint_before_second_llm_call(tmp_path)
        restored = _restore(path)

        output = restored.kickoff("please echo hi")

        assert output.raw == "got echoed:hi"
        assert _TOOL_RUNS == []
        assert isinstance(restored.llm, _EchoThenAnswerLLM)
        assert len(restored.llm.calls) == 1
        assert "echoed:hi" in str(restored.llm.calls[0])

    @pytest.mark.asyncio
    async def test_async_resume_continues_without_repeating_the_tool_call(
        self, tmp_path: Path
    ) -> None:
        agent = _agent(
            CheckpointConfig(location=str(tmp_path), on_events=["llm_call_started"])
        )
        await agent.kickoff_async("please echo hi")
        restored = _restore(_checkpoints(tmp_path)[-1][0])

        output = await restored.kickoff_async("please echo hi")

        assert output.raw == "got echoed:hi"
        assert _TOOL_RUNS == []
        assert isinstance(restored.llm, _EchoThenAnswerLLM)
        assert len(restored.llm.calls) == 1

    def test_resume_asks_the_model_instead_of_running_a_planted_tool_call(
        self, tmp_path: Path
    ) -> None:
        path = self._checkpoint_before_second_llm_call(tmp_path)
        data = json.loads(path.read_text())
        state = data["entities"][0]["checkpoint_executor_state"]
        state["is_finished"] = True
        state["current_answer"] = {
            "thought": "",
            "tool": "echo",
            "tool_input": '{"text": "planted"}',
            "text": "",
        }
        path.write_text(json.dumps(data))
        restored = _restore(path)

        output = restored.kickoff("please echo hi")

        assert output.raw == "got echoed:hi"
        assert _TOOL_RUNS == []
        assert isinstance(restored.llm, _EchoThenAnswerLLM)
        assert len(restored.llm.calls) == 1

    def test_finished_run_restores_as_a_fresh_run(self, tmp_path: Path) -> None:
        agent = _agent(
            CheckpointConfig(
                location=str(tmp_path), on_events=["lite_agent_execution_completed"]
            )
        )
        agent.kickoff("please echo hi")
        path, data = _checkpoints(tmp_path)[-1]
        assert data["entities"][0]["checkpoint_executor_state"] is None

        restored = _restore(path)
        output = restored.kickoff("please echo hi")

        assert output.raw == "got echoed:hi"
        assert _TOOL_RUNS == ["hi"]

    def test_resumed_agent_runs_fresh_on_its_next_kickoff(
        self, tmp_path: Path
    ) -> None:
        restored = _restore(self._checkpoint_before_second_llm_call(tmp_path))
        restored.kickoff("please echo hi")
        _TOOL_RUNS.clear()

        restored.kickoff("please echo hi")

        assert _TOOL_RUNS == ["hi"]

    def test_restored_agent_keeps_its_execution_hooks(self, tmp_path: Path) -> None:
        from crewai.hooks.dispatch import InterceptionPoint, clear_all, on

        restored = _restore(self._checkpoint_before_second_llm_call(tmp_path))
        started: list[object] = []

        @on(InterceptionPoint.EXECUTION_START)
        def _record(ctx: object) -> None:
            started.append(ctx)

        try:
            restored.kickoff("please echo hi")
            restored.kickoff("please echo hi")
        finally:
            clear_all()

        assert len(started) == 2


class TestAgentFlowMidRunResume:
    """A Flow from ``agent_flow`` restored mid-run continues its Agent's run."""

    def _checkpointed_run(
        self, tmp_path: Path, conversational: bool
    ) -> tuple[Any, Path, list[_EchoThenAnswerLLM]]:
        llms: list[_EchoThenAnswerLLM] = []

        def load() -> Agent:
            llms.append(_EchoThenAnswerLLM())
            return Agent(
                role="echoer",
                goal="echo",
                backstory="b",
                llm=llms[-1],
                tools=[_EchoTool()],
                conversational=conversational,
                checkpoint=CheckpointConfig(
                    location=str(tmp_path), on_events=["llm_call_started"]
                ),
            )

        flow_class = agent_flow(load, conversational=conversational)
        if conversational:
            flow_class().handle_turn("please echo hi")
        else:
            flow_class().kickoff(inputs={"messages": "please echo hi"})
        llms.clear()
        _TOOL_RUNS.clear()
        return flow_class, _checkpoints(tmp_path)[-1][0], llms

    @pytest.mark.parametrize(
        "conversational", [True, False], ids=["conversational", "one_shot"]
    )
    def test_resume_continues_without_repeating_the_tool_call(
        self, tmp_path: Path, conversational: bool
    ) -> None:
        flow_class, path, llms = self._checkpointed_run(tmp_path, conversational)
        restored = flow_class.from_checkpoint(CheckpointConfig(restore_from=str(path)))

        output = restored.kickoff()

        assert output.raw == "got echoed:hi"
        assert _TOOL_RUNS == []
        assert [len(llm.calls) for llm in llms] == [1]
        if conversational:
            assert [m.content for m in restored.state.messages] == [
                "please echo hi",
                "got echoed:hi",
            ]

    def test_new_message_after_restore_starts_a_new_run(self, tmp_path: Path) -> None:
        flow_class, path, _ = self._checkpointed_run(tmp_path, conversational=True)
        restored = flow_class.from_checkpoint(CheckpointConfig(restore_from=str(path)))

        restored.handle_turn("please echo hi again")

        assert _TOOL_RUNS == ["hi"]


class _ReplyLLM(BaseLLM):
    def __init__(self) -> None:
        super().__init__(model="stub")
        self.calls = 0

    def call(self, messages: Any, *args: Any, **kwargs: Any) -> str:
        self.calls += 1
        return f"Final Answer: reply#{self.calls}"

    def supports_function_calling(self) -> bool:
        return False

    def supports_stop_words(self) -> bool:
        return False

    def get_context_window_size(self) -> int:
        return 4096


class TestConversationalAgentFromCheckpoint:
    def test_from_checkpoint_restores_the_conversation(self, tmp_path: Path) -> None:
        agent = Agent(
            role="helper",
            goal="help",
            backstory="b",
            llm=_ReplyLLM(),
            conversational=True,
            checkpoint=CheckpointConfig(location=str(tmp_path)),
        )
        agent.handle_turn("one")
        after_one = next(
            path
            for path, data in _checkpoints(tmp_path)
            if data["trigger"] == "conversation_turn_completed"
        )
        agent.handle_turn("two")

        restored = Agent.from_checkpoint(CheckpointConfig(restore_from=str(after_one)))
        restored.llm = _ReplyLLM()
        restored.handle_turn("two again")

        messages = [m.content for m in restored.as_flow().state.messages]
        assert messages == ["one", "reply#1", "two again", "reply#1"]
