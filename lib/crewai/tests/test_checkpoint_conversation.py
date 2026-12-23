"""Checkpointing for conversational flows and conversational standalone agents."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from crewai import Agent
from crewai.flow import ConversationConfig, ConversationState, Flow
from crewai.llms.base_llm import BaseLLM
from crewai.state.checkpoint_config import CheckpointConfig


def _checkpoints(directory: Path) -> list[tuple[Path, dict[str, Any]]]:
    """Return checkpoints in write order with their parsed contents."""
    paths = sorted(directory.rglob("*.json"), key=lambda p: p.stat().st_mtime_ns)
    return [(path, json.loads(path.read_text())) for path in paths]


def _turn_checkpoints(directory: Path) -> list[Path]:
    return [
        path
        for path, data in _checkpoints(directory)
        if data.get("trigger") == "conversation_turn_completed"
    ]


def _chat_flow(checkpoint: CheckpointConfig) -> Flow[ConversationState]:
    llm = MagicMock()
    llm.call.side_effect = lambda *a, **k: f"reply#{llm.call.call_count}"

    @ConversationConfig(llm=llm)
    class Chat(Flow[ConversationState]):
        conversational = True

    return Chat(checkpoint=checkpoint)


def _messages(flow: Flow[Any]) -> list[str]:
    return [m.content for m in flow.state.messages]


@pytest.fixture(autouse=True)
def _fresh_runtime_state() -> None:
    """Drop any runtime state an earlier test left in this context."""
    from crewai.events.event_bus import crewai_event_bus

    crewai_event_bus.reset_runtime_state()


class TestConversationalFlowCheckpoint:
    def test_default_config_checkpoints_each_turn(self, tmp_path: Path) -> None:
        flow = _chat_flow(CheckpointConfig(location=str(tmp_path)))

        flow.handle_turn("one")
        flow.handle_turn("two")

        turns = _turn_checkpoints(tmp_path)
        assert len(turns) == 2
        last = json.loads(turns[-1].read_text())
        assert last["entities"][0]["checkpoint_state"]["messages"][-1]["content"] == (
            "reply#2"
        )

    def test_conversation_checkpoints_form_one_chain(self, tmp_path: Path) -> None:
        flow = _chat_flow(CheckpointConfig(location=str(tmp_path), on_events=["*"]))

        flow.handle_turn("one")
        flow.handle_turn("two")

        turn_checkpoints = [
            path
            for path, data in _checkpoints(tmp_path)
            if data.get("trigger") != "flow_created"
        ]
        parents = [path.stem.split("_p-", 1)[1] for path in turn_checkpoints]
        ids = [path.stem.split("_p-", 1)[0] for path in turn_checkpoints]
        assert parents[0] == "none"
        assert parents[1:] == ids[:-1]

    def test_accepts_conversation_events(self) -> None:
        cfg = CheckpointConfig(
            on_events=["conversation_turn_completed", "conversation_message_added"]
        )
        assert cfg.trigger_events == {
            "conversation_turn_completed",
            "conversation_message_added",
        }

    def test_restore_rewinds_and_runs_the_new_message(self, tmp_path: Path) -> None:
        flow = _chat_flow(CheckpointConfig(location=str(tmp_path)))
        flow.handle_turn("one")
        after_one = _turn_checkpoints(tmp_path)[0]
        flow.handle_turn("two")

        result = flow.handle_turn(
            "two again", from_checkpoint=CheckpointConfig(restore_from=str(after_one))
        )

        assert result == "reply#3"
        assert _messages(flow) == ["one", "reply#1", "two again", "reply#3"]

    def test_restore_keeps_writing_to_the_flow_location(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        location = tmp_path / "chat_cp"
        flow = _chat_flow(CheckpointConfig(location=str(location)))
        flow.handle_turn("one")
        after_one = _turn_checkpoints(location)[0]

        flow.handle_turn(
            "two", from_checkpoint=CheckpointConfig(restore_from=str(after_one))
        )

        assert len(_turn_checkpoints(location)) == 2
        assert not (tmp_path / ".checkpoints").exists()

    def test_restore_into_a_fresh_instance_keeps_its_session(
        self, tmp_path: Path
    ) -> None:
        first = _chat_flow(CheckpointConfig(location=str(tmp_path)))
        first.handle_turn("one")
        after_one = _turn_checkpoints(tmp_path)[0]

        fresh = _chat_flow(CheckpointConfig(location=str(tmp_path)))
        session_id = fresh.state.id
        fresh.handle_turn(
            "two", from_checkpoint=CheckpointConfig(restore_from=str(after_one))
        )

        assert _messages(fresh) == ["one", "reply#1", "two", "reply#1"]
        assert fresh.state.id == session_id

    def test_turn_after_from_checkpoint_chains_onto_it(self, tmp_path: Path) -> None:
        flow = _chat_flow(CheckpointConfig(location=str(tmp_path)))
        flow.handle_turn("one")
        after_one = _turn_checkpoints(tmp_path)[0]
        flow.handle_turn("two")
        written = {path for path, _ in _checkpoints(tmp_path)}

        restored = type(flow).from_checkpoint(
            CheckpointConfig(restore_from=str(after_one))
        )
        restored.handle_turn("two again")

        new = [path for path, _ in _checkpoints(tmp_path) if path not in written]
        assert new
        assert new[0].stem.split("_p-", 1)[1] == after_one.stem.split("_p-", 1)[0]
        assert _messages(restored)[:3] == ["one", "reply#1", "two again"]

    def test_turns_after_fork_are_written_on_the_fork_branch(
        self, tmp_path: Path
    ) -> None:
        flow = _chat_flow(CheckpointConfig(location=str(tmp_path)))
        flow.handle_turn("one")
        after_one = _turn_checkpoints(tmp_path)[0]

        forked = type(flow).fork(
            CheckpointConfig(restore_from=str(after_one)), branch="alt"
        )
        forked.handle_turn("other")
        forked.handle_turn("and more")

        on_alt = [path for path, _ in _checkpoints(tmp_path) if path.parent.name == "alt"]
        parents = [path.stem.split("_p-", 1)[1] for path in on_alt]
        ids = [path.stem.split("_p-", 1)[0] for path in on_alt]
        assert len(_turn_checkpoints(tmp_path / "alt")) == 2
        assert parents[0] == after_one.stem.split("_p-", 1)[0]
        assert parents[1:] == ids[:-1]

    def test_restore_rejects_restore_from_state_id(self, tmp_path: Path) -> None:
        flow = _chat_flow(CheckpointConfig(location=str(tmp_path)))
        flow.handle_turn("one")
        after_one = _turn_checkpoints(tmp_path)[0]

        with pytest.raises(ValueError, match="Cannot combine"):
            flow.handle_turn(
                "two",
                from_checkpoint=CheckpointConfig(restore_from=str(after_one)),
                restore_from_state_id="other",
            )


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


def _conversational_agent(checkpoint: CheckpointConfig) -> Agent:
    return Agent(
        role="helper",
        goal="help",
        backstory="b",
        llm=_ReplyLLM(),
        conversational=True,
        checkpoint=checkpoint,
    )


class TestConversationalAgentCheckpoint:
    def test_agent_checkpoints_each_turn(self, tmp_path: Path) -> None:
        agent = _conversational_agent(CheckpointConfig(location=str(tmp_path)))

        agent.handle_turn("one")
        agent.handle_turn("two")

        assert len(_turn_checkpoints(tmp_path)) == 2

    def test_checkpoint_size_does_not_grow_with_past_turns(
        self, tmp_path: Path
    ) -> None:
        agent = _conversational_agent(CheckpointConfig(location=str(tmp_path)))

        for message in ("one", "two", "three"):
            agent.handle_turn(message)

        entity_counts = [
            len(json.loads(path.read_text())["entities"])
            for path in _turn_checkpoints(tmp_path)
        ]
        assert entity_counts[0] == entity_counts[-1]

    def test_agent_restore_rewinds_the_conversation(self, tmp_path: Path) -> None:
        agent = _conversational_agent(CheckpointConfig(location=str(tmp_path)))
        agent.handle_turn("one")
        after_one = _turn_checkpoints(tmp_path)[0]
        agent.handle_turn("two")

        agent.handle_turn(
            "two again", from_checkpoint=CheckpointConfig(restore_from=str(after_one))
        )

        assert _messages(agent.as_flow()) == ["one", "reply#1", "two again", "reply#3"]

    def test_agent_turns_after_fork_are_written_on_the_fork_branch(
        self, tmp_path: Path
    ) -> None:
        agent = _conversational_agent(CheckpointConfig(location=str(tmp_path)))
        agent.handle_turn("one")
        after_one = _turn_checkpoints(tmp_path)[0]

        forked = Agent.fork(CheckpointConfig(restore_from=str(after_one)), branch="alt")
        forked.llm = _ReplyLLM()
        forked.handle_turn("other")

        assert len(_turn_checkpoints(tmp_path / "alt")) == 1
        assert len(_turn_checkpoints(tmp_path / "main")) == 1
        assert _messages(forked.as_flow())[:3] == ["one", "reply#1", "other"]
