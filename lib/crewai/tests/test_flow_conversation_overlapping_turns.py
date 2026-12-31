"""Overlapping turns of one persisted conversational session keep both turns."""

from __future__ import annotations

import threading
import time
from typing import Any

import pytest

from crewai.flow import ConversationConfig, ConversationState, Flow
from crewai.flow.persistence import SQLiteFlowPersistence, persist
from crewai.llms.base_llm import BaseLLM


FIRST_QUESTION = "Which delivery metrics should we present?"
SECOND_QUESTION = "Which capacity risks should we raise?"
SESSION_ID = "supplier-review"


def _transcript(
    store: SQLiteFlowPersistence, session_id: str = SESSION_ID
) -> list[tuple[str, str]]:
    saved = (store.load_state(session_id) or {}).get("messages", [])
    return [
        (message["role"], message["content"])
        for message in saved
        if message["role"] != "system"
    ]


def _chat_flow(
    store: SQLiteFlowPersistence,
    *,
    first_started: threading.Event | None = None,
    release_first: threading.Event | None = None,
) -> type[Flow[ConversationState]]:
    class WaitingLLM(BaseLLM):
        def call(self, messages: Any, *args: Any, **kwargs: Any) -> str:
            last = (
                messages
                if isinstance(messages, str)
                else str(messages[-1].get("content", ""))
            )
            for question in (FIRST_QUESTION, SECOND_QUESTION):
                if question in last:
                    if question == FIRST_QUESTION and first_started is not None:
                        first_started.set()
                        if release_first is not None:
                            assert release_first.wait(timeout=10)
                    return f"Answer to: {question}"
            return "ok"

    @persist(store)
    @ConversationConfig(
        llm=WaitingLLM(model="waiting-llm"),
        system_prompt="You answer questions about the prepared meeting.",
    )
    class MeetingChat(Flow[ConversationState]):
        pass

    return MeetingChat


def _run_turn(flow_cls: type[Flow[ConversationState]], question: str, stream: bool) -> None:
    flow = flow_cls()
    if stream:
        list(flow.stream_turn(question, session_id=SESSION_ID).events)
    else:
        flow.handle_turn(question, session_id=SESSION_ID)


@pytest.mark.parametrize("stream", [False, True], ids=["handle_turn", "stream_turn"])
def test_overlapping_turns_on_one_persisted_session_keep_both_turns(
    tmp_path: Any, stream: bool
) -> None:
    store = SQLiteFlowPersistence(str(tmp_path / "chat.db"))
    first_started = threading.Event()
    release_first = threading.Event()
    MeetingChat = _chat_flow(
        store, first_started=first_started, release_first=release_first
    )
    errors: list[BaseException] = []

    def request(question: str) -> None:
        try:
            _run_turn(MeetingChat, question, stream)
        except BaseException as exc:  # pragma: no cover - asserted below
            errors.append(exc)

    first = threading.Thread(target=request, args=(FIRST_QUESTION,))
    second: threading.Thread | None = None
    first.start()
    try:
        assert first_started.wait(timeout=10), "first turn never reached the model"
        second = threading.Thread(target=request, args=(SECOND_QUESTION,))
        second.start()
        # Let the second request start its turn while the first waits on the model.
        time.sleep(0.2)
    finally:
        release_first.set()

    first.join(timeout=10)
    if second is not None:
        second.join(timeout=10)

    assert not first.is_alive()
    assert second is not None and not second.is_alive()
    assert errors == []
    assert _transcript(store) == [
        ("user", FIRST_QUESTION),
        ("assistant", f"Answer to: {FIRST_QUESTION}"),
        ("user", SECOND_QUESTION),
        ("assistant", f"Answer to: {SECOND_QUESTION}"),
    ]


@pytest.mark.parametrize("stream", [False, True], ids=["handle_turn", "stream_turn"])
def test_sequential_turns_on_one_persisted_session_keep_both_turns(
    tmp_path: Any, stream: bool
) -> None:
    store = SQLiteFlowPersistence(str(tmp_path / "chat.db"))
    MeetingChat = _chat_flow(store)

    _run_turn(MeetingChat, FIRST_QUESTION, stream)
    _run_turn(MeetingChat, SECOND_QUESTION, stream)

    assert _transcript(store) == [
        ("user", FIRST_QUESTION),
        ("assistant", f"Answer to: {FIRST_QUESTION}"),
        ("user", SECOND_QUESTION),
        ("assistant", f"Answer to: {SECOND_QUESTION}"),
    ]
