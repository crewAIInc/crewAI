"""Concurrent resume calls must claim a pending feedback context exactly once."""

from __future__ import annotations

import asyncio
import os
import tempfile
import threading
from typing import Any

import pytest

from crewai.events.event_bus import crewai_event_bus
from crewai.events.types.flow_events import MethodExecutionStartedEvent
from crewai.flow import Flow, human_feedback, listen, start
from crewai.flow.async_feedback import PendingFeedbackContext
from crewai.flow.persistence import SQLiteFlowPersistence


class ApprovalFlow(Flow):
    @start()
    @human_feedback(message="Approve?", emit=["approved", "rejected"])
    def review(self) -> str:
        return "draft"

    @listen("approved")
    def on_approved(self) -> None:
        self.state["routed"] = list(self.state.get("routed", [])) + ["approved"]

    @listen("rejected")
    def on_rejected(self) -> None:
        self.state["routed"] = list(self.state.get("routed", [])) + ["rejected"]


def _save_paused_flow(persistence: SQLiteFlowPersistence, flow_id: str) -> None:
    persistence.save_pending_feedback(
        flow_uuid=flow_id,
        context=PendingFeedbackContext(
            flow_id=flow_id,
            flow_class=f"{__name__}.ApprovalFlow",
            method_name="review",
            method_output="draft",
            message="Approve?",
            emit=["approved", "rejected"],
        ),
        state_data={"id": flow_id},
    )


@pytest.mark.asyncio
async def test_concurrent_resume_async_executes_one_branch() -> None:
    started = 0
    release = asyncio.Event()

    async def rendezvous(_source: Any, event: Any) -> None:
        nonlocal started
        if event.method_name != "review":
            return
        started += 1
        if started == 2:
            release.set()
        try:
            await asyncio.wait_for(release.wait(), timeout=0.2)
        except asyncio.TimeoutError:
            pass

    crewai_event_bus.on(MethodExecutionStartedEvent)(rendezvous)
    try:
        with tempfile.TemporaryDirectory() as directory:
            persistence = SQLiteFlowPersistence(os.path.join(directory, "flows.db"))
            flow_id = "concurrent-resume-async"
            _save_paused_flow(persistence, flow_id)
            flow = ApprovalFlow.from_pending(flow_id, persistence)

            results = await asyncio.gather(
                flow.resume_async("approved"),
                flow.resume_async("rejected"),
                return_exceptions=True,
            )

            assert sum(isinstance(result, ValueError) for result in results) == 1
            assert sum(result is None for result in results) == 1
            assert started == 1
            routed = list(flow.state.get("routed", []))
            assert len(routed) == 1
            assert [item.feedback for item in flow.human_feedback_history] == routed
            assert flow.pending_feedback is None
            assert persistence.load_pending_feedback(flow_id) is None

            with pytest.raises(ValueError, match="No pending feedback context"):
                await flow.resume_async("approved")
    finally:
        crewai_event_bus.off(MethodExecutionStartedEvent, rendezvous)


def test_failed_resume_releases_claim_and_can_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with tempfile.TemporaryDirectory() as directory:
        persistence = SQLiteFlowPersistence(os.path.join(directory, "flows.db"))
        flow_id = "failed-resume-claim"
        _save_paused_flow(persistence, flow_id)
        flow = ApprovalFlow.from_pending(flow_id, persistence)

        persisted: list[str] = []

        def flaky_persist(method_name: Any) -> None:
            persisted.append(str(method_name))
            if len(persisted) == 1:
                raise RuntimeError("write failed")

        monkeypatch.setattr(flow, "_persist_method_completion", flaky_persist)

        with pytest.raises(RuntimeError, match="write failed"):
            flow.resume("approved")

        assert flow.pending_feedback is not None

        flow.resume("approved")

        assert persisted.count("review") == 2
        assert flow.pending_feedback is None
        assert list(flow.state.get("routed", [])) == ["approved"]


def test_concurrent_sync_resume_from_two_threads_executes_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with tempfile.TemporaryDirectory() as directory:
        persistence = SQLiteFlowPersistence(os.path.join(directory, "flows.db"))
        flow_id = "concurrent-resume-threads"
        _save_paused_flow(persistence, flow_id)
        flow = ApprovalFlow.from_pending(flow_id, persistence)

        entered = threading.Event()
        release = threading.Event()
        results: list[Any] = []
        errors: list[Exception] = []

        def slow_persist(_method_name: Any) -> None:
            entered.set()
            release.wait(timeout=5)

        monkeypatch.setattr(flow, "_persist_method_completion", slow_persist)

        def first() -> None:
            try:
                results.append(flow.resume("approved"))
            except Exception as exc:  # pragma: no cover - asserted empty
                errors.append(exc)

        thread = threading.Thread(target=first)
        thread.start()
        try:
            assert entered.wait(timeout=5)
            with pytest.raises(ValueError, match="already in progress"):
                flow.resume("rejected")
        finally:
            release.set()
            thread.join(timeout=5)

        assert not thread.is_alive()
        assert errors == []
        assert len(results) == 1
        assert list(flow.state.get("routed", [])) == ["approved"]
        assert [item.feedback for item in flow.human_feedback_history] == ["approved"]
