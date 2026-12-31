"""Regression tests for concurrent Flow.resume_async() calls.

A paused flow owns a single pending feedback context. Resuming it is one-shot:
only one caller may claim that context and run the paused method. These tests
make the interleaving deterministic with a public event-bus hook, so no model,
network, or timing assumptions are involved.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import pytest

from crewai.events.event_bus import crewai_event_bus
from crewai.events.types.flow_events import MethodExecutionStartedEvent
from crewai.flow import Flow, human_feedback, listen, start
from crewai.flow.async_feedback import PendingFeedbackContext
from crewai.flow.persistence import SQLiteFlowPersistence


class ExactOptionFlow(Flow):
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
            flow_class="test_flow_concurrent_resume.ExactOptionFlow",
            method_name="review",
            method_output="draft",
            message="Approve?",
            emit=["approved", "rejected"],
        ),
        state_data={"id": flow_id},
    )


@contextmanager
def _on_method_started(
    handler: Any,
) -> Iterator[None]:
    crewai_event_bus.on(MethodExecutionStartedEvent)(handler)
    try:
        yield
    finally:
        crewai_event_bus.off(MethodExecutionStartedEvent, handler)


@pytest.mark.asyncio
async def test_concurrent_resume_async_claims_pending_feedback_once(
    tmp_path: Any,
) -> None:
    """Two concurrent resumes must not both consume the same pending context."""
    flow_id = "concurrent-resume-once"
    persistence = SQLiteFlowPersistence(str(tmp_path / "flows.db"))
    _save_paused_flow(persistence, flow_id)
    flow = ExactOptionFlow.from_pending(flow_id, persistence)

    review_starts = 0
    release = asyncio.Event()

    async def hold_first_resume(_source: Any, event: Any) -> None:
        nonlocal review_starts
        if event.method_name != "review":
            return
        review_starts += 1
        if review_starts >= 2:
            # Pre-fix, the second caller reaches the resumed method too.
            release.set()
            return
        await asyncio.wait_for(release.wait(), timeout=5.0)

    async def second_resume() -> Any:
        try:
            return await flow.resume_async("rejected")
        finally:
            # Unblocks the first resume when the second call is rejected
            # before emitting the resumed method's start event.
            release.set()

    with _on_method_started(hold_first_resume):
        results = await asyncio.gather(
            flow.resume_async("approved"),
            second_resume(),
            return_exceptions=True,
        )

    assert review_starts == 1

    errors = [result for result in results if isinstance(result, BaseException)]
    assert len(errors) == 1
    assert isinstance(errors[0], ValueError)
    assert "No pending feedback context" in str(errors[0])

    routed = list(flow.state.get("routed", []))
    assert len(routed) == 1
    assert [item.feedback for item in flow.human_feedback_history] == routed
    assert persistence.load_pending_feedback(flow_id) is None


@pytest.mark.asyncio
async def test_serial_resume_async_behaviour_is_unchanged(tmp_path: Any) -> None:
    """The serial control still routes once and rejects the second resume."""
    flow_id = "serial-resume-control"
    persistence = SQLiteFlowPersistence(str(tmp_path / "flows.db"))
    _save_paused_flow(persistence, flow_id)
    flow = ExactOptionFlow.from_pending(flow_id, persistence)

    await flow.resume_async("approved")

    with pytest.raises(ValueError, match="No pending feedback context"):
        await flow.resume_async("rejected")

    assert list(flow.state.get("routed", [])) == ["approved"]
    assert [item.feedback for item in flow.human_feedback_history] == ["approved"]
    assert persistence.load_pending_feedback(flow_id) is None


@pytest.mark.asyncio
async def test_failed_resume_releases_claim_for_retry(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A resume that fails before commit leaves the pending context claimable."""
    flow_id = "failed-resume-retry"
    persistence = SQLiteFlowPersistence(str(tmp_path / "flows.db"))
    _save_paused_flow(persistence, flow_id)
    flow = ExactOptionFlow.from_pending(flow_id, persistence)

    original_persist = Flow._persist_method_completion
    failures = {"remaining": 1}

    def flaky_persist(self: Flow, method_name: Any) -> None:
        if self is flow and failures["remaining"] > 0:
            failures["remaining"] -= 1
            raise RuntimeError("simulated persistence failure")
        original_persist(self, method_name)

    monkeypatch.setattr(Flow, "_persist_method_completion", flaky_persist)

    with pytest.raises(RuntimeError, match="simulated persistence failure"):
        await flow.resume_async("approved")

    assert flow.pending_feedback is not None
    assert persistence.load_pending_feedback(flow_id) is not None

    await flow.resume_async("approved")

    assert list(flow.state.get("routed", [])) == ["approved"]
    assert persistence.load_pending_feedback(flow_id) is None
