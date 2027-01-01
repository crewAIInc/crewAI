"""Flow.resume after a failed persistence write.

A failed store write during resume must leave the flow paused on the same
pending context, so a retry on that instance records the reply once and
publishes to listeners once.
"""

from __future__ import annotations

import os
import sqlite3
import tempfile
from contextlib import closing
from typing import Any

import pytest

from crewai.flow import Flow, human_feedback, listen, persist, start
from crewai.flow.async_feedback import HumanFeedbackPending
from crewai.flow.persistence import SQLiteFlowPersistence


class TestResumePersistenceFailure:
    """A failed write mid-resume leaves the pending review retryable in memory."""

    @pytest.mark.parametrize(
        "write",
        ["INSERT ON flow_states", "DELETE ON pending_feedback"],
    )
    def test_failed_write_keeps_pending_review_and_retry_publishes_once(
        self, write: str
    ) -> None:
        class Pause:
            def request_feedback(self, context: Any, flow: Any) -> None:
                raise HumanFeedbackPending(context=context)

        @persist()
        class Review(Flow):
            @start()
            @human_feedback(message="Approve draft?", provider=Pause())
            def draft(self) -> str:
                return "draft"

            @listen(draft)
            def publish(self, result: Any) -> None:
                published.append(result.feedback)

        published: list[str] = []
        with tempfile.TemporaryDirectory() as tmpdir:
            store = SQLiteFlowPersistence(os.path.join(tmpdir, "review.db"))
            pending = Review(persistence=store, suppress_flow_events=True).kickoff()
            flow_id = pending.context.flow_id
            flow = Review.from_pending(flow_id, store, suppress_flow_events=True)

            with closing(sqlite3.connect(store.db_path)) as db:
                db.execute(
                    f"CREATE TRIGGER fail BEFORE {write} "
                    "BEGIN SELECT RAISE(ABORT, 'write failed'); END"
                )
                with pytest.raises(
                    (RuntimeError, sqlite3.IntegrityError), match="write failed"
                ):
                    flow.resume("Approved")
                db.execute("DROP TRIGGER fail")
                db.commit()

            # The failed write left the review pending and nothing recorded.
            assert store.load_pending_feedback(flow_id) is not None
            assert flow.pending_feedback is not None
            assert flow.human_feedback_history == []
            assert published == []

            flow.resume("Approved")

            assert store.load_pending_feedback(flow_id) is None
            assert flow.pending_feedback is None
            assert [item.feedback for item in flow.human_feedback_history] == [
                "Approved"
            ]
            assert published == ["Approved"]
