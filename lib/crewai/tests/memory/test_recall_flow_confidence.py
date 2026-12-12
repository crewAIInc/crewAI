"""Regression tests for RecallFlow confidence scoring.

Storage returns candidates in semantic order, but routing confidence must use
the best composite score (semantic + recency + importance) in each finding,
not whichever record happened to rank first by vector similarity.
"""

from datetime import datetime, timedelta
from unittest.mock import MagicMock

import pytest

from crewai.memory.recall_flow import RecallFlow
from crewai.memory.types import MemoryConfig, MemoryRecord


@pytest.mark.parametrize(
    "scopes",
    [["/"], ["/a", "/b"]],
    ids=["serial", "parallel"],
)
def test_confidence_uses_best_composite_not_first_candidate(
    scopes: list[str],
) -> None:
    old_unimportant = MemoryRecord(
        content="old",
        importance=0.0,
        created_at=datetime.utcnow() - timedelta(days=360),
    )
    fresh_important = MemoryRecord(content="fresh", importance=1.0)
    storage = MagicMock()
    storage.search.return_value = [(old_unimportant, 0.9), (fresh_important, 0.8)]
    flow = RecallFlow(
        storage=storage,
        llm=MagicMock(),
        embedder=lambda texts: [[0.1] for _ in texts],
        config=MemoryConfig(),
    )
    flow.state.query_embeddings = [("q", [0.1])]
    flow.state.candidate_scopes = scopes

    flow._do_search()

    assert flow.state.confidence == pytest.approx(0.9, abs=1e-3)
    assert flow.decide_depth() == "synthesize"
