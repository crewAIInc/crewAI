"""Regression tests for timezone-aware time_filter values in RecallFlow."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from typing import Any
from unittest.mock import MagicMock

import pytest

from crewai.memory.recall_flow import RecallFlow
from crewai.memory.types import MemoryConfig, MemoryRecord


class _FakeLLM:
    def __init__(self, time_filter: str | None) -> None:
        self._time_filter = time_filter

    def call(self, messages: Any, **kwargs: Any) -> str:
        return json.dumps(
            {
                "keywords": ["revenue"],
                "suggested_scopes": ["/"],
                "complexity": "simple",
                "recall_queries": ["Q1 revenue"],
                "time_filter": self._time_filter,
            }
        )


def _make_flow(
    records: list[MemoryRecord],
    time_filter: str | None,
) -> RecallFlow:
    storage = MagicMock()
    storage.list_scopes.return_value = ["/"]
    storage.get_scope_info.return_value = None
    storage.search.return_value = [(r, 0.95) for r in records]

    def embedder(texts: list[str]) -> list[list[float]]:
        return [[0.1, 0.2, 0.3] for _ in texts]

    return RecallFlow(
        storage=storage,
        llm=_FakeLLM(time_filter),
        embedder=embedder,
        config=MemoryConfig(query_analysis_threshold=0, exploration_budget=0),
    )


@pytest.mark.parametrize(
    "time_filter",
    [
        "2026-03-01",
        "2026-03-01T00:00:00Z",
        "2026-03-01T00:00:00+00:00",
        "2026-03-01T08:00:00+08:00",
    ],
)
def test_recall_flow_accepts_timezone_aware_time_filter(time_filter: str) -> None:
    record = MemoryRecord(
        content="Q1 revenue reached $4.2M",
        scope="/",
        created_at=datetime(2026, 3, 15, 10, 0, 0),
    )
    flow = _make_flow([record], time_filter=time_filter)

    results = flow.kickoff(inputs={"query": "What was Q1 revenue since March 2026?"})

    assert len(results) == 1
    assert results[0].record.content == "Q1 revenue reached $4.2M"
    assert flow.state.time_cutoff == datetime(2026, 3, 1, 0, 0, 0)


def test_recall_flow_converts_non_utc_offset_accurately() -> None:
    """An offset cutoff (e.g. +08:00) must be converted to UTC before comparing."""
    # Record created at 2026-03-15 10:00:00 UTC
    record = MemoryRecord(
        content="Boundary record",
        scope="/",
        created_at=datetime(2026, 3, 15, 10, 0, 0),
    )

    # 18:00:00+08:00 == 10:00:00 UTC -> should be kept (>=)
    flow_keep = _make_flow([record], time_filter="2026-03-15T18:00:00+08:00")
    assert len(flow_keep.kickoff(inputs={"query": "boundary"})) == 1

    # 18:00:01+08:00 == 10:00:01 UTC -> should be excluded
    flow_drop = _make_flow([record], time_filter="2026-03-15T18:00:01+08:00")
    assert flow_drop.kickoff(inputs={"query": "boundary"}) == []


def test_do_search_handles_aware_state_time_cutoff() -> None:
    """Direct callers setting an aware state.time_cutoff must not silently drop matches."""
    record = MemoryRecord(
        content="Direct cutoff record",
        scope="/",
        created_at=datetime(2026, 3, 15, 10, 0, 0),
    )
    flow = _make_flow([record], time_filter=None)
    flow.state.query_embeddings = [("q", [0.1, 0.2, 0.3])]
    flow.state.candidate_scopes = ["/"]
    flow.state.time_cutoff = datetime(2026, 3, 1, 0, 0, 0, tzinfo=timezone.utc)

    findings: list[dict[str, Any]] = flow._do_search()

    assert len(findings) == 1
    assert len(findings[0]["results"]) == 1
