"""QdrantVectorSearchTool must not mutate the caller's configured filter."""

from __future__ import annotations

from types import SimpleNamespace

from qdrant_client.http import models as qmodels

from crewai_tools.tools.qdrant_vector_search_tool.qdrant_search_tool import (
    QdrantConfig,
    QdrantVectorSearchTool,
)


class _RecordingClient:
    """Capture the filter each query is issued with."""

    def __init__(self) -> None:
        self.query_filters: list[qmodels.Filter] = []

    def query_points(self, *, query_filter: qmodels.Filter, **_kwargs: object):
        self.query_filters.append(query_filter)
        return SimpleNamespace(points=[])


def test_per_call_filter_does_not_mutate_the_configured_filter() -> None:
    """``filter_by``/``filter_value`` are per-call, not accumulated on the config."""
    configured_filter = qmodels.Filter(must=[])
    client = _RecordingClient()
    tool = QdrantVectorSearchTool(
        qdrant_config=QdrantConfig(
            qdrant_url="http://localhost:6333",
            collection_name="documents",
            filter=configured_filter,
        ),
        client=client,
        custom_embedding_fn=lambda _query: [0.0, 1.0],
    )

    tool._run("first query", filter_by="tenant", filter_value=1)
    tool._run("second query", filter_by="tenant", filter_value=2)

    assert configured_filter.must == [], "the configured filter was mutated"
    assert tool.qdrant_config.filter.must == [], "the configured filter was mutated"

    assert len(client.query_filters) == 2
    first, second = client.query_filters
    assert len(first.must) == 1, "a per-call filter must not accumulate conditions"
    assert first.must[0].match.value == 1
    assert len(second.must) == 1, "a per-call filter must not accumulate conditions"
    assert second.must[0].match.value == 2
