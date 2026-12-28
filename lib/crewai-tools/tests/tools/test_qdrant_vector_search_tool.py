from unittest.mock import MagicMock

import pytest

from crewai_tools.tools.qdrant_vector_search_tool.qdrant_search_tool import (
    QdrantConfig,
    QdrantVectorSearchTool,
)


models = pytest.importorskip("qdrant_client.http.models")


def _tool(configured_filter: object) -> QdrantVectorSearchTool:
    tool = QdrantVectorSearchTool(
        qdrant_config=QdrantConfig(
            qdrant_url="http://localhost:6333",
            collection_name="docs",
            filter=configured_filter,
        ),
        custom_embedding_fn=lambda _query: [0.1, 0.2],
    )
    tool.client = MagicMock()
    tool.client.query_points.return_value = MagicMock(points=[])
    return tool


def _sent_conditions(tool: QdrantVectorSearchTool) -> list[object]:
    return list(tool.client.query_points.call_args.kwargs["query_filter"].must)


def test_run_time_filters_do_not_leak_into_later_searches():
    configured_filter = models.Filter(must=[])
    tool = _tool(configured_filter)

    tool.run(query="docs", filter_by="category", filter_value="red")
    tool.run(query="docs", filter_by="category", filter_value="blue")

    conditions = _sent_conditions(tool)
    assert [condition.match.value for condition in conditions] == ["blue"]
    assert configured_filter.must == []


def test_run_time_filter_is_added_to_the_configured_conditions():
    tenant = models.FieldCondition(
        key="tenant", match=models.MatchValue(value="acme")
    )
    tool = _tool(models.Filter(must=[tenant]))

    tool.run(query="docs", filter_by="category", filter_value="red")
    tool.run(query="docs")

    assert _sent_conditions(tool) == [tenant]
