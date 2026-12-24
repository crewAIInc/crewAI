"""Regression coverage for the RAG adapter's public option contract."""

from unittest.mock import Mock, patch

import pytest
from crewai_tools.rag.core import RAG
from crewai_tools.tools.rag.rag_tool import RagTool


@pytest.fixture
def rag() -> tuple[RAG, Mock, Mock]:
    collection = Mock()
    collection.get.return_value = {"metadatas": []}
    client = Mock()
    client.get_or_create_collection.return_value = collection
    embedding = Mock()
    embedding.embed_batch.side_effect = lambda texts: [[1.0, 0.0] for _ in texts]
    embedding.embed_text.return_value = [1.0, 0.0]
    with (
        patch("chromadb.Client", return_value=client),
        patch("crewai_tools.rag.core.EmbeddingService", return_value=embedding),
    ):
        instance = RAG()
    return instance, collection, embedding


@pytest.mark.parametrize("threshold", [0.0, 0.8, 1.0])
def test_rag_works_as_a_rag_tool_adapter(
    rag: tuple[RAG, Mock, Mock], threshold: float
) -> None:
    instance, collection, _ = rag
    collection.query.return_value = {
        "documents": [["strong fact", "weak fact"]],
        "metadatas": [[{"source": "a"}, {"source": "b"}]],
        "distances": [[0.1, 0.6]],
    }
    tool = RagTool(adapter=instance)
    result = tool._run("question", similarity_threshold=threshold, limit=2)
    collection.query.assert_called_once()
    assert collection.query.call_args.kwargs["n_results"] == 2
    assert ("strong fact" in result) is (threshold <= 0.9)
    assert ("weak fact" in result) is (threshold <= 0.4)
    if threshold == 1.0:
        assert "No relevant content found." in result


def test_direct_query_keeps_where_and_top_k(rag: tuple[RAG, Mock, Mock]) -> None:
    instance, collection, _ = rag
    collection.query.return_value = {
        "documents": [["fact"]],
        "metadatas": [[{"source": "a"}]],
        "distances": [[0.1]],
    }
    assert "fact" in instance.query("question", where={"team": "alpha"})
    assert collection.query.call_args.kwargs["where"] == {"team": "alpha"}
    assert collection.query.call_args.kwargs["n_results"] == instance.top_k
