"""Regression coverage for the RAG adapter's public option contract."""

from typing import Any
from unittest.mock import Mock, patch

import pytest
from crewai_tools.rag.base_loader import BaseLoader, LoaderResult
from crewai_tools.rag.core import RAG
from crewai_tools.rag.source_content import SourceContent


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


class RecordingLoader(BaseLoader):
    def __init__(self) -> None:
        super().__init__()
        self.options: dict[str, Any] = {}

    def load(self, content: SourceContent, **kwargs: Any) -> LoaderResult:
        self.options = kwargs
        return LoaderResult(
            content="loaded fact", source=content.source_ref, doc_id="document"
        )


@pytest.mark.parametrize(
    "options",
    [
        {"headers": {"Authorization": "Bearer test"}},
        {"recursive": False, "max_files": 2},
        {},
    ],
)
def test_add_forwards_loader_options(
    rag: tuple[RAG, Mock, Mock], options: dict[str, Any]
) -> None:
    instance, collection, embedding = rag
    loader = RecordingLoader()
    instance.add("some text", loader=loader, **options)
    assert loader.options == options
    collection.add.assert_called_once()
    embedding.embed_batch.assert_called_once()
