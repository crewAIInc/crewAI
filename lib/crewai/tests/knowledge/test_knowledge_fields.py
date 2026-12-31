"""Knowledge must keep the collection_name/embedder it was built with."""

from __future__ import annotations

from typing import Any

from crewai.knowledge.knowledge import Knowledge
from crewai.knowledge.source.string_knowledge_source import StringKnowledgeSource
from crewai.knowledge.storage.base_knowledge_storage import BaseKnowledgeStorage
from crewai.rag.types import SearchResult


class _FakeKnowledgeStorage(BaseKnowledgeStorage):
    def search(
        self,
        query: list[str],
        limit: int = 5,
        metadata_filter: dict[str, Any] | None = None,
        score_threshold: float = 0.6,
    ) -> list[SearchResult]:
        return []

    async def asearch(
        self,
        query: list[str],
        limit: int = 5,
        metadata_filter: dict[str, Any] | None = None,
        score_threshold: float = 0.6,
    ) -> list[SearchResult]:
        return []

    def save(self, documents: list[str]) -> None:
        return None

    async def asave(self, documents: list[str]) -> None:
        return None

    def reset(self) -> None:
        return None

    async def areset(self) -> None:
        return None


def test_knowledge_keeps_collection_name_and_embedder() -> None:
    embedder = {
        "provider": "openai",
        "config": {"model": "text-embedding-3-small"},
    }
    knowledge = Knowledge(
        collection_name="docs",
        sources=[StringKnowledgeSource(content="hello")],
        embedder=embedder,
        storage=_FakeKnowledgeStorage(),
    )

    assert knowledge.collection_name == "docs"
    assert knowledge.embedder == embedder

    dumped = knowledge.model_dump(mode="json")
    assert dumped["collection_name"] == "docs"
    assert dumped["embedder"] == embedder
