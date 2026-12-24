"""Async knowledge writes must report failed persistence to the caller."""

from unittest.mock import AsyncMock, Mock

import pytest
from crewai.knowledge.storage.knowledge_storage import KnowledgeStorage


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["aget_or_create_collection", "aadd_documents"])
@pytest.mark.parametrize(
    "dimension_mismatch", [False, True], ids=["backend-error", "dimension-mismatch"]
)
async def test_async_save_propagates_backend_failures(
    stage: str, dimension_mismatch: bool
) -> None:
    error = RuntimeError(
        "Embedding DIMENSION MISMATCH: expected 4, got 8"
        if dimension_mismatch
        else "backend unavailable"
    )
    client = Mock()
    client.aget_or_create_collection = AsyncMock()
    client.aadd_documents = AsyncMock()
    getattr(client, stage).side_effect = error
    storage = KnowledgeStorage(collection_name="notes")
    storage._client = client

    with pytest.raises(ValueError if dimension_mismatch else RuntimeError) as raised:
        await storage.asave(["a useful fact"])

    if dimension_mismatch:
        assert "Embedding dimension mismatch" in str(raised.value)
        assert raised.value.__cause__ is error
    else:
        assert raised.value is error
    client.aget_or_create_collection.assert_awaited_once_with(
        collection_name="knowledge_notes"
    )
    if stage == "aget_or_create_collection":
        client.aadd_documents.assert_not_awaited()
    else:
        client.aadd_documents.assert_awaited_once_with(
            collection_name="knowledge_notes", documents=[{"content": "a useful fact"}]
        )
    client.get_or_create_collection.assert_not_called()
    client.add_documents.assert_not_called()


@pytest.mark.asyncio
async def test_async_save_empty_input_does_not_create_a_collection() -> None:
    client = Mock()
    client.aget_or_create_collection = AsyncMock()
    client.aadd_documents = AsyncMock()
    storage = KnowledgeStorage(collection_name="notes")
    storage._client = client

    await storage.asave([])

    client.aget_or_create_collection.assert_not_awaited()
    client.aadd_documents.assert_not_awaited()
