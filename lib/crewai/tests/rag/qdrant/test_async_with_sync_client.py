"""Async methods of a Qdrant client built from config (a sync Qdrant connection)."""

import asyncio

import numpy as np
import pytest
from crewai.rag.factory import create_client
from crewai.rag.qdrant.config import QdrantConfig
from crewai.rag.qdrant.embedding_adapter import QdrantEmbeddingAdapter
from crewai.rag.qdrant.types import QdrantClientParams


TOPICS = ["python", "cooking", "football"]


class TopicEmbedder:
    """CrewAI-style embedder with one dimension per topic keyword."""

    def __call__(self, input: list[str]) -> list[np.ndarray]:
        return [
            np.array([1.0 if topic in text else 0.0 for topic in TOPICS] + [0.1])
            for text in input
        ]


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr("crewai.rag.qdrant.factory._local_clients", {})
    config = QdrantConfig(
        options=QdrantClientParams(path=str(tmp_path / "qdrant")),
        embedding_function=QdrantEmbeddingAdapter(TopicEmbedder()),
    )
    return create_client(config)


@pytest.mark.asyncio
async def test_async_add_and_search_roundtrip(client):
    await client.aget_or_create_collection(collection_name="docs")
    await client.aadd_documents(
        collection_name="docs",
        documents=[{"content": "python docs"}, {"content": "cooking docs"}],
    )

    results = await client.asearch(
        collection_name="docs", query="python", score_threshold=0.9
    )

    assert [r["content"] for r in results] == ["python docs"]


@pytest.mark.asyncio
async def test_async_create_then_duplicate_create_raises(client):
    await client.acreate_collection(collection_name="docs")

    with pytest.raises(ValueError, match="already exists"):
        await client.acreate_collection(collection_name="docs")


@pytest.mark.asyncio
async def test_async_delete_collection_and_reset(client):
    await client.acreate_collection(collection_name="a")
    await client.acreate_collection(collection_name="b")

    await client.adelete_collection(collection_name="a")
    assert not client.client.collection_exists("a")
    assert client.client.collection_exists("b")

    await client.areset()
    assert not client.client.collection_exists("b")


@pytest.mark.asyncio
async def test_async_delete_missing_collection_raises(client):
    with pytest.raises(ValueError, match="does not exist"):
        await client.adelete_collection(collection_name="missing")


@pytest.mark.asyncio
async def test_sync_and_async_methods_share_the_same_data(client):
    client.get_or_create_collection(collection_name="docs")
    client.add_documents(collection_name="docs", documents=[{"content": "python"}])

    results = await client.asearch(
        collection_name="docs", query="python", score_threshold=0.9
    )
    assert [r["content"] for r in results] == ["python"]

    await client.aadd_documents(
        collection_name="docs", documents=[{"content": "football"}]
    )
    sync_results = client.search(
        collection_name="docs", query="football", score_threshold=0.9
    )
    assert [r["content"] for r in sync_results] == ["football"]


@pytest.mark.asyncio
async def test_concurrent_async_writes_all_land(client):
    await client.aget_or_create_collection(collection_name="docs")

    await asyncio.gather(
        *(
            client.aadd_documents(
                collection_name="docs", documents=[{"content": f"python {i}"}]
            )
            for i in range(8)
        )
    )

    results = await client.asearch(
        collection_name="docs", query="python", limit=20, score_threshold=0.0
    )
    assert len(results) == 8


@pytest.mark.asyncio
async def test_async_methods_do_not_block_the_event_loop(client):
    """A slow embedder must not stall other coroutines while it runs."""
    import time

    await client.aget_or_create_collection(collection_name="docs")
    slow = client.embedding_function._embedding_function

    def slow_embed(input: list[str]) -> list[np.ndarray]:
        time.sleep(0.3)
        return slow(input)

    client.embedding_function._embedding_function = slow_embed
    ticks: list[float] = []

    async def ticker() -> None:
        for _ in range(5):
            ticks.append(time.monotonic())
            await asyncio.sleep(0.05)

    await asyncio.gather(
        client.aadd_documents(
            collection_name="docs", documents=[{"content": "python"}]
        ),
        ticker(),
    )

    # The ticker kept running during the 0.3s embedding call.
    assert len(ticks) == 5
    assert ticks[-1] - ticks[0] < 0.3


@pytest.mark.asyncio
async def test_using_async_methods_on_a_sync_client_warns_once(client, caplog):
    with caplog.at_level("WARNING", logger="crewai.rag.qdrant.client"):
        await client.aget_or_create_collection(collection_name="docs")
        await client.aadd_documents(
            collection_name="docs", documents=[{"content": "python"}]
        )
        await client.asearch(collection_name="docs", query="python")

    warnings = [r for r in caplog.records if "synchronous" in r.getMessage()]
    assert len(warnings) == 1
    assert "worker thread" in warnings[0].getMessage()


def test_sync_methods_do_not_warn(client, caplog):
    with caplog.at_level("WARNING", logger="crewai.rag.qdrant.client"):
        client.get_or_create_collection(collection_name="docs")
        client.add_documents(collection_name="docs", documents=[{"content": "python"}])
        client.search(collection_name="docs", query="python")

    assert not [r for r in caplog.records if "synchronous" in r.getMessage()]


@pytest.mark.asyncio
async def test_an_async_connection_does_not_warn(caplog):
    from unittest.mock import AsyncMock, Mock

    from crewai.rag.qdrant.client import QdrantClient
    from qdrant_client import AsyncQdrantClient

    connection = Mock(spec=AsyncQdrantClient)
    connection.collection_exists = AsyncMock(return_value=False)
    connection.create_collection = AsyncMock()
    async_client = QdrantClient(client=connection, embedding_function=Mock())

    with caplog.at_level("WARNING", logger="crewai.rag.qdrant.client"):
        await async_client.acreate_collection(collection_name="docs")

    assert not [r for r in caplog.records if "synchronous" in r.getMessage()]
