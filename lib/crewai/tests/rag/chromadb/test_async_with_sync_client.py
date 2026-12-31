"""Async methods of a ChromaDB client built from config (a sync Chroma client)."""

import asyncio

import numpy as np
import pytest


pytest.importorskip("chromadb")

from chromadb.config import Settings
from crewai.rag.chromadb.config import ChromaDBConfig
from crewai.rag.factory import create_client


TOPICS = ["python", "cooking", "football"]


class TopicEmbedder:
    """CrewAI-style embedder with one dimension per topic keyword."""

    def __call__(self, input: list[str]) -> list[np.ndarray]:
        return [
            np.array([1.0 if topic in text else 0.0 for topic in TOPICS] + [0.1])
            for text in input
        ]

    def embed_query(self, input: list[str]) -> list[np.ndarray]:
        return self(input)

    @staticmethod
    def name() -> str:
        return "topic-embedder"


@pytest.fixture
def client(tmp_path):
    config = ChromaDBConfig(
        settings=Settings(
            persist_directory=str(tmp_path / "chroma"),
            allow_reset=True,
            is_persistent=True,
            anonymized_telemetry=False,
        ),
        embedding_function=TopicEmbedder(),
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
async def test_async_create_collection(client):
    await client.acreate_collection(collection_name="docs")

    names = [c.name if hasattr(c, "name") else c for c in client.client.list_collections()]
    assert "docs" in names


@pytest.mark.asyncio
async def test_async_delete_collection_and_reset(client):
    await client.aget_or_create_collection(collection_name="col-a")
    await client.aget_or_create_collection(collection_name="col-b")

    await client.adelete_collection(collection_name="col-a")
    remaining = [getattr(c, "name", c) for c in client.client.list_collections()]
    assert remaining == ["col-b"]

    await client.areset()
    assert list(client.client.list_collections()) == []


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
async def test_using_async_methods_on_a_sync_client_warns_once(client, caplog):
    with caplog.at_level("WARNING", logger="crewai.rag.chromadb.client"):
        await client.aget_or_create_collection(collection_name="docs")
        await client.aadd_documents(
            collection_name="docs", documents=[{"content": "python"}]
        )
        await client.asearch(collection_name="docs", query="python")

    warnings = [r for r in caplog.records if "synchronous" in r.getMessage()]
    assert len(warnings) == 1
    assert "worker thread" in warnings[0].getMessage()


def test_sync_methods_do_not_warn(client, caplog):
    with caplog.at_level("WARNING", logger="crewai.rag.chromadb.client"):
        client.get_or_create_collection(collection_name="docs")
        client.add_documents(collection_name="docs", documents=[{"content": "python"}])
        client.search(collection_name="docs", query="python")

    assert not [r for r in caplog.records if "synchronous" in r.getMessage()]
