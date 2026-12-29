"""LanceDB client: collection lifecycle, naming and vector sizing."""

from __future__ import annotations

import numpy as np
import pytest

from crewai.rag.lancedb.client import LanceDBClient
from crewai.rag.lancedb.config import LanceDBConfig
from crewai.rag.factory import create_client
from crewai.rag.lancedb.utils import _sanitize_collection_name


class CountingEmbedder:
    """CrewAI-style embedder (list of texts in, numpy vectors out)."""

    def __init__(self, size: int = 4) -> None:
        self.size = size
        self.calls = 0

    def __call__(self, input: list[str]) -> list[np.ndarray]:
        self.calls += 1
        return [np.ones(self.size) for _ in input]


@pytest.fixture
def embedder() -> CountingEmbedder:
    return CountingEmbedder()


@pytest.fixture
def client(tmp_path, embedder) -> LanceDBClient:
    config = LanceDBConfig(uri=str(tmp_path / "db"), embedding_function=embedder)
    return create_client(config)  # type: ignore[return-value]


def _tables(client: LanceDBClient) -> list[str]:
    return sorted(client.client.list_tables().tables)


def test_create_collection_makes_a_table_sized_to_the_embedder(client):
    client.create_collection(collection_name="docs")

    assert _tables(client) == ["docs"]
    vector_field = client.client.open_table("docs").schema.field("vector")
    assert vector_field.type.list_size == 4


def test_create_collection_rejects_duplicates(client):
    client.create_collection(collection_name="docs")

    with pytest.raises(ValueError, match="already exists"):
        client.create_collection(collection_name="docs")


def test_get_or_create_is_idempotent(client):
    first = client.get_or_create_collection(collection_name="docs")
    second = client.get_or_create_collection(collection_name="docs")

    assert _tables(client) == ["docs"]
    assert first.name == second.name == "docs"


def test_vector_size_is_probed_once(client, embedder):
    client.create_collection(collection_name="a")
    client.create_collection(collection_name="b")

    assert embedder.calls == 1


def test_vector_size_prefers_the_embedders_declared_size(tmp_path):
    class Declared(CountingEmbedder):
        vector_size = 8

    embedder = Declared()
    client = create_client(
        LanceDBConfig(uri=str(tmp_path / "db"), embedding_function=embedder)
    )

    client.create_collection(collection_name="docs")

    assert embedder.calls == 0
    assert client.client.open_table("docs").schema.field("vector").type.list_size == 8


def test_delete_collection_removes_only_that_table(client):
    client.create_collection(collection_name="a")
    client.create_collection(collection_name="b")

    client.delete_collection(collection_name="a")

    assert _tables(client) == ["b"]


def test_delete_missing_collection_raises(client):
    with pytest.raises(ValueError, match="does not exist"):
        client.delete_collection(collection_name="missing")


def test_reset_deletes_every_collection(client):
    client.create_collection(collection_name="a")
    client.create_collection(collection_name="b")

    client.reset()

    assert _tables(client) == []


def test_collections_survive_a_new_client_on_the_same_uri(tmp_path, embedder):
    uri = str(tmp_path / "db")
    create_client(
        LanceDBConfig(uri=uri, embedding_function=embedder)
    ).create_collection(collection_name="docs")

    reopened = create_client(LanceDBConfig(uri=uri, embedding_function=embedder))

    assert _tables(reopened) == ["docs"]  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_async_collection_lifecycle(client):
    await client.acreate_collection(collection_name="docs")
    table = await client.aget_or_create_collection(collection_name="docs")
    assert table.name == "docs"

    await client.adelete_collection(collection_name="docs")
    assert _tables(client) == []

    await client.acreate_collection(collection_name="again")
    await client.areset()
    assert _tables(client) == []


@pytest.mark.parametrize("name", ["knowledge", "knowledge_my-docs", "a.b_c-1"])
def test_valid_names_are_unchanged(name):
    assert _sanitize_collection_name(name) == name


def test_invalid_names_are_sanitized_and_stay_distinct():
    a = _sanitize_collection_name("knowledge_Analyste é")
    b = _sanitize_collection_name("knowledge_Analyste è")

    assert a != b
    for name in (a, b):
        assert name.startswith("knowledge_Analyste_")
        assert all(c.isascii() and (c.isalnum() or c in "_-.") for c in name)


@pytest.mark.parametrize("name", ["", ".", "..", "x" * 500, "a/b", "日本語"])
def test_sanitized_names_are_accepted_by_lancedb(client, name):
    client.create_collection(collection_name=name)

    assert client.get_or_create_collection(collection_name=name) is not None
    assert len(_tables(client)) == 1
    assert len(_tables(client)[0]) <= 200


def test_sanitizing_is_deterministic():
    assert _sanitize_collection_name("a b") == _sanitize_collection_name("a b")
