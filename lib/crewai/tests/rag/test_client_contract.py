"""Behavior every RAG backend must share, run against each installed backend.

Knowledge storage swaps backends (ChromaDB, Qdrant, LanceDB) without changing
how it calls them, so they must agree on the observable behavior: what a search
returns, how scores and thresholds work, how re-saving, filtering, resetting and
mismatched embedding sizes behave. Each backend is built the way
``KnowledgeStorage`` builds it: through ``_build_rag_config`` and
``create_client``, with a CrewAI-style embedder.
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from crewai.knowledge.storage.knowledge_storage import _build_rag_config
from crewai.rag.core.exceptions import ClientMethodMismatchError
from crewai.rag.factory import create_client


TOPICS = ["python", "cooking", "football"]
BACKENDS = ["lancedb", "qdrant", "chromadb"]
# Import name of the package each backend needs.
REQUIRED_PACKAGE = {"lancedb": "lancedb", "qdrant": "qdrant_client", "chromadb": "chromadb"}
COLLECTION = "contract"


class TopicEmbedder:
    """CrewAI-style embedder: one dimension per topic keyword plus a constant."""

    def __init__(self, extra_dims: int = 1) -> None:
        self.extra_dims = extra_dims

    def __call__(self, input: list[str]) -> list[np.ndarray]:
        return [
            np.array(
                [1.0 if topic in text else 0.0 for topic in TOPICS]
                + [0.1] * self.extra_dims
            )
            for text in input
        ]

    # ChromaDB identifies embedders by name.
    @staticmethod
    def name() -> str:
        return "topic-embedder"


def _make_client(provider: str, embedder: TopicEmbedder):
    return create_client(_build_rag_config(provider, embedder, None))


@pytest.fixture(params=BACKENDS)
def provider(request, tmp_path, monkeypatch) -> str:
    name = request.param
    if importlib.util.find_spec(REQUIRED_PACKAGE[name]) is None:
        pytest.skip(f"{name} is not installed")
    monkeypatch.setenv("CREWAI_STORAGE_DIR", str(tmp_path))
    if name == "qdrant":
        monkeypatch.setattr("crewai.rag.qdrant.factory._local_clients", {})
    return name


@pytest.fixture
def client(provider):
    client = _make_client(provider, TopicEmbedder())
    client.get_or_create_collection(collection_name=COLLECTION)
    return client


def _add(client, *documents):
    client.add_documents(collection_name=COLLECTION, documents=list(documents))


def _search(client, query: str, **kwargs):
    kwargs.setdefault("score_threshold", 0.0)
    return client.search(collection_name=COLLECTION, query=query, **kwargs)


def test_search_result_shape(client):
    _add(client, {"content": "python docs", "metadata": {"source": "a"}})

    [result] = _search(client, "python")

    assert set(result) == {"id", "content", "metadata", "score"}
    assert result["content"] == "python docs"
    assert result["metadata"] == {"source": "a"}
    assert isinstance(result["id"], str)


def test_results_are_ordered_best_first(client):
    _add(client, {"content": "cooking"}, {"content": "python"}, {"content": "football"})

    results = _search(client, "python", limit=3)

    assert results[0]["content"] == "python"
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True)


def test_scores_use_the_same_zero_to_one_scale(client):
    _add(client, {"content": "python"}, {"content": "cooking"})

    scores = {r["content"]: r["score"] for r in _search(client, "python")}

    assert scores["python"] == pytest.approx(1.0, abs=1e-3)
    assert 0.5 < scores["cooking"] < 0.6


def test_score_threshold_drops_weaker_results(client):
    _add(client, {"content": "python"}, {"content": "cooking"})

    results = _search(client, "python", score_threshold=0.9)

    assert [r["content"] for r in results] == ["python"]


def test_limit_caps_the_number_of_results(client):
    _add(client, *({"content": f"python {i}"} for i in range(5)))

    assert len(_search(client, "python", limit=2)) == 2


def test_saving_the_same_document_twice_keeps_one_copy(client):
    document = {"content": "python", "metadata": {"source": "a"}}

    _add(client, document)
    _add(client, document)

    assert len(_search(client, "python", limit=10)) == 1


def test_same_content_with_different_metadata_is_kept_separately(client):
    _add(
        client,
        {"content": "python", "metadata": {"source": "a"}},
        {"content": "python", "metadata": {"source": "b"}},
    )

    assert len(_search(client, "python", limit=10)) == 2


def test_metadata_filter_matches_exact_values(client):
    _add(
        client,
        {"content": "python a", "metadata": {"source": "a"}},
        {"content": "python b", "metadata": {"source": "b"}},
    )

    results = _search(client, "python", metadata_filter={"source": "a"})

    assert [r["content"] for r in results] == ["python a"]


def test_metadata_filter_without_a_match_returns_nothing(client):
    _add(client, {"content": "python", "metadata": {"source": "a"}})

    assert _search(client, "python", metadata_filter={"source": "zzz"}) == []


def test_collections_are_isolated(client):
    client.get_or_create_collection(collection_name="other")
    _add(client, {"content": "python"})

    assert client.search(collection_name="other", query="python", score_threshold=0.0) == []


def test_delete_collection_removes_its_documents(client):
    _add(client, {"content": "python"})

    client.delete_collection(collection_name=COLLECTION)
    client.get_or_create_collection(collection_name=COLLECTION)

    assert _search(client, "python") == []


def test_reset_removes_all_documents(client):
    _add(client, {"content": "python"})

    client.reset()
    client.get_or_create_collection(collection_name=COLLECTION)

    assert _search(client, "python") == []


def test_data_survives_a_new_client_on_the_same_database(provider, client):
    if provider == "qdrant":
        pytest.skip("local Qdrant shares one client per path within a process")
    _add(client, {"content": "python"})

    reopened = _make_client(provider, TopicEmbedder())

    assert reopened.search(
        collection_name=COLLECTION, query="python", score_threshold=0.0
    )


def test_mismatched_embedding_size_is_reported_as_a_dimension_error(provider, client):
    _add(client, {"content": "python"})
    other = _make_client(provider, TopicEmbedder(extra_dims=5))
    if provider == "qdrant":
        pytest.skip("both Qdrant clients share one local database object")

    with pytest.raises(Exception, match="(?i)dimension"):
        other.add_documents(
            collection_name=COLLECTION, documents=[{"content": "more python"}]
        )


@pytest.mark.asyncio
async def test_async_roundtrip(provider, client, request):
    if provider == "qdrant":
        # Known gap: the Qdrant factory always builds a sync Qdrant client, so
        # its async methods raise. Strict, so fixing Qdrant flags this marker.
        request.applymarker(
            pytest.mark.xfail(
                reason="Qdrant factory builds a sync client; async methods raise",
                raises=ClientMethodMismatchError,
                strict=True,
            )
        )
    await client.aadd_documents(
        collection_name=COLLECTION,
        documents=[{"content": "python"}, {"content": "cooking"}],
    )

    results = await client.asearch(
        collection_name=COLLECTION, query="python", score_threshold=0.9
    )

    assert [r["content"] for r in results] == ["python"]
