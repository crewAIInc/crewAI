"""LanceDB client: adding documents and searching them."""

from __future__ import annotations

import numpy as np
import pytest

from crewai.rag.factory import create_client
from crewai.rag.lancedb.client import LanceDBClient
from crewai.rag.lancedb.config import LanceDBConfig
from crewai.rag.lancedb.utils import _normalize_cosine_distance


TOPICS = ["python", "cooking", "football"]


class TopicEmbedder:
    """One dimension per topic keyword, plus a constant, like a toy embedder."""

    def __init__(self) -> None:
        self.batches: list[int] = []

    def __call__(self, input: list[str]) -> list[np.ndarray]:
        self.batches.append(len(input))
        return [
            np.array([1.0 if topic in text else 0.0 for topic in TOPICS] + [0.1])
            for text in input
        ]


@pytest.fixture
def embedder() -> TopicEmbedder:
    return TopicEmbedder()


@pytest.fixture
def client(tmp_path, embedder) -> LanceDBClient:
    config = LanceDBConfig(
        uri=str(tmp_path / "db"), embedding_function=embedder, score_threshold=0.6
    )
    created = create_client(config)
    created.create_collection(collection_name="docs")  # type: ignore[union-attr]
    return created  # type: ignore[return-value]


def _search(client: LanceDBClient, query: str, **kwargs):
    return client.search(collection_name="docs", query=query, **kwargs)


def test_search_returns_the_closest_document_first(client):
    client.add_documents(
        collection_name="docs",
        documents=[
            {"content": "python is a language"},
            {"content": "cooking pasta"},
            {"content": "football match"},
        ],
    )

    results = _search(client, "python", limit=3, score_threshold=0.0)

    assert [r["content"] for r in results][0] == "python is a language"
    assert results[0]["score"] > results[1]["score"]
    assert set(results[0]) == {"id", "content", "metadata", "score"}


def test_identical_text_scores_one_and_orthogonal_text_scores_half(client):
    client.add_documents(
        collection_name="docs",
        documents=[{"content": "python"}, {"content": "cooking"}],
    )

    scores = {
        r["content"]: r["score"]
        for r in _search(client, "python", score_threshold=0.0)
    }

    assert scores["python"] == pytest.approx(1.0)
    # Orthogonal on the topic axes, similar only through the constant axis.
    assert 0.5 < scores["cooking"] < 0.6


def test_score_threshold_drops_weak_matches(client):
    client.add_documents(
        collection_name="docs",
        documents=[{"content": "python"}, {"content": "cooking"}],
    )

    results = _search(client, "python", score_threshold=0.9)

    assert [r["content"] for r in results] == ["python"]


def test_default_score_threshold_comes_from_the_config(client):
    client.add_documents(
        collection_name="docs",
        documents=[{"content": "python"}, {"content": "cooking"}],
    )

    assert [r["content"] for r in _search(client, "python")] == ["python"]


def test_limit_caps_results(client):
    client.add_documents(
        collection_name="docs",
        documents=[{"content": f"python {i}"} for i in range(5)],
    )

    assert len(_search(client, "python", limit=2, score_threshold=0.0)) == 2


def test_saving_the_same_document_twice_does_not_duplicate_it(client):
    docs = [{"content": "python", "metadata": {"source": "a"}}]

    client.add_documents(collection_name="docs", documents=docs)
    client.add_documents(collection_name="docs", documents=docs)

    assert client.client.open_table("docs").count_rows() == 1


def test_same_content_with_different_metadata_is_stored_separately(client):
    client.add_documents(
        collection_name="docs",
        documents=[
            {"content": "python", "metadata": {"source": "a"}},
            {"content": "python", "metadata": {"source": "b"}},
        ],
    )

    assert client.client.open_table("docs").count_rows() == 2


def test_doc_id_replaces_the_existing_document(client):
    client.add_documents(
        collection_name="docs", documents=[{"doc_id": "1", "content": "python"}]
    )
    client.add_documents(
        collection_name="docs", documents=[{"doc_id": "1", "content": "python v2"}]
    )

    results = _search(client, "python", score_threshold=0.0)

    assert [(r["id"], r["content"]) for r in results] == [("1", "python v2")]


def test_duplicate_ids_in_one_batch_keep_the_last(client):
    client.add_documents(
        collection_name="docs",
        documents=[
            {"doc_id": "1", "content": "python first"},
            {"doc_id": "1", "content": "python last"},
        ],
    )

    results = _search(client, "python", score_threshold=0.0)

    assert [r["content"] for r in results] == ["python last"]


def test_metadata_round_trips(client):
    metadata = {"source": "a.txt", "page": 3, "ratio": 0.5, "draft": False}
    client.add_documents(
        collection_name="docs", documents=[{"content": "python", "metadata": metadata}]
    )

    [result] = _search(client, "python")

    assert result["metadata"] == metadata


def test_metadata_list_form_uses_the_first_entry(client):
    client.add_documents(
        collection_name="docs",
        documents=[{"content": "python", "metadata": [{"source": "a"}, {"x": 1}]}],
    )

    [result] = _search(client, "python")

    assert result["metadata"] == {"source": "a"}


def test_metadata_filter_requires_all_pairs_to_match(client):
    client.add_documents(
        collection_name="docs",
        documents=[
            {"content": "python a", "metadata": {"source": "a", "page": 1}},
            {"content": "python b", "metadata": {"source": "b", "page": 1}},
            {"content": "python c", "metadata": {"source": "a", "page": 2}},
        ],
    )

    one = _search(client, "python", metadata_filter={"source": "a"}, score_threshold=0)
    both = _search(
        client,
        "python",
        metadata_filter={"source": "a", "page": 2},
        score_threshold=0,
    )

    assert sorted(r["content"] for r in one) == ["python a", "python c"]
    assert [r["content"] for r in both] == ["python c"]


def test_metadata_filter_finds_matches_beyond_the_first_page_of_hits(client):
    """The only match is the worst vector hit among many better ones."""
    documents = [{"content": f"python {i}", "metadata": {"tag": "x"}} for i in range(60)]
    documents.append({"content": "cooking", "metadata": {"tag": "wanted"}})
    client.add_documents(collection_name="docs", documents=documents)

    results = _search(
        client,
        "python",
        limit=1,
        metadata_filter={"tag": "wanted"},
        score_threshold=0.0,
    )

    assert [r["content"] for r in results] == ["cooking"]


def test_metadata_filter_with_no_match_returns_nothing(client):
    client.add_documents(
        collection_name="docs",
        documents=[{"content": "python", "metadata": {"source": "a"}}],
    )

    assert _search(client, "python", metadata_filter={"source": "zzz"}) == []


def test_filter_values_are_compared_exactly_not_as_text(client):
    client.add_documents(
        collection_name="docs",
        documents=[{"content": "python", "metadata": {"note": 'a "quoted" it\'s'}}],
    )

    hit = _search(client, "python", metadata_filter={"note": 'a "quoted" it\'s'})
    miss = _search(client, "python", metadata_filter={"note": "quoted"})

    assert len(hit) == 1
    assert miss == []


def test_search_on_an_empty_collection_returns_nothing(client):
    assert _search(client, "python") == []


def test_documents_are_embedded_in_batches(client, embedder):
    client.add_documents(
        collection_name="docs",
        documents=[{"content": f"python {i}"} for i in range(5)],
        batch_size=2,
    )

    # The first call is the one-text dimension probe made when the collection
    # was created.
    assert embedder.batches[1:] == [2, 2, 1]
    assert client.client.open_table("docs").count_rows() == 5


def test_data_persists_across_clients(tmp_path, embedder):
    uri = str(tmp_path / "db")
    first = create_client(LanceDBConfig(uri=uri, embedding_function=embedder))
    first.create_collection(collection_name="docs")  # type: ignore[call-arg]
    first.add_documents(collection_name="docs", documents=[{"content": "python"}])  # type: ignore[call-arg]

    second = create_client(LanceDBConfig(uri=uri, embedding_function=embedder))

    results = second.search(collection_name="docs", query="python")  # type: ignore[call-arg]
    assert [r["content"] for r in results] == ["python"]


def test_empty_documents_raise(client):
    with pytest.raises(ValueError, match="cannot be empty"):
        client.add_documents(collection_name="docs", documents=[])


def test_missing_collection_raises_for_add_and_search(client):
    with pytest.raises(ValueError, match="does not exist"):
        client.add_documents(collection_name="nope", documents=[{"content": "x"}])
    with pytest.raises(ValueError, match="does not exist"):
        client.search(collection_name="nope", query="x")


def test_dimension_mismatch_is_reported(client, tmp_path):
    client.add_documents(collection_name="docs", documents=[{"content": "python"}])
    other = create_client(
        LanceDBConfig(
            uri=str(tmp_path / "db"),
            embedding_function=lambda texts: [np.ones(7) for _ in texts],
        )
    )

    with pytest.raises(ValueError, match="dimension mismatch"):
        other.add_documents(collection_name="docs", documents=[{"content": "x"}])  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="dimension mismatch"):
        other.search(collection_name="docs", query="x")  # type: ignore[call-arg]


def test_accepts_embedders_that_return_plain_lists(tmp_path):
    client = create_client(
        LanceDBConfig(
            uri=str(tmp_path / "db"),
            embedding_function=lambda texts: [[1.0, 0.0] for _ in texts],
        )
    )
    client.create_collection(collection_name="docs")  # type: ignore[call-arg]
    client.add_documents(collection_name="docs", documents=[{"content": "x"}])  # type: ignore[call-arg]

    assert len(client.search(collection_name="docs", query="x")) == 1  # type: ignore[call-arg]


@pytest.mark.asyncio
async def test_async_add_and_search(client):
    await client.aadd_documents(
        collection_name="docs",
        documents=[{"content": "python"}, {"content": "cooking"}],
    )

    results = await client.asearch(collection_name="docs", query="python")

    assert [r["content"] for r in results] == ["python"]


@pytest.mark.parametrize(
    ("distance", "score"), [(0.0, 1.0), (1.0, 0.5), (2.0, 0.0), (3.0, 0.0)]
)
def test_cosine_distance_normalization(distance, score):
    assert _normalize_cosine_distance(distance) == pytest.approx(score)
