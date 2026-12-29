"""KnowledgeStorage and Knowledge backed by LanceDB (``set_rag_config(LanceDBConfig())``)."""

from unittest.mock import patch

import numpy as np
import pytest
from crewai.knowledge.knowledge import Knowledge
from crewai.knowledge.source.string_knowledge_source import StringKnowledgeSource
from crewai.knowledge.storage.knowledge_storage import (
    KnowledgeStorage,
    _build_rag_config,
)
from crewai.rag.config.utils import (
    clear_rag_config,
    get_rag_provider,
    set_rag_config,
)
from crewai.rag.lancedb.client import LanceDBClient
from crewai.rag.lancedb.config import LanceDBConfig


TOPICS = ["python", "cooking", "football"]
EMBEDDER_SPEC = {"provider": "openai", "config": {"model_name": "m"}}


class TopicEmbedder:
    """CrewAI-style embedder with one dimension per topic keyword."""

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


@pytest.fixture(autouse=True)
def _lancedb_rag_config(tmp_path, monkeypatch):
    """Keep LanceDB data in tmp_path and make LanceDB the active provider."""
    monkeypatch.setenv("CREWAI_STORAGE_DIR", str(tmp_path))
    clear_rag_config()
    set_rag_config(LanceDBConfig(uri=str(tmp_path / "lancedb"), embedding_function=TopicEmbedder()))
    yield
    clear_rag_config()


@pytest.fixture
def topic_embedder():
    with patch(
        "crewai.knowledge.storage.knowledge_storage.build_embedder",
        return_value=TopicEmbedder(),
    ):
        yield


def _storage(name: str = "docs") -> KnowledgeStorage:
    return KnowledgeStorage(embedder=EMBEDDER_SPEC, collection_name=name)


def test_active_provider_is_lancedb():
    assert get_rag_provider() == "lancedb"


def test_storage_with_an_embedder_builds_a_lancedb_client(topic_embedder):
    assert isinstance(_storage()._get_client(), LanceDBClient)


def test_storage_without_an_embedder_uses_the_global_lancedb_client():
    storage = KnowledgeStorage(collection_name="docs")

    assert isinstance(storage._get_client(), LanceDBClient)


def test_save_and_search_roundtrip(topic_embedder):
    storage = _storage()
    storage.save(["python is a language", "cooking pasta tonight"])

    results = storage.search(["python"], limit=2, score_threshold=0.75)

    assert [r["content"] for r in results] == ["python is a language"]


def test_saving_the_same_text_twice_does_not_duplicate(topic_embedder):
    storage = _storage()

    storage.save(["python docs"])
    storage.save(["python docs"])

    assert len(storage.search(["python"], score_threshold=0.0)) == 1


def test_collections_are_isolated_by_name(topic_embedder):
    _storage("a").save(["python docs"])
    _storage("b").save(["cooking docs"])

    assert [r["content"] for r in _storage("a").search(["python"], score_threshold=0.75)] == [
        "python docs"
    ]
    assert _storage("a").search(["cooking"], score_threshold=0.75) == []


def test_collection_names_with_unusual_characters_work(topic_embedder):
    storage = _storage("Analyste é / research")

    storage.save(["python docs"])

    assert storage.search(["python"], score_threshold=0.75)


def test_data_persists_for_a_new_storage_on_the_same_database(topic_embedder):
    _storage().save(["python docs"])

    assert _storage().search(["python"], score_threshold=0.75)


def test_reset_removes_saved_documents(topic_embedder):
    storage = _storage()
    storage.save(["python docs"])

    storage.reset()

    assert storage.search(["python"], score_threshold=0.5) == []


def test_saving_again_after_reset_works(topic_embedder):
    storage = _storage()
    storage.save(["python docs"])
    storage.reset()

    storage.save(["python docs"])

    assert storage.search(["python"], score_threshold=0.75)


@pytest.mark.asyncio
async def test_async_save_search_and_reset(topic_embedder):
    storage = _storage()
    await storage.asave(["python docs", "cooking docs"])

    results = await storage.asearch(["python"], score_threshold=0.75)
    assert [r["content"] for r in results] == ["python docs"]

    await storage.areset()
    assert await storage.asearch(["python"], score_threshold=0.5) == []


def test_mixing_embedding_dimensions_raises_a_clear_error(topic_embedder):
    _storage().save(["python docs"])

    with patch(
        "crewai.knowledge.storage.knowledge_storage.build_embedder",
        return_value=TopicEmbedder(extra_dims=5),
    ):
        other = _storage()
        with pytest.raises(ValueError, match="Embedding dimension mismatch"):
            other.save(["more python docs"])


def test_search_failures_return_no_results(topic_embedder):
    # Nothing was ever saved, so the collection does not exist.
    assert _storage("never-saved").search(["python"]) == []


def test_per_agent_embedder_keeps_the_active_database(tmp_path, topic_embedder):
    storage = _storage("agent")

    assert storage._get_client().client.uri.rstrip("/").endswith("lancedb")


def test_build_rag_config_keeps_active_lancedb_settings(tmp_path):
    base = LanceDBConfig(
        uri=str(tmp_path / "custom"), embedding_function=TopicEmbedder(), limit=9
    )
    embedder = TopicEmbedder(extra_dims=2)

    config = _build_rag_config("lancedb", embedder, base)

    assert isinstance(config, LanceDBConfig)
    assert config.uri == str(tmp_path / "custom")
    assert config.limit == 9
    assert config.embedding_function is embedder


def test_build_rag_config_without_a_base_uses_defaults(tmp_path):
    embedder = TopicEmbedder()

    config = _build_rag_config("lancedb", embedder, None)

    assert isinstance(config, LanceDBConfig)
    assert config.uri.startswith(str(tmp_path))
    assert config.embedding_function is embedder


def test_build_rag_config_ignores_another_providers_settings(tmp_path):
    from crewai.rag.qdrant.config import QdrantConfig

    other = QdrantConfig(embedding_function=lambda text: [0.0])

    config = _build_rag_config("lancedb", TopicEmbedder(), other)

    assert isinstance(config, LanceDBConfig)


def test_unsupported_provider_message_lists_lancedb():
    with pytest.raises(ValueError, match="lancedb"):
        _build_rag_config("nope", TopicEmbedder(), None)


def _knowledge(name: str = "crew") -> Knowledge:
    return Knowledge(
        collection_name=name,
        sources=[
            StringKnowledgeSource(
                content="python is a programming language. cooking needs heat."
            )
        ],
        embedder=EMBEDDER_SPEC,
    )


def test_knowledge_adds_sources_and_queries_them(topic_embedder):
    knowledge = _knowledge()
    knowledge.add_sources()

    results = knowledge.query(["python"], score_threshold=0.0)

    assert results
    assert "python" in results[0]["content"]


@pytest.mark.asyncio
async def test_knowledge_async_add_and_query(topic_embedder):
    knowledge = _knowledge("async-crew")
    await knowledge.aadd_sources()

    results = await knowledge.aquery(["python"], score_threshold=0.0)

    assert results


def test_knowledge_reset_clears_the_collection(topic_embedder):
    knowledge = _knowledge("reset-crew")
    knowledge.add_sources()

    knowledge.reset()

    assert knowledge.query(["python"], score_threshold=0.0) == []


def test_crew_reset_knowledge_clears_lancedb_knowledge(topic_embedder):
    from crewai import Crew

    knowledge = _knowledge("crew-reset")
    knowledge.add_sources()

    Crew.reset_knowledge(Crew.model_construct(), [knowledge])

    assert knowledge.query(["python"], score_threshold=0.0) == []
