"""RagTool accepts LanceDB as its vector database."""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from crewai_tools.tools.rag.rag_tool import RagTool


TOPICS = ["python", "cooking", "football"]


class TopicEmbedder:
    """CrewAI-style embedder (list in, vectors out) with one dimension per topic."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def __call__(self, input: list[str]) -> list[np.ndarray]:
        self.calls.append(list(input))
        return [
            np.array([1.0 if topic in text else 0.0 for topic in TOPICS] + [0.1])
            for text in input
        ]


@pytest.fixture
def created_config():
    """Yield a getter for the config RagTool hands to the client factory."""
    with patch("crewai_tools.adapters.crewai_rag_adapter.create_client") as create:
        create.return_value = MagicMock()
        yield lambda: create.call_args.args[0]


def _config(embedding_model=True, **vectordb_config):
    config = {"vectordb": {"provider": "lancedb", "config": vectordb_config}}
    if embedding_model:
        config["embedding_model"] = {
            "provider": "openai",
            "config": {"model": "text-embedding-3-small", "api_key": "k"},
        }
    return config


def test_lancedb_provider_builds_a_lancedb_config(created_config, tmp_path):
    embedder = TopicEmbedder()
    with patch("crewai_tools.tools.rag.rag_tool.build_embedder", return_value=embedder):
        RagTool(config=_config(uri=str(tmp_path / "db"), limit=3))

    config = created_config()
    assert config.provider == "lancedb"
    assert config.uri == str(tmp_path / "db")
    assert config.limit == 3


def test_lancedb_receives_the_embedder_without_a_wrapper(created_config):
    embedder = TopicEmbedder()
    with patch("crewai_tools.tools.rag.rag_tool.build_embedder", return_value=embedder):
        RagTool(config=_config())

    # LanceDB takes the CrewAI embedder as is (list of texts in, vectors out).
    assert created_config().embedding_function is embedder


def test_unsupported_provider_message_lists_lancedb():
    with pytest.raises(ValueError, match="lancedb"):
        RagTool(config={"vectordb": {"provider": "nope", "config": {}}})


def test_rag_tool_add_and_query_end_to_end_on_lancedb(tmp_path):
    embedder = TopicEmbedder()
    with patch("crewai_tools.tools.rag.rag_tool.build_embedder", return_value=embedder):
        tool = RagTool(
            config=_config(uri=str(tmp_path / "db")),
            similarity_threshold=0.9,
        )

    tool.add("python is a programming language.")
    tool.add("cooking pasta takes ten minutes.")

    answer = tool.run(query="python")

    assert "python is a programming language" in answer
    assert "cooking pasta" not in answer


def test_rag_tool_on_lancedb_reports_when_nothing_matches(tmp_path):
    embedder = TopicEmbedder()
    with patch("crewai_tools.tools.rag.rag_tool.build_embedder", return_value=embedder):
        tool = RagTool(config=_config(uri=str(tmp_path / "db")))

    assert "No relevant content found" in tool.run(query="python")
