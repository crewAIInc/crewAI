"""Non-OpenAI embedding providers must receive their own model defaults."""

from unittest.mock import Mock, patch

import pytest
from crewai_tools.rag.embedding_service import EmbeddingService


@pytest.mark.parametrize("provider", ["ollama", "cohere", "huggingface"])
def test_provider_default_is_not_replaced_by_an_openai_model(provider: str) -> None:
    with patch(
        "crewai.rag.embeddings.factory.build_embedder", return_value=Mock()
    ) as build:
        EmbeddingService(provider=provider)
    options = build.call_args.args[0]["config"]
    assert "model_name" not in options
    assert "model" not in options


@pytest.mark.parametrize("provider", ["ollama", "cohere", "huggingface"])
def test_explicit_model_still_reaches_provider(provider: str) -> None:
    with patch(
        "crewai.rag.embeddings.factory.build_embedder", return_value=Mock()
    ) as build:
        EmbeddingService(provider=provider, model="chosen-model")
    options = build.call_args.args[0]["config"]
    assert options.get("model_name", options.get("model")) == "chosen-model"


@pytest.mark.parametrize(
    ("provider", "model"),
    [
        ("openai", "text-embedding-3-small"),
        ("openrouter", "openai/text-embedding-3-small"),
    ],
)
def test_openai_defaults_are_unchanged(provider: str, model: str) -> None:
    with patch(
        "crewai.rag.embeddings.factory.build_embedder", return_value=Mock()
    ) as build:
        EmbeddingService(provider=provider)
    assert build.call_args.args[0]["config"]["model_name"] == model
