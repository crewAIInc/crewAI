"""Regression tests for CustomProvider embedding_callable validation (#10960)."""

import pytest
from pydantic import ValidationError

from crewai.rag.core.base_embeddings_callable import EmbeddingFunction
from crewai.rag.embeddings.providers.custom.custom_provider import CustomProvider
from crewai.rag.embeddings.providers.custom.embedding_callable import (
    CustomEmbeddingFunction,
)


class LocalEmbeddingFunc(EmbeddingFunction):
    def __call__(self, input):  # type: ignore[no-untyped-def]
        return [[0.1, 0.2] for _ in input]


class LocalCustomEmbeddingFunc(CustomEmbeddingFunction):
    def __call__(self, input):  # type: ignore[no-untyped-def]
        return [[0.1, 0.2] for _ in input]


def test_custom_provider_accepts_embedding_function_subclass() -> None:
    provider = CustomProvider(embedding_callable=LocalEmbeddingFunc)
    assert provider.embedding_callable is LocalEmbeddingFunc


def test_custom_provider_still_accepts_custom_embedding_function() -> None:
    provider = CustomProvider(embedding_callable=LocalCustomEmbeddingFunc)
    assert provider.embedding_callable is LocalCustomEmbeddingFunc


def test_custom_provider_rejects_unrelated_class() -> None:
    class Unrelated:
        pass

    with pytest.raises(ValidationError):
        CustomProvider(embedding_callable=Unrelated)  # type: ignore[arg-type]
