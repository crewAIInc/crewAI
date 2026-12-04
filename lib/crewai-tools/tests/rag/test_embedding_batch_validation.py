"""Reject batch settings and responses that silently lose embeddings."""

from unittest.mock import Mock, call, patch

import pytest
from crewai_tools.rag.embedding_service import EmbeddingService


@pytest.mark.parametrize("batch_size", [0, -1])
def test_invalid_batch_size_fails_before_provider_initialization(
    batch_size: int,
) -> None:
    with patch("crewai.rag.embeddings.factory.build_embedder") as build:
        with pytest.raises(ValueError, match="batch_size"):
            EmbeddingService(batch_size=batch_size)
        build.assert_not_called()


@pytest.mark.parametrize("response_count", [0, 1, 3])
def test_mismatched_embedding_count_raises(response_count: int) -> None:
    embedder = Mock(return_value=[[1.0, 0.0]] * response_count)
    with patch("crewai.rag.embeddings.factory.build_embedder", return_value=embedder):
        service = EmbeddingService(batch_size=2)
    with pytest.raises(RuntimeError, match="batch"):
        service.embed_batch(["first", "second"])


def test_valid_batches_preserve_order() -> None:
    embedder = Mock(side_effect=[[[1.0], [2.0]], [[3.0]]])
    with patch("crewai.rag.embeddings.factory.build_embedder", return_value=embedder):
        service = EmbeddingService(batch_size=2)
    assert service.embed_batch(["first", "second", "third"]) == [[1.0], [2.0], [3.0]]
    assert embedder.call_args_list == [call(["first", "second"]), call(["third"])]
