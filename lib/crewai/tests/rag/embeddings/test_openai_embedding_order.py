from types import SimpleNamespace
from unittest.mock import Mock, patch

from crewai.rag.embeddings.providers.openai.embedding_callable import (
    OpenAIEmbeddingFunction,
)
import numpy as np
import pytest


@pytest.mark.parametrize("order", [[2, 0, 1], [0, 1, 2]])
def test_embeddings_follow_response_indices(order):
    client = Mock()
    client.embeddings.create.return_value = SimpleNamespace(
        data=[SimpleNamespace(index=i, embedding=[float(i), 1.0]) for i in order]
    )
    with patch("openai.OpenAI", return_value=client):
        embedder = OpenAIEmbeddingFunction(api_key="offline-key")

    result = embedder(["first", "second", "third"])

    np.testing.assert_array_equal(result, [[0.0, 1.0], [1.0, 1.0], [2.0, 1.0]])
    assert all(vector.dtype == np.float32 for vector in result)
    client.embeddings.create.assert_called_once_with(
        model="text-embedding-ada-002", input=["first", "second", "third"]
    )
