"""Tests for the AssetFeed embedding provider (HTTP is mocked)."""

from unittest.mock import MagicMock, patch

import httpx
import numpy as np
import pytest

from crewai.rag.embeddings.factory import build_embedder
from crewai.rag.embeddings.providers.assetfeed.assetfeed_provider import (
    AssetFeedProvider,
)
from crewai.rag.embeddings.providers.assetfeed.embedding_callable import (
    AssetFeedEmbeddingFunction,
)


POST = "crewai.rag.embeddings.providers.assetfeed.embedding_callable.httpx.post"


def _response(vectors, status_code=200):
    response = MagicMock(spec=httpx.Response)
    response.status_code = status_code
    response.json.return_value = {
        "data": [
            {"index": i, "embedding": v} for i, v in reversed(list(enumerate(vectors)))
        ]
    }
    response.raise_for_status.return_value = None
    return response


def _fn(**kwargs):
    return AssetFeedEmbeddingFunction(api_key="test-key", **kwargs)


def test_documents_use_document_input_type_and_keep_order():
    with patch(POST, return_value=_response([[1.0, 0.0], [0.0, 1.0]])) as post:
        result = _fn(dimensions=256)(["a", "b"])

    assert [list(v) for v in result] == [[1.0, 0.0], [0.0, 1.0]]
    assert isinstance(result[0], np.ndarray)
    assert (
        post.call_args.args[0] == "https://api.assetfeed.com/api/v1/models/embeddings"
    )
    assert post.call_args.kwargs["headers"] == {"Authorization": "Bearer test-key"}
    assert post.call_args.kwargs["json"] == {
        "model": "assetfeed/assetfeed-embed-v1",
        "input": ["a", "b"],
        "input_type": "document",
        "dimensions": 256,
    }


def test_embed_query_uses_query_input_type():
    with patch(POST, return_value=_response([[0.5, 0.5]])) as post:
        _fn().embed_query(["what is a bond?"])

    payload = post.call_args.kwargs["json"]
    assert payload["input_type"] == "query"
    assert "dimensions" not in payload


def test_inputs_are_split_into_batches_of_64():
    texts = [f"t{i}" for i in range(130)]
    responses = [_response([[1.0]] * n) for n in (64, 64, 2)]
    with patch(POST, side_effect=responses) as post:
        result = _fn()(texts)

    assert len(result) == 130
    assert [len(c.kwargs["json"]["input"]) for c in post.call_args_list] == [64, 64, 2]


def test_empty_input_raises():
    with pytest.raises(ValueError, match="cannot be empty"):
        _fn()([])


@pytest.mark.parametrize(
    ("status", "message"),
    [(401, "API key"), (402, "credits"), (429, "rate limit")],
)
def test_known_http_errors_have_clear_messages(status, message):
    with patch(POST, return_value=_response([], status_code=status)):
        with pytest.raises(ValueError, match=message):
            _fn()(["a"])


def test_provider_reads_api_key_from_env(monkeypatch):
    monkeypatch.setenv("ASSETFEED_API_KEY", "env-key")
    provider = AssetFeedProvider()
    assert provider.api_key == "env-key"
    assert provider.model_name == "assetfeed/assetfeed-embed-v1"


def test_build_embedder_from_dict():
    embedder = build_embedder(
        {
            "provider": "assetfeed",
            "config": {"api_key": "k", "model": "assetfeed/assetfeed-embed-v1"},
        }
    )
    assert isinstance(embedder, AssetFeedEmbeddingFunction)
    assert embedder.name() == "assetfeed"
