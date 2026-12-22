"""AssetFeed embedding function implementation."""

from typing import Any, Literal

import httpx
import numpy as np
from typing_extensions import Unpack

from crewai.rag.core.base_embeddings_callable import EmbeddingFunction
from crewai.rag.core.types import Documents, Embeddings
from crewai.rag.embeddings.providers.assetfeed.types import AssetFeedProviderConfig


MAX_INPUTS_PER_REQUEST = 64

_HTTP_ERRORS = {
    401: "invalid or missing API key",
    402: "out of credits",
    429: "rate limit exceeded",
}


class AssetFeedEmbeddingFunction(EmbeddingFunction[Documents]):
    """Embedding function for AssetFeed models.

    ``__call__`` embeds documents; ``embed_query`` embeds search queries.
    """

    def __init__(self, **kwargs: Unpack[AssetFeedProviderConfig]) -> None:
        """Initialize AssetFeed embedding function.

        Args:
            **kwargs: Configuration parameters for AssetFeed.
        """
        self._api_key = kwargs["api_key"]
        self._model_name = kwargs.get("model_name", "assetfeed/assetfeed-embed-v1")
        self._url = (
            kwargs.get("api_base", "https://api.assetfeed.com/api/v1/models").rstrip(
                "/"
            )
            + "/embeddings"
        )
        self._dimensions = kwargs.get("dimensions")
        self._timeout = kwargs.get("timeout", 60.0)

    @staticmethod
    def name() -> str:
        """Return the name of the embedding function for ChromaDB compatibility."""
        return "assetfeed"

    def _embed(
        self, input: Documents, input_type: Literal["query", "document"]
    ) -> Embeddings:
        if isinstance(input, str):
            input = [input]
        if not input:
            raise ValueError("AssetFeed embeddings input cannot be empty.")

        vectors: Embeddings = []
        for start in range(0, len(input), MAX_INPUTS_PER_REQUEST):
            payload: dict[str, Any] = {
                "model": self._model_name,
                "input": input[start : start + MAX_INPUTS_PER_REQUEST],
                "input_type": input_type,
            }
            if self._dimensions is not None:
                payload["dimensions"] = self._dimensions

            response = httpx.post(
                self._url,
                json=payload,
                headers={"Authorization": f"Bearer {self._api_key}"},
                timeout=self._timeout,
            )
            if response.status_code in _HTTP_ERRORS:
                raise ValueError(
                    f"AssetFeed embeddings request failed "
                    f"({response.status_code}): {_HTTP_ERRORS[response.status_code]}"
                )
            response.raise_for_status()

            data = sorted(response.json()["data"], key=lambda item: item["index"])
            vectors.extend(
                np.array(item["embedding"], dtype=np.float32) for item in data
            )
        return vectors

    def __call__(self, input: Documents) -> Embeddings:
        """Embed documents.

        Args:
            input: Documents to embed.

        Returns:
            One float32 vector per document.
        """
        return self._embed(input, "document")

    def embed_query(self, input: Documents) -> Embeddings:
        """Embed search queries.

        Args:
            input: Queries to embed.

        Returns:
            One float32 vector per query.
        """
        return self._embed(input, "query")
