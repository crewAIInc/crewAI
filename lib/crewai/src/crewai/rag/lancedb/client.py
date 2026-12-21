"""LanceDB client implementation of the RAG ``BaseClient`` protocol."""

from __future__ import annotations

from typing import Any

from typing_extensions import Unpack

from crewai.rag.core.base_client import (
    BaseClient,
    BaseCollectionAddParams,
    BaseCollectionParams,
    BaseCollectionSearchParams,
)
from crewai.rag.types import SearchResult


class LanceDBClient(BaseClient):
    """LanceDB implementation of the BaseClient protocol.

    Collections are LanceDB tables. Collection, document and search operations
    are added step by step; until then they raise ``NotImplementedError``.

    Attributes:
        client: The LanceDB connection.
        embedding_function: CrewAI embedding function (list of texts in, one
            vector per text out).
        default_limit: Default number of results to return in searches.
        default_score_threshold: Default minimum score for search results.
        default_batch_size: Default batch size for adding documents.
    """

    def __init__(
        self,
        client: Any,
        embedding_function: Any,
        default_limit: int = 5,
        default_score_threshold: float = 0.6,
        default_batch_size: int = 100,
        lock_name: str | None = None,
    ) -> None:
        """Initialize the client.

        Args:
            client: A LanceDB connection, from ``lancedb.connect``.
            embedding_function: Embedding function for text to vector conversion.
            default_limit: Default number of results to return in searches.
            default_score_threshold: Default minimum score for search results.
            default_batch_size: Default batch size for adding documents.
            lock_name: Name of the cross-process lock that guards writes.
        """
        self.client = client
        self.embedding_function = embedding_function
        self.default_limit = default_limit
        self.default_score_threshold = default_score_threshold
        self.default_batch_size = default_batch_size
        self.lock_name = lock_name

    def create_collection(self, **kwargs: Unpack[BaseCollectionParams]) -> None:
        raise NotImplementedError

    async def acreate_collection(self, **kwargs: Unpack[BaseCollectionParams]) -> None:
        raise NotImplementedError

    def get_or_create_collection(self, **kwargs: Unpack[BaseCollectionParams]) -> Any:
        raise NotImplementedError

    async def aget_or_create_collection(
        self, **kwargs: Unpack[BaseCollectionParams]
    ) -> Any:
        raise NotImplementedError

    def add_documents(self, **kwargs: Unpack[BaseCollectionAddParams]) -> None:
        raise NotImplementedError

    async def aadd_documents(self, **kwargs: Unpack[BaseCollectionAddParams]) -> None:
        raise NotImplementedError

    def search(
        self, **kwargs: Unpack[BaseCollectionSearchParams]
    ) -> list[SearchResult]:
        raise NotImplementedError

    async def asearch(
        self, **kwargs: Unpack[BaseCollectionSearchParams]
    ) -> list[SearchResult]:
        raise NotImplementedError

    def delete_collection(self, **kwargs: Unpack[BaseCollectionParams]) -> None:
        raise NotImplementedError

    async def adelete_collection(self, **kwargs: Unpack[BaseCollectionParams]) -> None:
        raise NotImplementedError

    def reset(self) -> None:
        raise NotImplementedError

    async def areset(self) -> None:
        raise NotImplementedError
