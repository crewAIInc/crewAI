"""LanceDB client implementation of the RAG ``BaseClient`` protocol."""

from __future__ import annotations

import asyncio
from contextlib import AbstractContextManager, nullcontext
from typing import Any

from crewai_core.lock_store import lock
from typing_extensions import Unpack

from crewai.rag.core.base_client import (
    BaseClient,
    BaseCollectionAddParams,
    BaseCollectionParams,
    BaseCollectionSearchParams,
)
from crewai.rag.lancedb.utils import (
    _build_schema,
    _create_row_from_document,
    _normalize_cosine_distance,
    _process_search_rows,
    _sanitize_collection_name,
    _to_float_lists,
)
from crewai.rag.types import SearchResult


class LanceDBClient(BaseClient):
    """LanceDB implementation of the BaseClient protocol.

    Collections are LanceDB tables. Documents are stored with their embedding,
    text and JSON metadata, and found with cosine similarity search.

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
        self._vector_size: int | None = None

    # -- Internal helpers --

    def _write_lock(self) -> AbstractContextManager[Any]:
        """Cross-process lock that guards schema-changing writes."""
        return lock(self.lock_name) if self.lock_name else nullcontext()

    @property
    def vector_size(self) -> int:
        """Dimension of the embedder's vectors, measured once and cached."""
        if self._vector_size is None:
            declared = getattr(self.embedding_function, "vector_size", None)
            if isinstance(declared, int):
                self._vector_size = declared
            else:
                probe = _to_float_lists(self.embedding_function(["dimension probe"]))
                self._vector_size = len(probe[0])
        return self._vector_size

    def _has_table(self, name: str) -> bool:
        return name in self.client.list_tables().tables

    def _open_table(self, name: str) -> Any:
        if not self._has_table(name):
            raise ValueError(f"Collection '{name}' does not exist")
        return self.client.open_table(name)

    def _embed(self, texts: list[str]) -> list[list[float]]:
        return _to_float_lists(self.embedding_function(texts))

    @staticmethod
    def _check_dimension(table: Any, name: str, vectors: list[list[float]]) -> None:
        expected = table.schema.field("vector").type.list_size
        if vectors and len(vectors[0]) != expected:
            raise ValueError(
                f"Embedding dimension mismatch: collection '{name}' stores "
                f"{expected}-dimensional vectors but the embedder produced "
                f"{len(vectors[0])}-dimensional vectors."
            )

    # -- Synchronous API --

    def create_collection(self, **kwargs: Unpack[BaseCollectionParams]) -> None:
        """Create a new collection (a LanceDB table).

        Keyword Args:
            collection_name: Name of the collection to create. Must be unique.

        Raises:
            ValueError: If a collection with the same name already exists.
        """
        name = _sanitize_collection_name(kwargs["collection_name"])
        schema = _build_schema(self.vector_size)
        with self._write_lock():
            if self._has_table(name):
                raise ValueError(f"Collection '{name}' already exists")
            self.client.create_table(name, schema=schema)

    def get_or_create_collection(self, **kwargs: Unpack[BaseCollectionParams]) -> Any:
        """Get an existing collection or create it if it doesn't exist.

        Keyword Args:
            collection_name: Name of the collection to get or create.

        Returns:
            The LanceDB table.
        """
        name = _sanitize_collection_name(kwargs["collection_name"])
        if self._has_table(name):
            return self.client.open_table(name)

        schema = _build_schema(self.vector_size)
        with self._write_lock():
            # ``exist_ok`` covers another process creating it since the check.
            return self.client.create_table(name, schema=schema, exist_ok=True)

    def add_documents(self, **kwargs: Unpack[BaseCollectionAddParams]) -> None:
        """Add documents with their embeddings to a collection.

        A document with the same ID (its ``doc_id``, else a hash of its content
        and metadata) replaces the stored one, so saving twice does not
        duplicate it.

        Keyword Args:
            collection_name: The name of the collection to add documents to.
            documents: List of BaseRecord dicts containing document data.
            batch_size: Optional number of documents embedded and written per
                batch (default: the configured batch size).

        Raises:
            ValueError: If the collection doesn't exist, the documents list is
                empty, or the embedder's dimension differs from the collection's.
        """
        name = _sanitize_collection_name(kwargs["collection_name"])
        documents = kwargs["documents"]
        batch_size = kwargs.get("batch_size", self.default_batch_size)

        if not documents:
            raise ValueError("Documents list cannot be empty")

        table = self._open_table(name)
        for start in range(0, len(documents), batch_size):
            batch = documents[start : start + batch_size]
            vectors = self._embed([doc["content"] for doc in batch])
            self._check_dimension(table, name, vectors)
            # One row per ID within a batch; the last occurrence wins.
            rows = {
                row["id"]: row
                for row in (
                    _create_row_from_document(doc, vector)
                    for doc, vector in zip(batch, vectors, strict=True)
                )
            }
            with self._write_lock():
                (
                    table.merge_insert("id")
                    .when_matched_update_all()
                    .when_not_matched_insert_all()
                    .execute(list(rows.values()))
                )

    def search(
        self, **kwargs: Unpack[BaseCollectionSearchParams]
    ) -> list[SearchResult]:
        """Search for similar documents using a query.

        Keyword Args:
            collection_name: Name of the collection to search in.
            query: The text query to search for.
            limit: Maximum number of results to return.
            metadata_filter: Optional ``{key: value}`` pairs; a document must
                match all of them exactly.
            score_threshold: Optional minimum similarity score (0-1).

        Returns:
            Results ordered from most to least similar, each with ``id``,
            ``content``, ``metadata`` and ``score``.

        Raises:
            ValueError: If the collection doesn't exist or the embedder's
                dimension differs from the collection's.
        """
        name = _sanitize_collection_name(kwargs["collection_name"])
        limit = kwargs.get("limit", self.default_limit)
        metadata_filter = kwargs.get("metadata_filter")
        score_threshold = kwargs.get("score_threshold", self.default_score_threshold)

        table = self._open_table(name)
        query_vector = self._embed([kwargs["query"]])
        self._check_dimension(table, name, query_vector)

        total = table.count_rows()
        # Metadata is stored as JSON, so filtering happens after the vector
        # search. Fetch more rows until enough match or the table is exhausted.
        fetch = max(limit * 4, 20) if metadata_filter else limit
        while total:
            fetch = min(fetch, total)
            rows = table.search(query_vector[0]).metric("cosine").limit(fetch).to_list()
            results = _process_search_rows(rows, score_threshold, metadata_filter)
            # Rows come best first, so once the last one is below the threshold
            # no further row can qualify.
            below_threshold = score_threshold is not None and (
                _normalize_cosine_distance(float(rows[-1]["_distance"]))
                < score_threshold
            )
            if len(results) >= limit or fetch >= total or below_threshold:
                return results[:limit]
            fetch *= 2
        return []

    def delete_collection(self, **kwargs: Unpack[BaseCollectionParams]) -> None:
        """Delete a collection and all its data.

        Keyword Args:
            collection_name: Name of the collection to delete.

        Raises:
            ValueError: If the collection doesn't exist.
        """
        name = _sanitize_collection_name(kwargs["collection_name"])
        with self._write_lock():
            if not self._has_table(name):
                raise ValueError(f"Collection '{name}' does not exist")
            self.client.drop_table(name, ignore_missing=True)

    def reset(self) -> None:
        """Delete every collection in the database."""
        with self._write_lock():
            for name in self.client.list_tables().tables:
                self.client.drop_table(name, ignore_missing=True)

    # -- Asynchronous API --

    async def acreate_collection(self, **kwargs: Unpack[BaseCollectionParams]) -> None:
        await asyncio.to_thread(self.create_collection, **kwargs)

    async def aget_or_create_collection(
        self, **kwargs: Unpack[BaseCollectionParams]
    ) -> Any:
        return await asyncio.to_thread(self.get_or_create_collection, **kwargs)

    async def aadd_documents(self, **kwargs: Unpack[BaseCollectionAddParams]) -> None:
        await asyncio.to_thread(self.add_documents, **kwargs)

    async def asearch(
        self, **kwargs: Unpack[BaseCollectionSearchParams]
    ) -> list[SearchResult]:
        return await asyncio.to_thread(self.search, **kwargs)

    async def adelete_collection(self, **kwargs: Unpack[BaseCollectionParams]) -> None:
        await asyncio.to_thread(self.delete_collection, **kwargs)

    async def areset(self) -> None:
        await asyncio.to_thread(self.reset)
