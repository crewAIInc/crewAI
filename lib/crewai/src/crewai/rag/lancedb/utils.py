"""Utility functions for the LanceDB RAG provider."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

import pyarrow as pa

from crewai.rag.types import BaseRecord, SearchResult


# LanceDB table names may contain only ASCII letters, digits, ``_``, ``-`` and ``.``.
_INVALID_COLLECTION_CHARS = re.compile(r"[^A-Za-z0-9_.\-]")
_MAX_COLLECTION_NAME_LENGTH = 200
_HASH_LENGTH = 8


def _sanitize_collection_name(name: str) -> str:
    """Make a collection name valid for LanceDB.

    Names that are already valid are returned unchanged, so existing collections
    keep their names. Any other name has its invalid characters replaced with
    ``_``, is shortened if too long, and gets a short hash of the original name
    appended. The hash keeps different original names (for example two agent
    roles that differ only in accents) from sharing one table.

    Args:
        name: The requested collection name, e.g. one built from an agent role.

    Returns:
        A name accepted by LanceDB.
    """
    if (
        name
        and name not in {".", ".."}
        and len(name) <= _MAX_COLLECTION_NAME_LENGTH
        and not _INVALID_COLLECTION_CHARS.search(name)
    ):
        return name

    digest = hashlib.sha256(name.encode("utf-8")).hexdigest()[:_HASH_LENGTH]
    cleaned = _INVALID_COLLECTION_CHARS.sub("_", name).strip(".")
    cleaned = cleaned[: _MAX_COLLECTION_NAME_LENGTH - _HASH_LENGTH - 1]
    return f"{cleaned}_{digest}" if cleaned else digest


def _build_schema(vector_size: int) -> Any:
    """Arrow schema of a collection table.

    Args:
        vector_size: Dimension of the embedding vectors.

    Returns:
        Schema with the document ``id``, its ``vector``, the text ``content`` and
        the ``metadata`` as a JSON string.
    """
    return pa.schema(
        [
            pa.field("id", pa.string(), nullable=False),
            pa.field("vector", pa.list_(pa.float32(), vector_size)),
            pa.field("content", pa.string()),
            pa.field("metadata", pa.string()),
        ]
    )


def _to_float_lists(vectors: Any) -> list[list[float]]:
    """Convert embedder output (lists or numpy arrays) to ``list[list[float]]``."""
    return [
        vector.tolist() if hasattr(vector, "tolist") else list(vector)
        for vector in vectors
    ]


def _normalize_cosine_distance(distance: float) -> float:
    """Convert LanceDB cosine distance to a similarity score in [0, 1].

    Cosine distance is ``1 - cosine_similarity`` and ranges over [0, 2]. This
    is the same normalization Qdrant (``(sim + 1) / 2``) and ChromaDB
    (``1 - distance / 2``) use, so ``score_threshold`` means the same thing in
    every backend.
    """
    return max(0.0, min(1.0, 1.0 - distance / 2.0))


def _record_metadata(doc: BaseRecord) -> dict[str, Any]:
    """Metadata of a document as a plain dict.

    A list of metadata dicts (the multi-document form) uses its first entry.
    """
    metadata = doc.get("metadata")
    if not metadata:
        return {}
    if isinstance(metadata, list):
        return dict(metadata[0]) if metadata[0] else {}
    return dict(metadata)


def _default_doc_id(content: str, metadata: dict[str, Any]) -> str:
    """Derive a stable ID from a document's content and metadata.

    Saving the same document again then replaces its row instead of adding a
    duplicate, matching how the ChromaDB and Qdrant clients identify documents.
    """
    key = content
    if metadata:
        key = f"{content}|{json.dumps(metadata, sort_keys=True, default=str)}"
    return hashlib.sha256(key.encode()).hexdigest()


def _create_row_from_document(doc: BaseRecord, vector: list[float]) -> dict[str, Any]:
    """Build a table row from a document and its embedding.

    Args:
        doc: Document with ``content`` and optional ``metadata`` and ``doc_id``.
        vector: The embedding of ``doc["content"]``.

    Returns:
        Row matching the collection schema.
    """
    metadata = _record_metadata(doc)
    doc_id = doc.get("doc_id") or metadata.get("doc_id")
    return {
        "id": str(doc_id) if doc_id else _default_doc_id(doc["content"], metadata),
        "vector": vector,
        "content": doc["content"],
        "metadata": json.dumps(metadata, default=str),
    }


def _matches_metadata_filter(
    metadata: dict[str, Any], metadata_filter: dict[str, Any] | None
) -> bool:
    """True when every ``key: value`` pair of the filter equals the metadata."""
    if not metadata_filter:
        return True
    return all(
        key in metadata and metadata[key] == value
        for key, value in metadata_filter.items()
    )


def _process_search_rows(
    rows: list[dict[str, Any]],
    score_threshold: float | None,
    metadata_filter: dict[str, Any] | None,
) -> list[SearchResult]:
    """Turn LanceDB result rows into ``SearchResult`` dicts.

    Rows below ``score_threshold`` or not matching ``metadata_filter`` are
    dropped.
    """
    results: list[SearchResult] = []
    for row in rows:
        score = _normalize_cosine_distance(float(row["_distance"]))
        if score_threshold is not None and score < score_threshold:
            continue
        metadata = json.loads(row["metadata"]) if row.get("metadata") else {}
        if not _matches_metadata_filter(metadata, metadata_filter):
            continue
        results.append(
            {
                "id": row["id"],
                "content": row["content"],
                "metadata": metadata,
                "score": score,
            }
        )
    return results
