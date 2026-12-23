"""Core type definitions for RAG systems."""

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, TypeVar


if TYPE_CHECKING:
    from crewai.rag.core._array_types import (
        DType32 as DType32,
        DType64 as DType64,
        DTypeCommon as DTypeCommon,
        Embeddable as Embeddable,
        Embedding as Embedding,
        Embeddings as Embeddings,
        FloatingType as FloatingType,
        Images as Images,
        IntegerType as IntegerType,
        NumberType as NumberType,
        ScalarType as ScalarType,
    )


T = TypeVar("T")

PyEmbedding = Sequence[float] | Sequence[int]
PyEmbeddings = list[PyEmbedding]

Documents = list[str]

_ARRAY_TYPES = frozenset(
    {
        "DType32",
        "DType64",
        "DTypeCommon",
        "Embeddable",
        "Embedding",
        "Embeddings",
        "FloatingType",
        "Images",
        "IntegerType",
        "NumberType",
        "ScalarType",
    }
)


def __getattr__(name: str) -> Any:
    """Load the numpy-based types on first use; ``import crewai`` needs none of them."""
    if name not in _ARRAY_TYPES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from crewai.rag.core import _array_types

    return getattr(_array_types, name)
