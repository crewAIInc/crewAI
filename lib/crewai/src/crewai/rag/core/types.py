"""Core type definitions for RAG systems."""

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, TypeVar


if TYPE_CHECKING:
    from crewai.rag.core._array_types import (
        DType32,
        DType64,
        DTypeCommon,
        Embeddable,
        Embedding,
        Embeddings,
        FloatingType,
        Images,
        IntegerType,
        NumberType,
        ScalarType,
    )


__all__ = [
    "DType32",
    "DType64",
    "DTypeCommon",
    "Documents",
    "Embeddable",
    "Embedding",
    "Embeddings",
    "FloatingType",
    "Images",
    "IntegerType",
    "NumberType",
    "PyEmbedding",
    "PyEmbeddings",
    "ScalarType",
    "T",
]

T = TypeVar("T")

PyEmbedding = Sequence[float] | Sequence[int]
PyEmbeddings = list[PyEmbedding]

Documents = list[str]


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})


def __getattr__(name: str) -> Any:
    """Load the numpy-based types on first use; ``import crewai`` needs none of them."""
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from crewai.rag.core import _array_types

    return getattr(_array_types, name)
