"""Custom embedding function base implementation."""

from __future__ import annotations

from crewai.rag.core import types as rag_types
from crewai.rag.core.base_embeddings_callable import EmbeddingFunction


class CustomEmbeddingFunction(EmbeddingFunction[rag_types.Documents]):
    """Base class for custom embedding functions.

    This provides a concrete implementation that can be subclassed for custom embeddings.
    """

    def __call__(self, input: rag_types.Documents) -> rag_types.Embeddings:
        """Convert input documents to embeddings.

        Args:
            input: List of documents to embed.

        Returns:
            List of numpy arrays representing the embeddings.
        """
        raise NotImplementedError("Subclasses must implement __call__ method")
