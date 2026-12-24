from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Annotated, Any, TypeAlias

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator
from pydantic_core import PydanticKnownError
from typing_extensions import Self

from crewai.knowledge.storage.base_knowledge_storage import BaseKnowledgeStorage
from crewai.knowledge.storage.knowledge_storage import KnowledgeStorage


# ``KnowledgeStorage`` is re-exported for backwards compatibility; the ``storage``
# field below is typed to the base interface so any backend plugs in.
__all__ = ["BaseKnowledgeSource", "KnowledgeStorage"]


def _require_array(value: Any) -> Any:
    import numpy as np

    if not isinstance(value, np.ndarray):
        raise PydanticKnownError("is_instance_of", {"class": "ndarray"})
    return value


if TYPE_CHECKING:
    import numpy as np

    _Array: TypeAlias = np.ndarray[Any, np.dtype[Any]]
else:
    # Naming ndarray here would import numpy with every `import crewai`.
    _Array = Annotated[Any, AfterValidator(_require_array)]


class BaseKnowledgeSource(BaseModel, ABC):
    """Abstract base class for knowledge sources."""

    chunk_size: int = 4000
    chunk_overlap: int = 200
    chunks: list[str] = Field(default_factory=list)
    chunk_embeddings: list[_Array] = Field(default_factory=list, exclude=True)

    model_config = ConfigDict(arbitrary_types_allowed=True)
    storage: BaseKnowledgeStorage | None = Field(default=None)
    metadata: dict[str, Any] = Field(default_factory=dict)  # Currently unused
    collection_name: str | None = Field(default=None)

    @model_validator(mode="after")
    def _validate_chunk_config(self) -> Self:
        """Reject chunk configurations that cannot produce any chunks.

        ``_chunk_text`` advances by ``chunk_size - chunk_overlap``, so an
        overlap greater than or equal to the size makes the step zero or
        negative: zero raises a cryptic ``range()`` error while negative
        silently yields no chunks at all.
        """
        if self.chunk_size <= 0:
            raise ValueError(
                f"chunk_size must be a positive integer, got {self.chunk_size}"
            )
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must satisfy "
                f"0 <= chunk_overlap < chunk_size ({self.chunk_size})"
            )
        return self

    @abstractmethod
    def validate_content(self) -> Any:
        """Load and preprocess content from the source."""

    @abstractmethod
    def add(self) -> None:
        """Process content, chunk it, compute embeddings, and save them."""

    def get_embeddings(self) -> list[_Array]:
        """Return the list of embeddings for the chunks."""
        return self.chunk_embeddings

    def _chunk_text(self, text: str) -> list[str]:
        """Split text into chunks of ``chunk_size`` that overlap by ``chunk_overlap``.

        Stops once a chunk reaches the end of the text, so the last chunk is
        never just the tail of the one before it.
        """
        if not text:
            return []
        return [
            text[i : i + self.chunk_size]
            for i in range(
                0,
                max(len(text) - self.chunk_overlap, 1),
                self.chunk_size - self.chunk_overlap,
            )
        ]

    def _save_documents(self) -> None:
        """Save the documents to the storage.

        This method should be called after the chunks and embeddings are generated.

        Raises:
            ValueError: If no storage is configured.
        """
        if self.storage is not None:
            self.storage.save(self.chunks)
        else:
            raise ValueError("No storage found to save documents.")

    @abstractmethod
    async def aadd(self) -> None:
        """Process content, chunk it, compute embeddings, and save them asynchronously."""

    async def _asave_documents(self) -> None:
        """Save the documents to the storage asynchronously.

        This method should be called after the chunks and embeddings are generated.

        Raises:
            ValueError: If no storage is configured.
        """
        if self.storage is not None:
            await self.storage.asave(self.chunks)
        else:
            raise ValueError("No storage found to save documents.")
