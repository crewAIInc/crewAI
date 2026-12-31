import os
from typing import Annotated, Any

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PlainSerializer,
    SerializeAsAny,
)

from crewai.knowledge.source.base_knowledge_source import BaseKnowledgeSource
from crewai.knowledge.source.crew_docling_source import CrewDoclingSource
from crewai.knowledge.source.csv_knowledge_source import CSVKnowledgeSource
from crewai.knowledge.source.excel_knowledge_source import ExcelKnowledgeSource
from crewai.knowledge.source.json_knowledge_source import JSONKnowledgeSource
from crewai.knowledge.source.pdf_knowledge_source import PDFKnowledgeSource
from crewai.knowledge.source.string_knowledge_source import StringKnowledgeSource
from crewai.knowledge.source.text_file_knowledge_source import (
    TextFileKnowledgeSource,
)
from crewai.knowledge.storage.base_knowledge_storage import BaseKnowledgeStorage
from crewai.knowledge.storage.knowledge_storage import KnowledgeStorage
from crewai.rag.core.base_embeddings_provider import BaseEmbeddingsProvider
from crewai.rag.embeddings.types import EmbedderConfig, without_credentials
from crewai.rag.types import SearchResult


_KNOWN_SOURCES: dict[str, type[BaseKnowledgeSource]] = {
    "string": StringKnowledgeSource,
    "docling": CrewDoclingSource,
    "csv": CSVKnowledgeSource,
    "excel": ExcelKnowledgeSource,
    "json": JSONKnowledgeSource,
    "pdf": PDFKnowledgeSource,
    "text_file": TextFileKnowledgeSource,
}


def _resolve_knowledge_sources(value: Any) -> Any:
    """Coerce list of dicts into typed BaseKnowledgeSource subclasses via source_type.

    Pass-through for anything else (existing instances, mocks).
    """
    if not isinstance(value, list):
        return value
    resolved: list[Any] = []
    for idx, item in enumerate(value):
        if isinstance(item, dict):
            tag = item.get("source_type")
            if not isinstance(tag, str):
                resolved.append(item)
                continue
            cls = _KNOWN_SOURCES.get(tag)
            if cls is None:
                raise ValueError(
                    f"Unknown source_type={tag!r} at index {idx}: "
                    f"expected one of {sorted(_KNOWN_SOURCES)}"
                )
            try:
                resolved.append(cls.model_validate(item))
            except Exception as exc:
                raise ValueError(
                    f"Failed to validate knowledge source at index {idx} "
                    f"with source_type={tag!r}: {exc}"
                ) from exc
        else:
            resolved.append(item)
    return resolved


os.environ["TOKENIZERS_PARALLELISM"] = "false"


def _serialize_embedder_spec(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, BaseEmbeddingsProvider):
        return without_credentials(value.model_dump(mode="json"))
    if isinstance(value, dict):
        return without_credentials(value)
    if isinstance(value, type) and issubclass(value, BaseEmbeddingsProvider):
        raise TypeError(
            f"Cannot checkpoint embedder class {value.__module__}.{value.__qualname__}: "
            "build_embedder requires an instance or ProviderSpec dict, not a class. "
            "Instantiate the provider before assigning it to Knowledge.embedder."
        )
    raise TypeError(
        f"Cannot serialize embedder of type {type(value).__name__}: "
        "expected ProviderSpec dict or BaseEmbeddingsProvider instance."
    )


def _resolve_knowledge_storage(value: Any) -> Any:
    """Coerce a dumped storage dict back into the default KnowledgeStorage.

    ``storage`` is typed to the abstract base, so a plain dict (from a
    checkpoint/dump) cannot validate against it. Custom storage instances
    pass through unchanged; a dumped custom storage restores as the default
    backend with its dumped fields.
    """
    if isinstance(value, dict):
        return KnowledgeStorage.model_validate(value)
    return value


class Knowledge(BaseModel):
    """
    Knowledge is a collection of sources and setup for the vector store to save and query relevant context.
    Args:
        sources: list[BaseKnowledgeSource] = Field(default_factory=list)
        storage: BaseKnowledgeStorage | None = Field(default=None)
        embedder: EmbedderConfig | None = None
    """

    sources: Annotated[
        list[SerializeAsAny[BaseKnowledgeSource]],
        BeforeValidator(_resolve_knowledge_sources),
    ] = Field(default_factory=list)
    model_config = ConfigDict(arbitrary_types_allowed=True)
    storage: Annotated[
        SerializeAsAny[BaseKnowledgeStorage] | None,
        BeforeValidator(_resolve_knowledge_storage),
    ] = Field(default=None)
    embedder: Annotated[
        EmbedderConfig | None,
        PlainSerializer(
            _serialize_embedder_spec, return_type=dict | None, when_used="json"
        ),
    ] = None
    collection_name: str | None = None

    def __init__(
        self,
        collection_name: str,
        sources: list[BaseKnowledgeSource],
        embedder: EmbedderConfig | None = None,
        storage: BaseKnowledgeStorage | None = None,
        **data: object,
    ) -> None:
        if storage is None:
            from crewai.knowledge.storage.factory import resolve_knowledge_storage

            custom = resolve_knowledge_storage(embedder, collection_name)
            storage = (
                custom
                if custom is not None
                else KnowledgeStorage(
                    embedder=embedder, collection_name=collection_name
                )
            )
        super().__init__(collection_name=collection_name, **data)
        # Every constructor argument must land on the model: previously
        # collection_name/embedder were dropped (always None in dumps) and
        # restored sources/storage stayed raw dicts, because pydantic routes
        # validation of this model through this __init__. Dict forms (from a
        # dump/checkpoint) are resolved to real objects; instances and mocks
        # pass through unchanged.
        self.sources = _resolve_knowledge_sources(sources)
        self.storage = _resolve_knowledge_storage(storage)
        self.embedder = embedder

    def query(
        self, query: list[str], results_limit: int = 5, score_threshold: float = 0.6
    ) -> list[SearchResult]:
        """
        Query across all knowledge sources to find the most relevant information.
        Returns the top_k most relevant chunks.

        Raises:
            ValueError: If storage is not initialized.
        """
        if self.storage is None:
            raise ValueError("Storage is not initialized.")

        return self.storage.search(
            query,
            limit=results_limit,
            score_threshold=score_threshold,
        )

    def add_sources(self) -> None:
        try:
            for source in self.sources:
                source.storage = self.storage
                source.add()
        except Exception as e:
            raise e

    def reset(self) -> None:
        if self.storage is None:
            raise ValueError("Storage is not initialized.")
        self.storage.reset()

    async def aquery(
        self, query: list[str], results_limit: int = 5, score_threshold: float = 0.6
    ) -> list[SearchResult]:
        """Query across all knowledge sources asynchronously.

        Args:
            query: List of query strings.
            results_limit: Maximum number of results to return.
            score_threshold: Minimum similarity score for results.

        Returns:
            The top results matching the query.

        Raises:
            ValueError: If storage is not initialized.
        """
        if self.storage is None:
            raise ValueError("Storage is not initialized.")

        return await self.storage.asearch(
            query,
            limit=results_limit,
            score_threshold=score_threshold,
        )

    async def aadd_sources(self) -> None:
        """Add all knowledge sources to storage asynchronously."""
        try:
            for source in self.sources:
                source.storage = self.storage
                await source.aadd()
        except Exception as e:
            raise e

    async def areset(self) -> None:
        """Reset the knowledge base asynchronously."""
        if self.storage is None:
            raise ValueError("Storage is not initialized.")
        await self.storage.areset()
