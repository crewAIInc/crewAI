"""AssetFeed embeddings provider."""

from pydantic import AliasChoices, Field

from crewai.rag.core.base_embeddings_provider import BaseEmbeddingsProvider
from crewai.rag.embeddings.providers.assetfeed.embedding_callable import (
    AssetFeedEmbeddingFunction,
)


class AssetFeedProvider(BaseEmbeddingsProvider[AssetFeedEmbeddingFunction]):
    """AssetFeed embeddings provider."""

    embedding_callable: type[AssetFeedEmbeddingFunction] = Field(
        default=AssetFeedEmbeddingFunction,
        description="AssetFeed embedding function class",
    )
    api_key: str = Field(
        description="AssetFeed API key",
        validation_alias=AliasChoices(
            "EMBEDDINGS_ASSETFEED_API_KEY", "ASSETFEED_API_KEY"
        ),
    )
    model_name: str = Field(
        default="assetfeed/assetfeed-embed-v1",
        description="Model name to use for embeddings",
        validation_alias=AliasChoices(
            "EMBEDDINGS_ASSETFEED_MODEL_NAME",
            "ASSETFEED_MODEL_NAME",
            "model",
        ),
    )
    api_base: str = Field(
        default="https://api.assetfeed.com/api/v1/models",
        description="Base URL for AssetFeed API requests",
        validation_alias=AliasChoices(
            "EMBEDDINGS_ASSETFEED_API_BASE", "ASSETFEED_API_BASE"
        ),
    )
    dimensions: int | None = Field(
        default=None,
        description="Embedding dimensions (1024, 512 or 256)",
        validation_alias=AliasChoices(
            "EMBEDDINGS_ASSETFEED_DIMENSIONS", "ASSETFEED_DIMENSIONS"
        ),
    )
    timeout: float = Field(
        default=60.0,
        description="Timeout in seconds for API calls",
        validation_alias=AliasChoices(
            "EMBEDDINGS_ASSETFEED_TIMEOUT", "ASSETFEED_TIMEOUT"
        ),
    )
