"""AssetFeed embedding providers."""

from crewai.rag.embeddings.providers.assetfeed.assetfeed_provider import (
    AssetFeedProvider,
)
from crewai.rag.embeddings.providers.assetfeed.types import (
    AssetFeedProviderConfig,
    AssetFeedProviderSpec,
)


__all__ = [
    "AssetFeedProvider",
    "AssetFeedProviderConfig",
    "AssetFeedProviderSpec",
]
