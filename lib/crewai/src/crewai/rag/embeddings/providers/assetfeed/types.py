"""Type definitions for AssetFeed embedding providers."""

from typing import Annotated, Literal

from typing_extensions import Required, TypedDict


class AssetFeedProviderConfig(TypedDict, total=False):
    """Configuration for AssetFeed provider."""

    api_key: str
    model_name: Annotated[str, "assetfeed/assetfeed-embed-v1"]
    api_base: Annotated[str, "https://api.assetfeed.com/api/v1/models"]
    dimensions: int
    timeout: Annotated[float, 60.0]


class AssetFeedProviderSpec(TypedDict, total=False):
    """AssetFeed provider specification."""

    provider: Required[Literal["assetfeed"]]
    config: AssetFeedProviderConfig
