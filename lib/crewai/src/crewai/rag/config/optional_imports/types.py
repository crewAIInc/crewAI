"""Type definitions for optional imports."""

from typing import Annotated, Literal


SupportedProvider = Annotated[
    Literal["chromadb", "lancedb", "qdrant"],
    "Supported RAG provider types, add providers here as they become available",
]
