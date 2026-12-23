"""Constants for the LanceDB RAG provider."""

from typing import Final


# Distinct from the memory store's "memory" folder so knowledge and memory never
# share a LanceDB database.
DEFAULT_STORAGE_DIRNAME: Final[str] = "lancedb_knowledge"
