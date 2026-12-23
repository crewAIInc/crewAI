"""LanceDB configuration model."""

from __future__ import annotations

from dataclasses import field
import os
from typing import Any, Literal

from crewai_core.paths import db_storage_path
from pydantic.dataclasses import dataclass as pyd_dataclass

from crewai.rag.config.base import BaseRagConfig
from crewai.rag.lancedb.constants import DEFAULT_STORAGE_DIRNAME


def _default_uri() -> str:
    """Default database folder.

    Resolved when the config is created, so it follows ``CREWAI_STORAGE_DIR``.
    """
    return os.path.join(db_storage_path(), DEFAULT_STORAGE_DIRNAME)


def _default_embedding_function() -> Any:
    """Default embedder: OpenAI's text-embedding-3-small, like Chroma's default."""
    from crewai.rag.config.utils import default_embedding_function

    return default_embedding_function()


@pyd_dataclass(frozen=True)
class LanceDBConfig(BaseRagConfig):
    """Configuration for the LanceDB client.

    Attributes:
        uri: LanceDB database location: a local folder, or any URI LanceDB
            accepts (for example ``s3://bucket/path``).
        embedding_function: CrewAI embedding function. It takes a list of texts
            and returns one vector per text.
    """

    provider: Literal["lancedb"] = field(default="lancedb", init=False)
    uri: str = field(default_factory=_default_uri)
    embedding_function: Any = field(default_factory=_default_embedding_function)
