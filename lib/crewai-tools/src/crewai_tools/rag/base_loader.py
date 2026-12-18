from abc import ABC, abstractmethod
import json
from typing import Any

from pydantic import BaseModel, Field

from crewai_tools.rag.misc import compute_sha256
from crewai_tools.rag.source_content import SourceContent


class LoaderResult(BaseModel):
    content: str = Field(description="The text content of the source")
    source: str = Field(description="The source of the content", default="unknown")
    metadata: dict[str, Any] = Field(
        description="The metadata of the source", default_factory=dict
    )
    doc_id: str = Field(description="The id of the document")


class BaseLoader(ABC):
    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config or {}

    @abstractmethod
    def load(self, content: SourceContent, **kwargs: Any) -> LoaderResult: ...

    @staticmethod
    def generate_doc_id(
        source_ref: str | None = None, content: str | None = None
    ) -> str:
        """Hash an unambiguous source/content pair, normalizing missing parts.

        Structured encoding keeps different component boundaries distinct.
        Identical pairs always produce the same ID.
        """
        source_ref = source_ref or ""
        content = content or ""
        return compute_sha256(json.dumps([source_ref, content]))
