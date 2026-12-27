from typing import Any

from pydantic import BaseModel, Field

from crewai_tools.rag.data_types import DataType
from crewai_tools.tools.rag.rag_tool import RagTool


class FixedXLSXSearchToolSchema(BaseModel):
    """Input for XLSXSearchTool."""

    search_query: str = Field(
        ...,
        description="Mandatory search query you want to use to search the XLSX's content",
    )


class XLSXSearchToolSchema(FixedXLSXSearchToolSchema):
    """Input for XLSXSearchTool."""

    xlsx: str = Field(
        ..., description="File path or URL of an XLSX file to be searched"
    )


class XLSXSearchTool(RagTool):
    name: str = "Search an XLSX's content"
    description: str = (
        "A tool that can be used to semantic search a query from an XLSX's content."
    )
    args_schema: type[BaseModel] = XLSXSearchToolSchema

    def __init__(self, xlsx: str | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        if xlsx is not None:
            self.add(xlsx)
            self.description = f"A tool that can be used to semantic search a query the {xlsx} XLSX's content."
            self.args_schema = FixedXLSXSearchToolSchema
            self._generate_description()

    def add(self, xlsx: str) -> None:  # type: ignore[override]
        super().add(xlsx, data_type=DataType.XLSX)

    def _run(  # type: ignore[override]
        self,
        search_query: str,
        xlsx: str | None = None,
        similarity_threshold: float | None = None,
        limit: int | None = None,
    ) -> str:
        if xlsx is not None:
            self.add(xlsx)
        return super()._run(
            query=search_query, similarity_threshold=similarity_threshold, limit=limit
        )
