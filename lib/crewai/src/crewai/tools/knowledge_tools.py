"""Knowledge tool that lets a standalone agent search its knowledge sources."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from crewai.tools.base_tool import BaseTool
from crewai.utilities.i18n import I18N_DEFAULT


class SearchKnowledgeSchema(BaseModel):
    """Schema for the search knowledge tool."""

    queries: list[str] = Field(
        ...,
        description=(
            "One or more search queries. Pass several to look for different "
            "things at once."
        ),
    )


class SearchKnowledgeTool(BaseTool):
    """Tool that searches an agent's knowledge sources for one or more queries."""

    name: str = "Search knowledge"
    description: str = ""
    args_schema: type[BaseModel] = SearchKnowledgeSchema
    knowledge: Any = Field(exclude=True)
    results_limit: int = 5
    score_threshold: float = 0.6

    def _run(self, queries: list[str] | str, **kwargs: Any) -> str:
        """Search the knowledge sources.

        Args:
            queries: One or more search queries (string or list of strings).

        Returns:
            The matching passages, or a message when nothing matched.
        """
        if isinstance(queries, str):
            queries = [queries]
        results = self.knowledge.query(
            queries,
            results_limit=self.results_limit,
            score_threshold=self.score_threshold,
        )
        passages = [r["content"] for r in results if r and r.get("content")]
        if not passages:
            return "No relevant knowledge found."
        return "Found knowledge:\n" + "\n---\n".join(passages)


def create_knowledge_tool(knowledge: Any, config: dict[str, Any]) -> BaseTool:
    """Create a SearchKnowledgeTool for ``knowledge``.

    Args:
        knowledge: A Knowledge instance whose sources are already added.
        config: ``KnowledgeConfig`` fields (``results_limit``, ``score_threshold``).

    Returns:
        The search tool.
    """
    return SearchKnowledgeTool(
        knowledge=knowledge,
        description=I18N_DEFAULT.tools("search_knowledge"),
        **config,
    )
