import os
from typing import Any, Literal

from crewai.tools import BaseTool, EnvVar


try:
    from linkup import LinkupClient

    LINKUP_AVAILABLE = True
except ImportError:
    LINKUP_AVAILABLE = False
    LinkupClient = Any  # type: ignore[misc,assignment]  # type placeholder when package is not available

from pydantic import Field, PrivateAttr


class LinkupSearchTool(BaseTool):
    name: str = "Linkup Search Tool"
    description: str = (
        "Performs an API call to Linkup to retrieve contextual information."
    )
    _client: Any = PrivateAttr()
    package_dependencies: list[str] = Field(default_factory=lambda: ["linkup-sdk"])
    env_vars: list[EnvVar] = Field(
        default_factory=lambda: [
            EnvVar(
                name="LINKUP_API_KEY", description="API key for Linkup", required=True
            ),
        ]
    )

    def __init__(self, api_key: str | None = None, **kwargs: Any) -> None:
        """Initialize the tool with an API key and any BaseTool options."""
        super().__init__(**kwargs)
        try:
            from linkup import LinkupClient
        except ImportError:
            import click

            if click.confirm(
                "You are missing the 'linkup-sdk' package. Would you like to install it?"
            ):
                import subprocess

                subprocess.run(["uv", "add", "linkup-sdk"], check=True)  # noqa: S607
                from linkup import LinkupClient

            else:
                raise ImportError(
                    "The 'linkup-sdk' package is required to use the LinkupSearchTool. "
                    "Please install it with: uv add linkup-sdk"
                ) from None
        self._client = LinkupClient(api_key=api_key or os.getenv("LINKUP_API_KEY"))

    def _run(
        self,
        query: str,
        depth: Literal["standard", "deep"] = "standard",
        output_type: Literal[
            "searchResults", "sourcedAnswer", "structured"
        ] = "searchResults",
        structured_output_schema: str | None = None,
    ) -> dict[str, Any]:
        """Executes a search using the Linkup API.

        :param query: The query to search for.
        :param depth: Search depth (default is "standard").
        :param output_type: Desired result type (default is "searchResults").
        :param structured_output_schema: JSON schema (as a string) describing
            the desired output. Required when ``output_type`` is
            ``"structured"``; the Linkup API rejects structured searches
            without it.
        :return: ``{"success": True, "results": [...]}`` for ``searchResults``,
            ``{"success": True, "answer": ..., "sources": [...]}`` for
            ``sourcedAnswer``, ``{"success": True, "data": ...}`` for
            ``structured``, or ``{"success": False, "error": ...}``.
        """
        if output_type == "structured" and not structured_output_schema:
            return {
                "success": False,
                "error": (
                    "structured_output_schema is required when "
                    "output_type='structured'"
                ),
            }
        try:
            response = self._client.search(
                query=query,
                depth=depth,
                output_type=output_type,
                structured_output_schema=structured_output_schema,
            )
            if output_type == "structured":
                data = getattr(response, "data", response)
                if hasattr(data, "model_dump"):
                    data = data.model_dump()
                return {"success": True, "data": data}
            if output_type == "sourcedAnswer":
                return {
                    "success": True,
                    "answer": response.answer,
                    "sources": [
                        {
                            "name": source.name,
                            "url": source.url,
                            "snippet": source.snippet,
                        }
                        for source in response.sources
                    ],
                }
            results = [
                {"name": result.name, "url": result.url, "content": result.content}
                for result in response.results
            ]
            return {"success": True, "results": results}
        except Exception as e:
            return {"success": False, "error": str(e)}
