"""Give an agent only the database tables a question needs, out of the ones the caller may read."""

from __future__ import annotations

import importlib
import os
from typing import TYPE_CHECKING, Any

from crewai.tools import BaseTool, EnvVar, ToolFailure
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr


if TYPE_CHECKING:
    from schemagate import Catalog, Principal


# The same words whether nothing matched or nothing is visible, so that a caller
# cannot tell a table that does not exist from one they may not read.
NOTHING_VISIBLE = "No tables are available to answer this question."


class SchemagateToolSchema(BaseModel):
    """Input schema for SchemagateTool.

    The question is the only input, so the model cannot choose who it is asking
    as: the caller is set by the application when it creates the tool.
    """

    model_config = ConfigDict(strict=True, extra="forbid")

    question: str = Field(
        ...,
        pattern=r"\S",
        description="The user's question about the data, in their own words.",
    )


class SchemagateTool(BaseTool):
    """Return SQL DDL for only the tables a question needs and the caller may read.

    Selection runs offline (BM25 plus a small local embedder) and makes no model
    call. Pair it with a tool that runs SQL, such as ``NL2SQLTool``. It limits what
    the model sees; it is not a substitute for permissions in the database.
    """

    name: str = "Schemagate Schema Selection Tool"
    description: str = (
        "Returns SQL DDL for only the database tables and columns needed to answer "
        "a question, out of the ones the caller may read. Call it before writing "
        "SQL, and write SQL only against the tables it returns."
    )
    args_schema: type[BaseModel] = SchemagateToolSchema
    database_url: str | None = Field(
        default=None,
        description=(
            "SQLAlchemy URL of the database, or 'demo' for a bundled sample schema. "
            "Defaults to the SCHEMAGATE_DATABASE_URL environment variable."
        ),
    )
    subject: str | None = Field(
        default=None,
        description=(
            "Who the agent acts for, such as 'okta:jdoe'. Set by the application, "
            "never by the model."
        ),
    )
    roles: list[str] = Field(default_factory=list, description="The caller's roles.")
    restrict: dict[str, list[str]] = Field(
        default_factory=dict,
        description=(
            "Table name to the roles that may read it. Applied when the tool builds "
            "the catalog from database_url."
        ),
    )
    top_k: int = Field(
        default=6,
        ge=1,
        description="How many tables to rank in; tables they join to are added on top.",
    )
    max_columns: int = Field(
        default=40, ge=1, description="How many columns to show per table."
    )
    package_dependencies: list[str] = Field(default_factory=lambda: ["schemagate"])
    env_vars: list[EnvVar] = Field(
        default_factory=lambda: [
            EnvVar(
                name="SCHEMAGATE_DATABASE_URL",
                description="SQLAlchemy URL of the database to select tables from",
                required=False,
            ),
        ]
    )
    _catalog: Catalog | None = PrivateAttr(default=None)

    def __init__(self, *, catalog: Catalog | None = None, **kwargs: Any) -> None:
        """Create the tool.

        Args:
            catalog: A schemagate ``Catalog`` to select from. When omitted, the tool
                builds one from ``database_url`` on first use and reuses it.
            **kwargs: Tool fields, such as ``database_url``, ``subject`` and ``roles``.

        Raises:
            ImportError: If the optional ``schemagate`` package is not installed.
        """
        super().__init__(**kwargs)
        try:
            importlib.import_module("schemagate")
        except ImportError as error:
            raise ImportError(
                "The 'schemagate' package is required to use SchemagateTool. "
                "Install it with: uv add 'crewai-tools[schemagate]'"
            ) from error
        self._catalog = catalog

    def _get_catalog(self) -> Catalog:
        if self._catalog is None:
            url = self.database_url or os.environ.get("SCHEMAGATE_DATABASE_URL")
            if not url:
                raise ValueError(
                    "SchemagateTool needs database_url, or SCHEMAGATE_DATABASE_URL "
                    "in the environment."
                )
            if url == "demo":
                from schemagate.demo_schema import demo_catalog

                catalog = demo_catalog()
            else:
                from schemagate import Catalog

                catalog = Catalog().bootstrap(url)
            for table, table_roles in self.restrict.items():
                catalog.restrict(table, list(table_roles))
            self._catalog = catalog
        return self._catalog

    def _principal(self) -> Principal | None:
        if self.subject is None and not self.roles:
            return None  # only tables with no role restriction are visible
        from schemagate import Principal

        return Principal(self.subject or "crewai:agent", roles=frozenset(self.roles))

    def _run(self, question: str) -> str | ToolFailure:
        """Return the selected tables as DDL, or a ``ToolFailure``."""
        try:
            selection = self._get_catalog().select(
                question, top_k=self.top_k, principal=self._principal()
            )
        except Exception as error:
            return ToolFailure(
                message=f"Schema selection failed: {error}", code=type(error).__name__
            )
        if not selection.table_names:
            return NOTHING_VISIBLE
        return selection.prompt_fragment(max_columns=self.max_columns)
