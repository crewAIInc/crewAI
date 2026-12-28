"""Search the web and extract Markdown with Farlook."""

from __future__ import annotations

import json
import os
from typing import Annotated, TypeVar

from crewai.tools import BaseTool, EnvVar, ToolFailure
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    SecretStr,
    StringConstraints,
    ValidationError,
    field_validator,
)
import requests


class FarlookSearchInput(BaseModel):
    """Arguments the agent can use to find relevant pages."""

    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)] = (
        Field(description="Search query.")
    )
    max_results: int = Field(default=5, ge=1, le=10, description="Maximum results.")


class FarlookExtractInput(BaseModel):
    """Arguments the agent can use to read one result."""

    model_config = ConfigDict(hide_input_in_errors=True)

    url: HttpUrl = Field(description="Public HTTP(S) page URL to extract.")

    @field_validator("url")
    @classmethod
    def reject_credentials(cls, url: HttpUrl) -> HttpUrl:
        if url.username is not None or url.password is not None:
            raise ValueError("URL must not contain credentials")
        return url


class _SearchHit(BaseModel):
    title: str
    url: str
    content: str


class _SearchResponse(BaseModel):
    results: list[_SearchHit]


class _ExtractContent(BaseModel):
    markdown: str


class _ExtractPage(BaseModel):
    content: _ExtractContent


class _ExtractResponse(BaseModel):
    data: list[_ExtractPage]


_Response = TypeVar("_Response", bound=BaseModel)


class _FarlookTool(BaseTool):
    api_key: SecretStr | None = Field(
        default=None, description="Farlook API key. Falls back to FARLOOK_API_KEY."
    )
    env_vars: list[EnvVar] = Field(
        default_factory=lambda: [
            EnvVar(name="FARLOOK_API_KEY", description="Farlook API key", required=True)
        ]
    )

    def _post(
        self, endpoint: str, payload: dict[str, object], response_type: type[_Response]
    ) -> _Response | ToolFailure:
        key = (
            self.api_key.get_secret_value()
            if self.api_key
            else os.getenv("FARLOOK_API_KEY")
        )
        if not key:
            return ToolFailure(
                message="Configure a Farlook API key or set FARLOOK_API_KEY."
            )

        try:
            response = requests.post(
                f"https://farlook.dev/v1/{endpoint}",
                json=payload,
                headers={"Authorization": f"Bearer {key}"},
                timeout=30,
                allow_redirects=False,
            )
        except requests.Timeout:
            return ToolFailure(message=f"Farlook {endpoint} timed out.")
        except requests.RequestException:
            return ToolFailure(message=f"Could not reach the Farlook {endpoint} API.")

        if response.status_code != 200:
            return ToolFailure(
                message=f"Farlook {endpoint} returned HTTP {response.status_code}."
            )
        try:
            return response_type.model_validate_json(response.content)
        except ValidationError:
            return ToolFailure(
                message=f"Farlook {endpoint} returned an invalid response."
            )


class FarlookSearchTool(_FarlookTool):
    """Find candidate pages and return their titles, URLs and excerpts as JSON."""

    name: str = "Farlook Search"
    description: str = (
        "Search the web for relevant pages and return titles, URLs, and excerpts."
    )
    args_schema: type[BaseModel] = FarlookSearchInput

    def _run(self, *, query: str, max_results: int = 5) -> str | ToolFailure:
        response = self._post(
            "search", {"query": query, "max_results": max_results}, _SearchResponse
        )
        if isinstance(response, ToolFailure):
            return response
        return json.dumps(
            [hit.model_dump() for hit in response.results], ensure_ascii=False
        )


class FarlookExtractTool(_FarlookTool):
    """Return the readable Markdown from a selected page."""

    name: str = "Farlook Markdown Extraction"
    description: str = "Read a public web page and return its main content as Markdown."
    args_schema: type[BaseModel] = FarlookExtractInput

    def _run(self, *, url: HttpUrl) -> str | ToolFailure:
        response = self._post(
            "extract", {"url": str(url), "formats": ["markdown"]}, _ExtractResponse
        )
        if isinstance(response, ToolFailure):
            return response
        if not response.data:
            return ToolFailure(message="Farlook found no content for that URL.")
        return response.data[0].content.markdown
