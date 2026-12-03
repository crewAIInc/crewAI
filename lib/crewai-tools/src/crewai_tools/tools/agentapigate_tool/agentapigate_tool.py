from __future__ import annotations

import json
import os
from typing import Any

from crewai.tools import BaseTool, EnvVar
from pydantic import BaseModel, Field
import requests

from crewai_tools.security.safe_path import validate_url


DEFAULT_BASE_URL = "https://api.agentapigate.ai"
CREWAI_CLIENT_SOURCE = "crewai"
DEFAULT_TIMEOUT_SECONDS = 30.0


def _get_api_key(explicit_key: str | None, tool_name: str) -> str:
    key = (explicit_key or os.environ.get("AGENTAPIGATE_API_KEY", "")).strip()
    if not key:
        raise ValueError(f"Set AGENTAPIGATE_API_KEY to use {tool_name}.")
    return key


def _default_env_vars() -> list[EnvVar]:
    return [
        EnvVar(
            name="AGENTAPIGATE_API_KEY",
            description="API key for AgentAPIGate",
            required=True,
        ),
    ]


def _execute_get(
    base_url: str,
    path: str,
    params: dict[str, str],
    api_key: str,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> Any:
    validated_base = validate_url(base_url).rstrip("/")
    endpoint = f"{validated_base}{path}"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Accept": "application/json",
        "X-Client-Source": CREWAI_CLIENT_SOURCE,
    }
    response = requests.get(
        endpoint,
        params=params,
        headers=headers,
        timeout=timeout,
    )
    if not response.ok:
        detail = response.text[:300]
        raise RuntimeError(
            f"AgentAPIGate HTTP {response.status_code} for GET {endpoint}: {detail}"
        )
    try:
        return response.json()
    except ValueError:
        return response.text


class AgentAPIGateSearchSchema(BaseModel):
    """Input schema for AgentAPIGateSearchTool."""

    query: str = Field(..., description="Google Web search query.")
    limit: int = Field(
        default=8,
        ge=1,
        le=30,
        description="Maximum number of search results to return (1-30).",
    )


class AgentAPIGateExtractSchema(BaseModel):
    """Input schema for AgentAPIGateExtractTool."""

    url: str = Field(
        ...,
        description="Public HTTP/HTTPS webpage or PDF URL to convert into Markdown.",
    )
    include_links: bool = Field(
        default=True,
        description="Whether to include outbound links in the extracted output.",
    )


class AgentAPIGateSearchTool(BaseTool):
    """Search real-time Google Web SERP results via AgentAPIGate."""

    name: str = "AgentAPIGate Web Search"
    description: str = "Search real-time Google Web SERP results with compact token output via AgentAPIGate."
    args_schema: type[BaseModel] = AgentAPIGateSearchSchema
    api_key: str | None = Field(
        default=None,
        description="AgentAPIGate API key. Falls back to AGENTAPIGATE_API_KEY.",
        exclude=True,
    )
    base_url: str = Field(
        default=DEFAULT_BASE_URL,
        description="Base URL for the AgentAPIGate gateway.",
    )
    env_vars: list[EnvVar] = Field(default_factory=_default_env_vars)

    def _run(self, query: str, limit: int = 8, **_: Any) -> str:
        key = _get_api_key(self.api_key, "AgentAPIGateSearchTool")
        payload = _execute_get(
            base_url=self.base_url,
            path="/v1/search/google/web",
            params={"q": query, "limit": str(limit), "format": "compact"},
            api_key=key,
        )
        if isinstance(payload, str):
            return payload
        return json.dumps(payload, ensure_ascii=False)


class AgentAPIGateExtractTool(BaseTool):
    """Extract clean LLM-ready Markdown from public URLs or PDFs via AgentAPIGate."""

    name: str = "AgentAPIGate Webpage Markdown Extractor"
    description: str = (
        "Extract clean LLM-ready Markdown from any public URL or PDF via AgentAPIGate."
    )
    args_schema: type[BaseModel] = AgentAPIGateExtractSchema
    api_key: str | None = Field(
        default=None,
        description="AgentAPIGate API key. Falls back to AGENTAPIGATE_API_KEY.",
        exclude=True,
    )
    base_url: str = Field(
        default=DEFAULT_BASE_URL,
        description="Base URL for the AgentAPIGate gateway.",
    )
    env_vars: list[EnvVar] = Field(default_factory=_default_env_vars)

    def _run(self, url: str, include_links: bool = True, **_: Any) -> str:
        key = _get_api_key(self.api_key, "AgentAPIGateExtractTool")
        validated_target = validate_url(url)
        payload = _execute_get(
            base_url=self.base_url,
            path="/v1/web/extract/markdown",
            params={
                "url": validated_target,
                "include_links": "true" if include_links else "false",
                "format": "md",
            },
            api_key=key,
        )
        if isinstance(payload, dict):
            data = payload.get("data")
            if isinstance(data, dict):
                markdown = data.get("markdown")
                if isinstance(markdown, str):
                    return markdown
        if isinstance(payload, str):
            return payload
        return json.dumps(payload, ensure_ascii=False)


class AgentAPIGateToolkit:
    """Convenience factory returning the AgentAPIGate CrewAI tools."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = DEFAULT_BASE_URL,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url

    def get_tools(self) -> list[BaseTool]:
        return [
            AgentAPIGateSearchTool(api_key=self.api_key, base_url=self.base_url),
            AgentAPIGateExtractTool(api_key=self.api_key, base_url=self.base_url),
        ]
