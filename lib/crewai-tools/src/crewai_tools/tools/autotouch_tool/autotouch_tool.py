"""Read-only CrewAI tools for querying B2B leads and companies in Autotouch AI."""

from __future__ import annotations

import json
import os
from typing import Any, Literal
from urllib.parse import quote

from crewai.tools import BaseTool, EnvVar
from pydantic import BaseModel, Field
import requests


_DEFAULT_BASE_URL = "https://app.autotouch.ai/api"
_USER_AGENT = "crewai-autotouch-tool/0.1.0"
_MAX_RESPONSE_BYTES = 2 * 1024 * 1024


def _validate_base_url(base_url: str) -> str:
    cleaned = base_url.strip().rstrip("/")
    if not cleaned.startswith("https://"):
        raise ValueError("base_url must use https://")
    return cleaned


def _validate_resource_id(value: str, label: str) -> str:
    cleaned = value.strip()
    if not cleaned or "/" in cleaned or "\\" in cleaned or ".." in cleaned:
        raise ValueError(
            f"Invalid {label}: must be a non-empty identifier without path separators."
        )
    return quote(cleaned, safe="")


def _request_json(
    method: Literal["GET", "POST"],
    base_url: str,
    path: str,
    api_key: str,
    timeout: int,
    json_body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Accept": "application/json",
        "User-Agent": _USER_AGENT,
    }
    if json_body is not None:
        headers["Content-Type"] = "application/json"

    try:
        response = requests.request(
            method=method,
            url=f"{base_url}{path}",
            headers=headers,
            json=json_body,
            timeout=timeout,
            allow_redirects=False,
        )
    except requests.Timeout as exc:
        raise RuntimeError("Autotouch API request timed out.") from exc
    except requests.RequestException as exc:
        raise RuntimeError(
            f"Autotouch API request failed: {type(exc).__name__}"
        ) from exc

    if len(response.content) > _MAX_RESPONSE_BYTES:
        raise RuntimeError("Autotouch API response exceeded the 2 MiB safety limit.")

    if not response.ok:
        detail = ""
        try:
            payload = response.json()
            if isinstance(payload, dict):
                raw = (
                    payload.get("detail")
                    or payload.get("message")
                    or payload.get("error")
                )
                if raw:
                    detail = str(raw)
        except ValueError:
            pass
        suffix = f": {detail}" if detail else ""
        raise RuntimeError(f"Autotouch API error ({response.status_code}){suffix}")

    try:
        parsed = response.json()
    except ValueError as exc:
        raise RuntimeError("Autotouch API returned a non-JSON response.") from exc

    return parsed if isinstance(parsed, dict) else {"data": parsed}


class AutotouchLeadQuerySchema(BaseModel):
    """Input schema for AutotouchLeadQueryTool."""

    lead_id: str | None = Field(
        default=None,
        description="Optional unique Autotouch lead ID to retrieve directly via GET /leads/{lead_id}.",
    )
    search: str | None = Field(
        default=None,
        description="Optional free-text search across lead fields (name, email, title, company domain).",
    )
    limit: int = Field(
        default=25,
        ge=1,
        le=100,
        description="Maximum number of leads to return per page (1-100).",
    )
    cursor: str | None = Field(
        default=None,
        description="Optional opaque pagination cursor from a previous query response.",
    )
    include_count: bool = Field(
        default=True,
        description="Whether to include total_count in paginated query responses.",
    )
    include_research_data: bool = Field(
        default=False,
        description="Whether to include workspace enrichment and research fields.",
    )


class AutotouchCompanyQuerySchema(BaseModel):
    """Input schema for AutotouchCompanyQueryTool."""

    company_id: str | None = Field(
        default=None,
        description="Optional unique Autotouch company ID to retrieve directly via GET /companies/{company_id}.",
    )
    search: str | None = Field(
        default=None,
        description="Optional free-text search across company fields (name or domain).",
    )
    qualified_only: bool = Field(
        default=False,
        description="When true, return only qualified companies.",
    )
    limit: int = Field(
        default=25,
        ge=1,
        le=100,
        description="Maximum number of companies to return per page (1-100).",
    )
    cursor: str | None = Field(
        default=None,
        description="Optional opaque pagination cursor from a previous query response.",
    )


class AutotouchLeadQueryTool(BaseTool):
    """Read-only tool to search or retrieve B2B leads from Autotouch AI."""

    name: str = "Autotouch Lead Query"
    description: str = (
        "Search, paginate, or fetch B2B lead records by ID from an Autotouch AI "
        "workspace (https://www.autotouch.ai) via the official REST API."
    )
    args_schema: type[BaseModel] = AutotouchLeadQuerySchema
    base_url: str = Field(
        default=_DEFAULT_BASE_URL,
        description="Autotouch REST API base URL (must use https://).",
    )
    timeout: int = Field(
        default=30, ge=1, le=120, description="HTTP timeout in seconds."
    )
    api_key: str | None = Field(
        default=None,
        description="Autotouch Developer API Key. Falls back to AUTOTOUCH_API_KEY.",
        exclude=True,
    )
    env_vars: list[EnvVar] = Field(
        default_factory=lambda: [
            EnvVar(
                name="AUTOTOUCH_API_KEY",
                description="Scoped Developer API Key from Autotouch AI (leads:read scope)",
                required=True,
            ),
        ]
    )

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.base_url = _validate_base_url(self.base_url)
        if not self.api_key:
            self.api_key = os.environ.get("AUTOTOUCH_API_KEY")

    def _run(
        self,
        lead_id: str | None = None,
        search: str | None = None,
        limit: int = 25,
        cursor: str | None = None,
        include_count: bool = True,
        include_research_data: bool = False,
    ) -> str:
        resolved_key = (
            self.api_key or os.environ.get("AUTOTOUCH_API_KEY") or ""
        ).strip()
        if not resolved_key:
            raise ValueError(
                "AUTOTOUCH_API_KEY environment variable or api_key parameter is required."
            )

        if lead_id and lead_id.strip():
            encoded = _validate_resource_id(lead_id, "lead_id")
            data = _request_json(
                "GET", self.base_url, f"/leads/{encoded}", resolved_key, self.timeout
            )
            return json.dumps(data, ensure_ascii=False)

        pagination: dict[str, Any] = {"limit": max(1, min(int(limit), 100))}
        if cursor and cursor.strip():
            pagination["cursor"] = cursor.strip()

        payload: dict[str, Any] = {
            "pagination": pagination,
            "include_count": include_count,
            "include_research_data": include_research_data,
        }
        if search and search.strip():
            payload["search"] = search.strip()

        data = _request_json(
            "POST", self.base_url, "/leads/query", resolved_key, self.timeout, payload
        )
        return json.dumps(data, ensure_ascii=False)


class AutotouchCompanyQueryTool(BaseTool):
    """Read-only tool to search or retrieve B2B companies from Autotouch AI."""

    name: str = "Autotouch Company Query"
    description: str = (
        "Search, filter, paginate, or fetch B2B company records by ID from an "
        "Autotouch AI workspace (https://www.autotouch.ai) via the official REST API."
    )
    args_schema: type[BaseModel] = AutotouchCompanyQuerySchema
    base_url: str = Field(
        default=_DEFAULT_BASE_URL,
        description="Autotouch REST API base URL (must use https://).",
    )
    timeout: int = Field(
        default=30, ge=1, le=120, description="HTTP timeout in seconds."
    )
    api_key: str | None = Field(
        default=None,
        description="Autotouch Developer API Key. Falls back to AUTOTOUCH_API_KEY.",
        exclude=True,
    )
    env_vars: list[EnvVar] = Field(
        default_factory=lambda: [
            EnvVar(
                name="AUTOTOUCH_API_KEY",
                description="Scoped Developer API Key from Autotouch AI (companies:read scope)",
                required=True,
            ),
        ]
    )

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.base_url = _validate_base_url(self.base_url)
        if not self.api_key:
            self.api_key = os.environ.get("AUTOTOUCH_API_KEY")

    def _run(
        self,
        company_id: str | None = None,
        search: str | None = None,
        qualified_only: bool = False,
        limit: int = 25,
        cursor: str | None = None,
    ) -> str:
        resolved_key = (
            self.api_key or os.environ.get("AUTOTOUCH_API_KEY") or ""
        ).strip()
        if not resolved_key:
            raise ValueError(
                "AUTOTOUCH_API_KEY environment variable or api_key parameter is required."
            )

        if company_id and company_id.strip():
            encoded = _validate_resource_id(company_id, "company_id")
            data = _request_json(
                "GET",
                self.base_url,
                f"/companies/{encoded}",
                resolved_key,
                self.timeout,
            )
            return json.dumps(data, ensure_ascii=False)

        payload: dict[str, Any] = {
            "qualified_only": qualified_only,
            "limit": max(1, min(int(limit), 100)),
        }
        if search and search.strip():
            payload["search"] = search.strip()
        if cursor and cursor.strip():
            payload["cursor"] = cursor.strip()

        data = _request_json(
            "POST",
            self.base_url,
            "/companies/query",
            resolved_key,
            self.timeout,
            payload,
        )
        return json.dumps(data, ensure_ascii=False)
