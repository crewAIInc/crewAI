"""Tools for the FoxAPIs REST API: sourced company, funding, layoff and executive records."""

from __future__ import annotations

import json
import os
from typing import Any

from crewai.tools import BaseTool, EnvVar
from pydantic import BaseModel, Field
import requests


_BASE_URL = "https://api.foxapis.com"
_TIMEOUT = 60


class _FoxAPIsBase(BaseTool):
    """Shared request handling: bearer key from FOXAPIS_API_KEY, errors raised with the API's message."""

    base_url: str = _BASE_URL
    api_key: str | None = Field(
        default=None,
        description="FoxAPIs key. If not provided, FOXAPIS_API_KEY from the environment is used.",
    )
    env_vars: list[EnvVar] = Field(
        default_factory=lambda: [
            EnvVar(
                name="FOXAPIS_API_KEY",
                description="API key for FoxAPIs (free starting credits at https://foxapis.com/trial)",
                required=True,
            ),
        ]
    )

    def _request(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        query: dict[str, Any] | None = None,
    ) -> str:
        key = self.api_key or os.environ.get("FOXAPIS_API_KEY")
        if not key:
            raise ValueError(
                "FOXAPIS_API_KEY is not set. Get a key with free starting credits at https://foxapis.com/trial"
            )
        response = requests.request(
            method,
            f"{self.base_url.rstrip('/')}{path}",
            params={k: v for k, v in (query or {}).items() if v not in (None, "")},
            json={k: v for k, v in body.items() if v is not None}
            if body is not None
            else None,
            headers={"Authorization": f"Bearer {key}", "User-Agent": "crewai-tools"},
            timeout=_TIMEOUT,
        )
        if not response.ok:
            raise RuntimeError(
                f"FoxAPIs answered {response.status_code}: {response.text[:200]}"
            )
        return json.dumps(response.json(), indent=2)


class FoxAPIsEnrichPersonSchema(BaseModel):
    """Input for FoxAPIsEnrichPersonTool."""

    name: str = Field(..., description="Full name of the person.")
    company: str | None = Field(default=None, description="Their company, if known.")
    title: str | None = Field(default=None, description="Their job title, if known.")
    linkedin_url: str | None = Field(
        default=None, description="LinkedIn profile address, if known."
    )
    domain: str | None = Field(
        default=None, description="Company web domain, if known."
    )


class FoxAPIsEnrichPersonTool(_FoxAPIsBase):
    name: str = "FoxAPIs enrich person"
    description: str = (
        "Resolve a named person to sourced identity and contact fields. "
        "Optionally narrow by company, title, LinkedIn URL or company domain."
    )
    args_schema: type[BaseModel] = FoxAPIsEnrichPersonSchema

    def _run(self, **kwargs: Any) -> str:
        body = {key: kwargs.get(key) for key in FoxAPIsEnrichPersonSchema.model_fields}
        body["mode"] = "light"
        return self._request("POST", "/v1/enrich_person", body=body)


class FoxAPIsFindEmailSchema(BaseModel):
    """Input for FoxAPIsFindEmailTool."""

    website: str = Field(
        ..., description="Company website or domain, for example example.com."
    )
    name: str | None = Field(
        default=None, description="Full name of the person, when known."
    )


class FoxAPIsFindEmailTool(_FoxAPIsBase):
    name: str = "FoxAPIs find work email"
    description: str = (
        "Find the best work email for a person at a company website, with its "
        "verification status. Charged only when an email is found."
    )
    args_schema: type[BaseModel] = FoxAPIsFindEmailSchema

    def _run(self, **kwargs: Any) -> str:
        body = {key: kwargs.get(key) for key in FoxAPIsFindEmailSchema.model_fields}
        return self._request("POST", "/v1/find_email", body=body)


class FoxAPIsFormDSchema(BaseModel):
    """Input for FoxAPIsFormDTool."""

    state: str | None = Field(default=None, description="Two-letter US state code.")
    industry: str | None = Field(default=None, description="Industry group text.")
    amount_min: int | None = Field(
        default=None, description="Smallest offering amount in US dollars."
    )
    date_from: str | None = Field(
        default=None, description="Filed on or after this date (YYYY-MM-DD)."
    )
    date_to: str | None = Field(
        default=None, description="Filed on or before this date (YYYY-MM-DD)."
    )
    limit: int = Field(
        default=10,
        description="Most records to return; each returned record is charged.",
    )


class FoxAPIsFormDTool(_FoxAPIsBase):
    name: str = "FoxAPIs Form D raises"
    description: str = (
        "List SEC Form D private-placement raises (companies that raised money), "
        "filtered by state, industry, amount and filing date."
    )
    args_schema: type[BaseModel] = FoxAPIsFormDSchema

    def _run(self, **kwargs: Any) -> str:
        query = {key: kwargs.get(key) for key in FoxAPIsFormDSchema.model_fields}
        return self._request("GET", "/v1/raises/form-d/list", query=query)


class FoxAPIsLayoffsSchema(BaseModel):
    """Input for FoxAPIsLayoffsTool."""

    company: str | None = Field(default=None, description="Company name words.")
    state: str | None = Field(default=None, description="Two-letter US state code.")
    date_from: str | None = Field(
        default=None, description="Notices on or after this date (YYYY-MM-DD)."
    )
    date_to: str | None = Field(
        default=None, description="Notices on or before this date (YYYY-MM-DD)."
    )
    min_employees: int | None = Field(
        default=None, description="Smallest number of affected employees."
    )
    limit: int = Field(
        default=10,
        description="Most records to return; each returned record is charged.",
    )


class FoxAPIsLayoffsTool(_FoxAPIsBase):
    name: str = "FoxAPIs layoff notices"
    description: str = (
        "List US WARN-notice layoff records, filtered by company, state, date "
        "and number of affected employees."
    )
    args_schema: type[BaseModel] = FoxAPIsLayoffsSchema

    def _run(self, **kwargs: Any) -> str:
        query = {key: kwargs.get(key) for key in FoxAPIsLayoffsSchema.model_fields}
        return self._request("GET", "/v1/layoffs/list", query=query)


class FoxAPIsExecutiveChangesSchema(BaseModel):
    """Input for FoxAPIsExecutiveChangesTool."""

    company: str | None = Field(
        default=None, description="Words from the company name."
    )
    person: str | None = Field(
        default=None, description="First and last name of the person."
    )
    cik: int | None = Field(default=None, description="SEC CIK number.")
    filed_from: str | None = Field(
        default=None, description="Filed on or after this date (YYYY-MM-DD)."
    )
    filed_to: str | None = Field(
        default=None, description="Filed on or before this date (YYYY-MM-DD)."
    )
    page_size: int = Field(
        default=10,
        description="Most filings to return; each returned filing is charged.",
    )


class FoxAPIsExecutiveChangesTool(_FoxAPIsBase):
    name: str = "FoxAPIs executive changes"
    description: str = (
        "Executive appointments and departures reported on SEC Form 8-K Item 5.02, "
        "newest first, for a company, person or CIK."
    )
    args_schema: type[BaseModel] = FoxAPIsExecutiveChangesSchema

    def _run(self, **kwargs: Any) -> str:
        body = {
            key: kwargs.get(key) for key in FoxAPIsExecutiveChangesSchema.model_fields
        }
        return self._request("POST", "/v1/executive_changes", body=body)
