"""Sitelas tools: build, change and run real websites from a crew.

Each tool calls the Sitelas REST API (https://sitelas.com/api/v1) with a
Sitelas API key, ``SITELAS_API_KEY`` (sitelas.com → Dashboard → Settings → API
keys; read & write to create and change sites). No SDK: ``requests`` only.
"""

from __future__ import annotations

import os
import time
from typing import Any
import uuid

from crewai.tools import BaseTool, EnvVar
from crewai.tools.tool_failure import ToolFailure
from pydantic import BaseModel, Field
import requests


_DEFAULT_BASE_URL = "https://sitelas.com"
_TIMEOUT = 30
_START_TIMEOUT = 120
_POLL_SECONDS = 5
# Statuses worth trying again later: rate limit, store briefly unavailable.
_RETRYABLE = {429, 502, 503, 504}
# Statuses that leave it unknown whether the request reached Sitelas.
_NO_ANSWER = {502, 503, 504}


def _env_vars() -> list[EnvVar]:
    return [
        EnvVar(
            name="SITELAS_API_KEY",
            description="Sitelas API key (stl_pat_…), from sitelas.com → Dashboard → Account → API keys",
            required=True,
        ),
    ]


class _SitelasBaseTool(BaseTool):
    """Shared request handling: the API key, errors as ToolFailure."""

    api_key: str | None = Field(default=None, exclude=True)
    base_url: str | None = None
    env_vars: list[EnvVar] = Field(default_factory=_env_vars)

    def _request(
        self, method: str, path: str, timeout: float = _TIMEOUT, **kwargs: Any
    ) -> Any:
        key = self.api_key or os.getenv("SITELAS_API_KEY")
        if not key:
            return ToolFailure(
                message="SITELAS_API_KEY is not set. Create a key at sitelas.com → Dashboard → Account → API keys.",
                code="missing_api_key",
            )
        base = (
            self.base_url or os.getenv("SITELAS_BASE_URL") or _DEFAULT_BASE_URL
        ).rstrip("/")
        try:
            res = requests.request(
                method,
                f"{base}/api/v1{path}",
                headers={
                    "Authorization": f"Bearer {key}",
                    "Accept": "application/json",
                    "User-Agent": "crewai-tools",
                },
                timeout=timeout,
                **kwargs,
            )
        except requests.RequestException as err:
            return ToolFailure(
                message=f"Could not reach Sitelas: {err}",
                code="network_error",
                retryable=True,
            )
        try:
            body = res.json()
        except ValueError:
            body = None
        if res.status_code >= 400:
            error = body.get("error") if isinstance(body, dict) else None
            error = error if isinstance(error, dict) else {}
            return ToolFailure(
                message=error.get("message") or res.reason or "Request failed",
                code=error.get("code") or f"http_{res.status_code}",
                retryable=res.status_code in _RETRYABLE,
                details={"status": res.status_code},
            )
        return body


def _no_answer(failure: ToolFailure) -> bool:
    """True when the request got no answer, so it may or may not have run."""
    return (
        failure.code == "network_error" or failure.details.get("status") in _NO_ANSWER
    )


class _NoInput(BaseModel):
    pass


class SitelasListSitesTool(_SitelasBaseTool):
    name: str = "Sitelas: list sites"
    description: str = (
        "List the websites on the Sitelas account: id, subdomain, whether it is "
        "published, its preview or live URL and plan. Use it to find the "
        "site_id the other Sitelas tools need."
    )
    args_schema: type[BaseModel] = _NoInput

    def _run(self, **_: Any) -> Any:
        return self._request("GET", "/sites")


class SitelasListTemplatesTool(_SitelasBaseTool):
    name: str = "Sitelas: list templates"
    description: str = (
        "List Sitelas website templates (slug, name, category, one-line "
        "description). Pick the one that best fits the business before "
        "creating a site."
    )
    args_schema: type[BaseModel] = _NoInput

    def _run(self, **_: Any) -> Any:
        return self._request("GET", "/templates")


class SitelasCreateSiteInput(BaseModel):
    template: str = Field(
        ..., description="Template slug from 'Sitelas: list templates'."
    )
    name: str = Field(
        ..., description="The business or site name, up to 60 characters."
    )
    subdomain: str | None = Field(
        default=None,
        description="Optional address: 3-32 of a-z, 0-9 and '-' (name.sitelas.com).",
    )


class SitelasCreateSiteTool(_SitelasBaseTool):
    name: str = "Sitelas: create site"
    description: str = (
        "Create a new website on Sitelas from a template, as a draft (not "
        "published). Returns the site id and its preview URL. To fill it with "
        "the business's own words, photos and pages, follow up with "
        "'Sitelas: ask assistant'."
    )
    args_schema: type[BaseModel] = SitelasCreateSiteInput

    def _run(self, template: str, name: str, subdomain: str | None = None) -> Any:
        body: dict[str, Any] = {"template": template, "name": name}
        if subdomain:
            body["subdomain"] = subdomain
        return self._request("POST", "/sites", json=body)


class SitelasAskAssistantInput(BaseModel):
    site_id: str = Field(..., description="The site id from 'Sitelas: list sites'.")
    instruction: str = Field(
        ...,
        description=(
            "What to do, in plain words, up to 4000 characters: e.g. 'Rewrite "
            "the home page for a family bakery in Austin and add an "
            "opening-hours section.'"
        ),
    )
    image_urls: list[str] | None = Field(
        default=None, description="Up to 5 public https image URLs it may use."
    )
    request_id: str | None = Field(
        default=None,
        description=(
            "Only to recover a request whose start got no answer: pass the "
            "request_id that answer gave, with the same site_id, instruction "
            "and image_urls. Leave empty otherwise."
        ),
    )


class SitelasAskAssistantTool(_SitelasBaseTool):
    name: str = "Sitelas: ask assistant"
    description: str = (
        "Ask the Sitelas website assistant to change a site: copy, pages, "
        "sections, images, theme, SEO, collections. It does the work and "
        "replies with what it did and a preview URL. It never publishes: the "
        "change waits for the owner's approval (awaiting_approval, "
        "approve_url). Uses the owner's Sitelas AI credits and can take a few "
        "minutes; if it is still running it returns status 'working' and an id "
        "for 'Sitelas: get request'. If it returns status 'unknown', follow its "
        "note (resend with the same request_id); never start the same change "
        "twice."
    )
    args_schema: type[BaseModel] = SitelasAskAssistantInput
    wait_seconds: int = Field(
        default=600,
        description="How long to wait for the result before returning 'working'.",
    )

    def _run(
        self,
        site_id: str,
        instruction: str,
        image_urls: list[str] | None = None,
        request_id: str | None = None,
    ) -> Any:
        deadline = time.monotonic() + max(0, self.wait_seconds)

        def left() -> float:
            return deadline - time.monotonic()

        # Its own request_id: a retry after a dropped connection returns the
        # same request instead of starting (and charging) a second one.
        request_id = request_id or uuid.uuid4().hex
        body: dict[str, Any] = {
            "instruction": instruction,
            "wait": False,
            "request_id": request_id,
        }
        if image_urls:
            body["image_urls"] = list(image_urls)[:5]
        path = f"/sites/{site_id}/assistant"
        task = self._request(
            "POST", path, timeout=min(_START_TIMEOUT, max(15, left())), json=body
        )
        if isinstance(task, ToolFailure) and task.retryable:
            task = self._request("POST", path, timeout=15, json=body)
        if isinstance(task, ToolFailure) and _no_answer(task):
            return {
                "status": "unknown",
                "request_id": request_id,
                "site_id": site_id,
                "note": (
                    "Sitelas did not answer, so this request may or may not have "
                    "started. Do not send it as a new request. To find out "
                    "without paying twice, call 'Sitelas: ask assistant' again "
                    "with the same site_id, instruction and image_urls and "
                    f"request_id '{request_id}': it returns the existing request "
                    "if it started, or starts it once if it did not."
                ),
            }

        while isinstance(task, dict) and task.get("status") == "working" and left() > 0:
            time.sleep(min(_POLL_SECONDS, left()))
            latest = self._request(
                "GET",
                f"/assistant/tasks/{task['id']}",
                timeout=max(1, min(_TIMEOUT, left())),
            )
            if isinstance(latest, ToolFailure):
                return {
                    **task,
                    "note": (
                        f"Could not check on the request just now ({latest.message}). "
                        "It is still running: check it later with 'Sitelas: get "
                        "request' and its id. Do not send it again."
                    ),
                }
            task = latest
        return task


class SitelasGetRequestInput(BaseModel):
    request_id: str = Field(
        ..., description="The id 'Sitelas: ask assistant' returned."
    )


class SitelasGetRequestTool(_SitelasBaseTool):
    name: str = "Sitelas: get request"
    description: str = (
        "Check an assistant request that came back with status 'working': "
        "returns its status now, and the reply and preview URL once it is done."
    )
    args_schema: type[BaseModel] = SitelasGetRequestInput

    def _run(self, request_id: str) -> Any:
        return self._request("GET", f"/assistant/tasks/{request_id}")


class SitelasListSubmissionsInput(BaseModel):
    site_id: str = Field(..., description="The site id from 'Sitelas: list sites'.")
    limit: int = Field(default=20, description="How many, newest first (1-100).")
    form_type: str | None = Field(
        default=None, description="Only this kind: contact, quote, booking, ..."
    )


class SitelasListSubmissionsTool(_SitelasBaseTool):
    name: str = "Sitelas: list form submissions"
    description: str = (
        "Read the newest form submissions (contact, quote and booking "
        "requests) visitors sent through a Sitelas site."
    )
    args_schema: type[BaseModel] = SitelasListSubmissionsInput

    def _run(self, site_id: str, limit: int = 20, form_type: str | None = None) -> Any:
        params: dict[str, Any] = {"limit": max(1, min(int(limit), 100))}
        if form_type:
            params["form_type"] = form_type
        return self._request("GET", f"/sites/{site_id}/submissions", params=params)
