from typing import Any, cast

from pydantic import BaseModel, Field

from crewai_tools.tools.brave_search_tool.base import BraveSearchToolBase
from crewai_tools.tools.brave_search_tool.response_types import LocalPOIs
from crewai_tools.tools.brave_search_tool.schemas import (
    LocalPOIsDescriptionHeaders,
    LocalPOIsDescriptionParams,
    LocalPOIsHeaders,
    LocalPOIsParams,
)
from crewai_tools.utilities.api_url import api_url


DayOpeningHours = LocalPOIs.DayOpeningHours
OpeningHours = LocalPOIs.OpeningHours
LocationResult = LocalPOIs.LocationResult
LocalPOIsResponse = LocalPOIs.Response


def _flatten_slots(slots: list[DayOpeningHours]) -> list[dict[str, str]]:
    """Convert a list of DayOpeningHours dicts into simplified entries."""
    return [
        {
            "day": slot["full_name"].lower(),
            "opens": slot["opens"],
            "closes": slot["closes"],
        }
        for slot in slots
    ]


def _simplify_opening_hours(result: LocationResult) -> list[dict[str, str]] | None:
    """Collapse opening_hours into a flat list of {day, opens, closes} dicts."""
    hours = result.get("opening_hours")
    if not hours:
        return None

    entries: list[dict[str, str]] = []

    current = hours.get("current_day")
    if current:
        entries.extend(_flatten_slots(current))

    days = hours.get("days")
    if days:
        for day_slots in days:
            entries.extend(_flatten_slots(day_slots))

    return entries or None


class BraveLocalPOIsTool(BraveSearchToolBase):
    """A tool that retrieves local POIs using the Brave Search API."""

    name: str = "Brave Local POIs"
    args_schema: type[BaseModel] = LocalPOIsParams
    header_schema: type[BaseModel] = LocalPOIsHeaders
    description: str = (
        "A tool that retrieves local POIs using the Brave Search API. "
        "Results are returned as structured JSON data."
    )
    search_url: str = Field(
        default_factory=lambda: api_url(
            "BRAVE_BASE_URL", "https://api.search.brave.com", "/res/v1/local/pois"
        )
    )

    def _refine_request_payload(self, params: dict[str, Any]) -> dict[str, Any]:
        return params

    def _refine_response(self, response: dict[str, Any]) -> list[dict[str, Any] | None]:
        # Results are positional for the requested ids; an unknown or
        # expired id (ids are valid for 8 hours) yields a null entry.
        # Keep it as a None placeholder so entries stay lined up with
        # the requested ids instead of failing the whole call.
        results: list[dict[str, Any] | None] = response.get("results", [])
        return [
            {
                "title": result.get("title"),
                "url": result.get("url"),
                "description": result.get("description"),
                "address": result.get("postal_address", {}).get("displayAddress"),
                "contact": result.get("contact", {}).get("telephone")
                or result.get("contact", {}).get("email")
                or None,
                "opening_hours": _simplify_opening_hours(cast(LocationResult, result)),
            }
            if result is not None
            else None
            for result in results
        ]


class BraveLocalPOIsDescriptionTool(BraveSearchToolBase):
    """A tool that retrieves AI-generated descriptions for local POIs using the Brave Search API."""

    name: str = "Brave Local POI Descriptions"
    args_schema: type[BaseModel] = LocalPOIsDescriptionParams
    header_schema: type[BaseModel] = LocalPOIsDescriptionHeaders
    description: str = (
        "A tool that retrieves AI-generated descriptions for local POIs using the Brave Search API. "
        "Results are returned as structured JSON data."
    )
    search_url: str = Field(
        default_factory=lambda: api_url(
            "BRAVE_BASE_URL",
            "https://api.search.brave.com",
            "/res/v1/local/descriptions",
        )
    )

    def _refine_request_payload(self, params: dict[str, Any]) -> dict[str, Any]:
        return params

    def _refine_response(self, response: dict[str, Any]) -> list[dict[str, Any] | None]:
        # See BraveLocalPOIsTool._refine_response: expired ids yield
        # positional null entries, kept here as None placeholders.
        results: list[dict[str, Any] | None] = response.get("results", [])
        return [
            {
                "id": result.get("id"),
                "description": result.get("description"),
            }
            if result is not None
            else None
            for result in results
        ]
