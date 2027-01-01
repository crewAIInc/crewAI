from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, Field

from ._base import _LusorBaseTool


class LusorScrapeToolSchema(BaseModel):
    url: str = Field(
        ...,
        description="App address (such as app://settings/general/about) or web URL to scrape on a phone.",
    )
    formats: list[str | dict[str, Any]] | None = Field(
        default=None,
        description="Output formats such as ['markdown'], ['markdown', 'screenshot'], or a json/video format object.",
    )
    json_schema: dict[str, Any] | None = Field(
        default=None,
        description="Optional JSON Schema object for structured JSON extraction from the screen.",
    )
    app: str | None = Field(
        default=None,
        description="Optional app name or package ID to open a web URL in.",
    )
    device: str | None = Field(
        default=None,
        description="Optional Lusor device ID. Omit to use the default connected phone.",
    )
    read: Literal["hybrid", "screen"] | None = Field(
        default=None,
        description="Optional screen read mode ('hybrid' or 'screen').",
    )
    max_screens: int | None = Field(
        default=None,
        ge=1,
        le=50,
        description="Maximum number of screens to scroll and read (1 to 50).",
    )
    fresh_launch: bool = Field(
        default=False,
        description="Stop and cold-launch the app before opening the address.",
    )
    wait: bool = Field(
        default=True,
        description="Poll GET /v1/scrape/{id} until the scrape completes.",
    )


class LusorScrapeTool(_LusorBaseTool):
    name: str = "lusor_scrape"
    description: str = (
        "Open an app address (app://...) or web URL on a real iPhone or Android phone via Lusor "
        "and return Markdown, structured JSON, screenshots, or video data."
    )
    args_schema: type[BaseModel] = LusorScrapeToolSchema

    def _run(
        self,
        url: str,
        formats: list[str | dict[str, Any]] | None = None,
        json_schema: dict[str, Any] | None = None,
        app: str | None = None,
        device: str | None = None,
        read: Literal["hybrid", "screen"] | None = None,
        max_screens: int | None = None,
        fresh_launch: bool = False,
        wait: bool = True,
    ) -> str:
        clean_url = url.strip()
        if not clean_url:
            raise ValueError("url is required.")

        payload: dict[str, Any] = {"url": clean_url}
        resolved_formats: list[Any] = list(formats) if formats else []
        if json_schema is not None:
            resolved_formats = [item for item in resolved_formats if item != "json"]
            resolved_formats.append({"type": "json", "schema": json_schema})
        if resolved_formats:
            payload["formats"] = resolved_formats
        if app:
            payload["app"] = app.strip()
        if device:
            payload["device"] = device.strip()
        if read:
            payload["read"] = read
        if max_screens is not None:
            payload["maxScreens"] = max_screens
        if fresh_launch:
            payload["freshLaunch"] = True

        with self._create_client() as client:
            result = client.scrape(
                payload,
                wait=wait,
                poll_interval_seconds=self.poll_interval_seconds,
                timeout_seconds=self.timeout_seconds,
            )
        return json.dumps(result, ensure_ascii=False)
