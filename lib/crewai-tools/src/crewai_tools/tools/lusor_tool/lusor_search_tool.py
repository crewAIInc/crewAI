from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, Field

from ._base import _LusorBaseTool


class LusorSearchToolSchema(BaseModel):
    query: str = Field(..., description="Search keywords to run inside the mobile app.")
    app: Literal["tiktok", "instagram", "youtube"] = Field(
        ...,
        description="Mobile app to search ('tiktok', 'instagram', or 'youtube').",
    )
    limit: int | None = Field(
        default=None,
        ge=1,
        description="Maximum number of matching videos to watch.",
    )
    video_prompt: str | None = Field(
        default=None,
        description="Optional question to answer for each watched video.",
    )
    json_schema: dict[str, Any] | None = Field(
        default=None,
        description="Optional JSON Schema object for fields extracted from each watched video.",
    )
    max_seconds_per_video: int | None = Field(
        default=None,
        ge=1,
        le=600,
        description="Maximum seconds to watch each video (1 to 600).",
    )
    capture_captions: bool | None = Field(
        default=None,
        description="Expand full captions under each video where supported.",
    )
    fresh_launch: bool = Field(
        default=False,
        description="Stop and cold-launch the app before searching.",
    )
    read: Literal["hybrid", "screen"] | None = Field(
        default=None,
        description="Optional screen read mode ('hybrid' or 'screen').",
    )
    device: str | None = Field(
        default=None,
        description="Optional Lusor device ID.",
    )
    wait: bool = Field(
        default=True,
        description="Poll GET /v1/search/{id} until the search completes.",
    )


class LusorSearchTool(_LusorBaseTool):
    name: str = "lusor_search"
    description: str = (
        "Search videos inside TikTok, Instagram, or YouTube on a real phone via Lusor "
        "and return watched video captions, transcripts, metadata, and extracted answers."
    )
    args_schema: type[BaseModel] = LusorSearchToolSchema

    def _run(
        self,
        query: str,
        app: Literal["tiktok", "instagram", "youtube"],
        limit: int | None = None,
        video_prompt: str | None = None,
        json_schema: dict[str, Any] | None = None,
        max_seconds_per_video: int | None = None,
        capture_captions: bool | None = None,
        fresh_launch: bool = False,
        read: Literal["hybrid", "screen"] | None = None,
        device: str | None = None,
        wait: bool = True,
    ) -> str:
        clean_query = query.strip()
        if not clean_query:
            raise ValueError("query is required.")

        payload: dict[str, Any] = {"query": clean_query, "app": app}
        if limit is not None:
            payload["limit"] = limit
        if max_seconds_per_video is not None:
            payload["maxSecondsPerVideo"] = max_seconds_per_video
        if capture_captions is not None:
            payload["captureCaptions"] = capture_captions
        if fresh_launch:
            payload["freshLaunch"] = True
        if read:
            payload["read"] = read
        if device:
            payload["device"] = device.strip()

        clean_prompt = video_prompt.strip() if video_prompt else ""
        if clean_prompt or json_schema is not None:
            fmt: dict[str, Any] = {"type": "video"}
            if clean_prompt:
                fmt["prompt"] = clean_prompt
            if json_schema is not None:
                fmt["schema"] = json_schema
            payload["format"] = fmt

        with self._create_client() as client:
            result = client.search(
                payload,
                wait=wait,
                poll_interval_seconds=self.poll_interval_seconds,
                timeout_seconds=self.timeout_seconds,
            )
        return json.dumps(result, ensure_ascii=False)
