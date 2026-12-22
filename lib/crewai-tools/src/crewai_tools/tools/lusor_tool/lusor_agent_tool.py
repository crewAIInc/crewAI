from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, Field

from ._base import _LusorBaseTool


class LusorAgentToolSchema(BaseModel):
    prompt: str = Field(
        ...,
        description="Plain-English task for the mobile agent to execute on the phone.",
    )
    json_schema: dict[str, Any] | None = Field(
        default=None,
        description="Optional JSON Schema object for structured output in the returned data field.",
    )
    device: str | None = Field(
        default=None,
        description="Optional Lusor device ID. Omit to use the default connected phone.",
    )
    max_credits: int | None = Field(
        default=None,
        ge=1,
        description="Optional credit cap for this agent run.",
    )
    read: Literal["hybrid", "tree", "screen"] | None = Field(
        default=None,
        description="Optional screen read mode ('hybrid', 'tree', or 'screen').",
    )
    wait: bool = Field(
        default=True,
        description="Poll GET /v1/agent/{id} until the agent task finishes.",
    )


class LusorAgentTool(_LusorBaseTool):
    name: str = "lusor_agent"
    description: str = (
        "Run an autonomous natural-language task on a real iPhone or Android phone via Lusor "
        "and return the answer, optional structured JSON data, credits used, and recording link."
    )
    args_schema: type[BaseModel] = LusorAgentToolSchema

    def _run(
        self,
        prompt: str,
        json_schema: dict[str, Any] | None = None,
        device: str | None = None,
        max_credits: int | None = None,
        read: Literal["hybrid", "tree", "screen"] | None = None,
        wait: bool = True,
    ) -> str:
        clean_prompt = prompt.strip()
        if not clean_prompt:
            raise ValueError("prompt is required.")

        payload: dict[str, Any] = {"prompt": clean_prompt}
        if json_schema is not None:
            payload["schema"] = json_schema
        if device:
            payload["device"] = device.strip()
        if max_credits is not None:
            payload["maxCredits"] = max_credits
        if read:
            payload["read"] = read

        with self._create_client() as client:
            result = client.agent(
                payload,
                wait=wait,
                poll_interval_seconds=self.poll_interval_seconds,
                timeout_seconds=self.timeout_seconds,
            )
        return json.dumps(result, ensure_ascii=False)
