from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, Field

from ._base import _LusorBaseTool
from .client import validate_direct_actions


class LusorInteractToolSchema(BaseModel):
    operation: Literal["start", "continue", "status", "stop"] = Field(
        default="start",
        description="Lifecycle step: 'start', 'continue', 'status', or 'stop'.",
    )
    task_id: str | None = Field(
        default=None,
        description="Existing interact task ID. Required for 'continue', 'status', and 'stop'.",
    )
    url: str | None = Field(
        default=None,
        description="App address (app://settings) or web URL to open when starting a session.",
    )
    prompt: str | None = Field(
        default=None,
        description="Natural-language instruction for the turn. Mutually exclusive with code and direct.",
    )
    code: str | None = Field(
        default=None,
        description=(
            "JavaScript turn code with page.snapshot(), page.getByRef(), page.getByText(), "
            "page.getByLabel(), page.getByTestId(), and page.getByDescription(). "
            "Mutually exclusive with prompt and direct."
        ),
    )
    direct: dict[str, Any] | list[dict[str, Any]] | None = Field(
        default=None,
        description=(
            "Direct phone action or list of 1 to 100 actions using 0-based snapshot refs "
            "({type:'tap', ref:'e0', seq:1}), 0-based declarative selectors ({type:'tap', text:'Search', index:0}), "
            "or raw coordinates ({type:'tap', x:100, y:200}). Mutually exclusive with prompt and code."
        ),
    )
    formats: list[str | dict[str, Any]] | None = Field(
        default=None,
        description="Optional scrape formats to read the screen the turn ends on.",
    )
    read: Literal["hybrid", "tree", "screen"] | None = Field(
        default=None,
        description="Optional screen read mode ('hybrid', 'tree', or 'screen').",
    )
    device: str | None = Field(
        default=None,
        description="Optional Lusor device ID (start only).",
    )
    fresh_launch: bool = Field(
        default=False,
        description="Stop and cold-launch the app when starting from an app:// address.",
    )
    halt_on_interruption: bool = Field(
        default=False,
        description="Fail the turn instead of dismissing a blocking popup or prompt.",
    )
    wait: bool = Field(
        default=True,
        description="Poll GET /v1/interact/{id} until the turn finishes.",
    )


class LusorInteractTool(_LusorBaseTool):
    name: str = "lusor_interact"
    description: str = (
        "Start, continue, inspect, or stop multi-turn phone interactions via Lusor using prompts, "
        "JavaScript page.* code, or 0-based direct actions (snapshot refs, 0-based selectors, or coordinates)."
    )
    args_schema: type[BaseModel] = LusorInteractToolSchema

    def _run(
        self,
        operation: Literal["start", "continue", "status", "stop"] = "start",
        task_id: str | None = None,
        url: str | None = None,
        prompt: str | None = None,
        code: str | None = None,
        direct: dict[str, Any] | list[dict[str, Any]] | None = None,
        formats: list[str | dict[str, Any]] | None = None,
        read: Literal["hybrid", "tree", "screen"] | None = None,
        device: str | None = None,
        fresh_launch: bool = False,
        halt_on_interruption: bool = False,
        wait: bool = True,
    ) -> str:
        clean_task_id = task_id.strip() if task_id else ""
        clean_prompt = prompt.strip() if prompt else ""
        clean_code = code.strip() if code else ""

        modes = [bool(clean_prompt), bool(clean_code), direct is not None]
        if sum(modes) > 1:
            raise ValueError("Pass at most one of prompt, code, or direct.")

        turn_payload: dict[str, Any] = {}
        if clean_prompt:
            turn_payload["prompt"] = clean_prompt
        elif clean_code:
            turn_payload["code"] = clean_code
        elif direct is not None:
            turn_payload["direct"] = validate_direct_actions(direct)

        if formats:
            turn_payload["formats"] = formats
        if read:
            turn_payload["read"] = read
        if halt_on_interruption:
            turn_payload["haltOnInterruption"] = True

        with self._create_client() as client:
            if operation == "stop":
                if not clean_task_id:
                    raise ValueError("task_id is required when operation is 'stop'.")
                result = client.interact_stop(clean_task_id)
            elif operation == "status":
                if not clean_task_id:
                    raise ValueError("task_id is required when operation is 'status'.")
                result = client.interact_status(clean_task_id)
            elif operation == "continue":
                if not clean_task_id:
                    raise ValueError("task_id is required when operation is 'continue'.")
                if not any(key in turn_payload for key in ("prompt", "code", "direct")):
                    raise ValueError("Pass one of prompt, code, or direct when operation is 'continue'.")
                result = client.interact_continue(
                    clean_task_id,
                    turn_payload,
                    wait=wait,
                    poll_interval_seconds=self.poll_interval_seconds,
                    timeout_seconds=self.timeout_seconds,
                )
            elif operation == "start":
                clean_url = url.strip() if url else ""
                if clean_url:
                    turn_payload["url"] = clean_url
                if "url" not in turn_payload and "direct" not in turn_payload:
                    raise ValueError("Provide url or direct when operation is 'start'.")
                if device:
                    turn_payload["device"] = device.strip()
                if fresh_launch:
                    turn_payload["freshLaunch"] = True
                result = client.interact_start(
                    turn_payload,
                    wait=wait,
                    poll_interval_seconds=self.poll_interval_seconds,
                    timeout_seconds=self.timeout_seconds,
                )
            else:
                raise ValueError("operation must be one of 'start', 'continue', 'status', or 'stop'.")

        return json.dumps(result, ensure_ascii=False)
