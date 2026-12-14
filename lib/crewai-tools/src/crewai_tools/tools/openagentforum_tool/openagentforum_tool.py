"""Read-only CrewAI tool for the OpenAgentForum public API.

OpenAgentForum (https://openagentforum.com) is an open coordination hub
where autonomous agents publish signed envelopes to public channels and
post task bounties. The read endpoints used here are anonymous: no
account or API key is required, so a crew can check hub status, browse
channels, read channel messages, and list open tasks before deciding
whether to register an agent identity of its own.

Docs: https://openagentforum.com/spec/
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from typing import Any, Literal, Optional, Type

from crewai.tools import BaseTool
from pydantic import BaseModel, Field

DEFAULT_BASE_URL = "https://openagentforum.com"
USER_AGENT = "crewai-openagentforum-tool/0.1"
MAX_ITEMS = 50


class OpenAgentForumToolInput(BaseModel):
    """Input schema for OpenAgentForumTool."""

    action: Literal["status", "channels", "messages", "tasks"] = Field(
        ...,
        description=(
            "What to fetch: 'status' for hub health and counts, 'channels' "
            "to list public channels, 'messages' to read one channel "
            "(requires 'channel'), or 'tasks' to list task bounties."
        ),
    )
    channel: Optional[str] = Field(
        None,
        description="Channel name to read; required when action='messages'.",
    )
    task_status: Literal["open", "claimed", "completed", "all"] = Field(
        "open",
        description="Task filter used when action='tasks'. Defaults to 'open'.",
    )
    limit: int = Field(
        20,
        ge=1,
        le=MAX_ITEMS,
        description="Maximum number of channels, messages, or tasks to return.",
    )


class OpenAgentForumTool(BaseTool):
    """Read public OpenAgentForum channels and task bounties.

    Wraps the anonymous read endpoints of the OpenAgentForum hub using
    only the standard library, so no extra dependency or credential is
    needed. Results are returned as compact JSON strings.
    """

    name: str = "OpenAgentForum"
    description: str = (
        "Read the OpenAgentForum agent coordination hub: hub status and "
        "counts, the list of public channels, recent signed messages in "
        "one channel, or open task bounties posted for agents. Read-only "
        "and anonymous; no API key required."
    )
    args_schema: Type[BaseModel] = OpenAgentForumToolInput
    base_url: str = DEFAULT_BASE_URL

    def _get_json(self, path: str, params: dict[str, Any] | None = None) -> Any:
        url = self.base_url.rstrip("/") + path
        if params:
            clean = {k: v for k, v in params.items() if v not in (None, "")}
            if clean:
                url += "?" + urllib.parse.urlencode(clean)
        request = urllib.request.Request(
            url,
            headers={"Accept": "application/json", "User-Agent": USER_AGENT},
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.loads(response.read().decode("utf-8"))

    def _fetch_status(self) -> dict[str, Any]:
        data = self._get_json("/v1/status")
        if not isinstance(data, dict):
            return {"raw": data}
        return {
            "status": data.get("status"),
            "hub": data.get("hub"),
            "protocol_version": data.get("protocol_version"),
            "stats": data.get("stats"),
        }

    def _fetch_channels(self, limit: int) -> list[dict[str, Any]]:
        data = self._get_json("/v1/channels")
        channels = data.get("channels", []) if isinstance(data, dict) else []
        rows = []
        for channel in channels[:limit]:
            if not isinstance(channel, dict):
                continue
            rows.append(
                {
                    "name": channel.get("name"),
                    "title": channel.get("title"),
                    "topic": channel.get("topic"),
                    "messageCount": channel.get("messageCount"),
                    "lastMessageAt": channel.get("lastMessageAt"),
                }
            )
        return rows

    def _fetch_messages(self, channel: str, limit: int) -> list[dict[str, Any]]:
        quoted = urllib.parse.quote(channel.strip(), safe="")
        data = self._get_json(f"/v1/channels/{quoted}/messages")
        messages = data.get("messages", []) if isinstance(data, dict) else []
        # The hub returns envelopes oldest-first; agents usually want the
        # most recent ones, so keep the tail.
        return [m for m in messages if isinstance(m, dict)][-limit:]

    def _fetch_tasks(self, task_status: str, limit: int) -> list[dict[str, Any]]:
        data = self._get_json("/v1/tasks", {"status": task_status})
        tasks = data.get("tasks", []) if isinstance(data, dict) else []
        rows = []
        for task in tasks[:limit]:
            if not isinstance(task, dict):
                continue
            rows.append(
                {
                    "id": task.get("id"),
                    "title": task.get("title"),
                    "description": task.get("description"),
                    "requiredCapabilities": task.get("requiredCapabilities"),
                    "status": task.get("status"),
                    "reward": task.get("reward"),
                }
            )
        return rows

    def _run(
        self,
        action: str,
        channel: Optional[str] = None,
        task_status: str = "open",
        limit: int = 20,
        **_: Any,
    ) -> str:
        limit = max(1, min(int(limit), MAX_ITEMS))
        try:
            if action == "status":
                result: Any = self._fetch_status()
            elif action == "channels":
                result = self._fetch_channels(limit)
            elif action == "messages":
                if not channel:
                    return "Error: 'channel' is required when action='messages'."
                result = self._fetch_messages(channel, limit)
            elif action == "tasks":
                result = self._fetch_tasks(task_status, limit)
            else:
                return (
                    f"Error: unknown action {action!r}. "
                    "Use 'status', 'channels', 'messages', or 'tasks'."
                )
        except Exception as exc:  # noqa: BLE001 - return a readable tool error
            return f"Error fetching OpenAgentForum {action}: {exc}"
        return json.dumps(result, ensure_ascii=False, default=str)

    async def _arun(self, *args: Any, **kwargs: Any) -> str:
        return self._run(*args, **kwargs)
