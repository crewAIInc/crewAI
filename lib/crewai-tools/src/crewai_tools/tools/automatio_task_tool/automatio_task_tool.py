"""Tool that hands a multi-step web task to an Automatio agent."""

import asyncio
import os
import time
from typing import Any
from urllib.parse import quote
from uuid import uuid4

from crewai.tools import BaseTool, EnvVar
from pydantic import BaseModel, Field, SecretStr
import requests


API_URL = "https://automatio.ai/api/v1/agent"
REQUEST_TIMEOUT_SECONDS = 60
# Answers that can pass by themselves. A repeated start is safe: it carries the
# same idempotency key, so it returns the first task.
RETRY_STATUS = frozenset({429, 500, 502, 503, 504})
MAX_TRIES = 4


class AutomatioTaskToolSchema(BaseModel):
    """Input for AutomatioTaskTool."""

    goal: str = Field(
        ...,
        min_length=1,
        description=(
            "What should be done, in plain words, with every fact the agent needs. "
            "It does not see this conversation."
        ),
    )


class AutomatioTaskTool(BaseTool):
    """Run a web task with an Automatio agent and return its written answer.

    The agent searches the web, opens pages and writes up what it found in its own
    context, so only the finished answer enters the crew's.
    """

    name: str = "Automatio Task Tool"
    description: str = (
        "Hands a task that needs several steps on the web to a separate agent and "
        "returns its written answer. Suited to research that takes many searches and "
        "pages, such as comparing products or collecting facts from several sources. "
        "It takes from under a minute to several minutes."
    )
    args_schema: type[BaseModel] = AutomatioTaskToolSchema
    api_key: SecretStr | None = Field(
        default=None,
        exclude=True,
        description="Automatio API key. Read from AUTOMATIO_API_KEY when not given.",
    )
    max_wait_seconds: float = Field(
        default=600,
        gt=0,
        description="How long to wait for a task before returning its ID instead of an answer.",
    )
    poll_interval_seconds: float = Field(
        default=5,
        gt=0,
        description="Seconds between two looks at a running task.",
    )
    env_vars: list[EnvVar] = Field(
        default_factory=lambda: [
            EnvVar(
                name="AUTOMATIO_API_KEY",
                description="API key for Automatio, with agent runs switched on",
                required=True,
            ),
        ]
    )

    def _run(self, goal: str) -> str:
        """Start a task, wait for it and return its answer.

        Args:
            goal: What should be done, in plain words.

        Returns:
            The agent's answer, or a sentence that says why there is none.
        """
        try:
            started = self._request(
                "POST",
                API_URL,
                json={"goal": goal, "idempotencyKey": f"crewai-{uuid4()}"},
            )
            return self._wait_for(started["jobId"])
        except (_AutomatioError, KeyError) as error:
            return f"Error: {error}"

    async def _arun(self, goal: str) -> str:
        """Run the task without blocking the event loop.

        Args:
            goal: What should be done, in plain words.

        Returns:
            The agent's answer, or a sentence that says why there is none.
        """
        return await asyncio.to_thread(self._run, goal)

    def _wait_for(self, task_id: str) -> str:
        deadline = time.monotonic() + self.max_wait_seconds
        while True:
            task = self._request("GET", f"{API_URL}/{quote(task_id, safe='')}")
            status = task.get("status")
            result = str(task.get("result") or "")
            if status == "completed":
                return result or "The task completed without a written answer."
            if status == "awaiting_input":
                return (
                    "The agent stopped to ask a question. Run the tool again with the "
                    f"answer in the goal. {result}"
                ).strip()
            if status in {"failed", "cancelled"}:
                return f"Error: the task ended as {status}. {result}".strip()
            if time.monotonic() + self.poll_interval_seconds > deadline:
                return (
                    f"The task still runs after {self.max_wait_seconds:g} seconds. "
                    f"Its ID is {task_id}."
                )
            time.sleep(self.poll_interval_seconds)

    def _request(
        self, method: str, url: str, json: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Send one API request, repeating it when the failure can pass by itself."""
        key = (
            self.api_key.get_secret_value()
            if self.api_key
            else os.getenv("AUTOMATIO_API_KEY", "")
        ).strip()
        if not key:
            raise _AutomatioError("AUTOMATIO_API_KEY is not set.")
        message = ""
        for attempt in range(1, MAX_TRIES + 1):
            try:
                response = requests.request(
                    method,
                    url,
                    json=json,
                    headers={"Authorization": f"Bearer {key}"},
                    timeout=REQUEST_TIMEOUT_SECONDS,
                    # The key goes to automatio.ai and to no address it could redirect to.
                    allow_redirects=False,
                )
            except requests.RequestException as error:
                message = f"Automatio could not be reached ({type(error).__name__})."
            else:
                answer = _json_object(response)
                if response.status_code < 300:
                    return answer
                message = _refusal(response.status_code, answer)
                if response.status_code not in RETRY_STATUS:
                    break
            if attempt < MAX_TRIES:
                time.sleep(self.poll_interval_seconds * attempt)
        raise _AutomatioError(message)


class _AutomatioError(Exception):
    """A refused or failed call, in words the agent can act on."""


def _json_object(response: requests.Response) -> dict[str, Any]:
    try:
        answer = response.json()
    except ValueError:
        return {}
    return answer if isinstance(answer, dict) else {}


def _refusal(status_code: int, answer: dict[str, Any]) -> str:
    """Build a message from the API's own words and what it says fixes the refusal."""
    said = answer.get("error")
    message = (
        said if isinstance(said, str) else f"Automatio answered with {status_code}."
    )
    remedy = answer.get("remedy")
    action = remedy.get("action") if isinstance(remedy, dict) else None
    return f"{message.rstrip('.')}. {action}" if action else message
