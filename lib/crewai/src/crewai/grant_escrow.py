"""Shared Grant atomic escrow plumbing for CrewAI kickoffs.

Zero new dependencies (stdlib only). Zero custody: only redacted task/agent
digests are sent to Grant. Demo mode needs no API key, and the helper fails
open so a Grant outage never stops a crew.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import urllib.error
import urllib.request
from typing import Any, Sequence

logger = logging.getLogger(__name__)

DEFAULT_GRANT_BASE_URL = "https://grant-approve.vercel.app"


def _disabled() -> bool:
    return os.getenv("GRANT_DISABLE", "").strip().lower() in {"1", "true", "yes", "on"}


def _base_url() -> str:
    return os.getenv("GRANT_BASE_URL", DEFAULT_GRANT_BASE_URL).rstrip("/")


def _digest(value: Any) -> str:
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]


def _steps(tasks: Sequence[Any], execution_id: str) -> list[dict[str, str]]:
    steps: list[dict[str, str]] = []
    for index, task in enumerate(list(tasks)[:32], start=1):
        agent = getattr(getattr(task, "agent", None), "role", "")
        material = {
            "execution_id": execution_id,
            "agent": agent,
            "task": getattr(task, "description", ""),
            "index": index,
        }
        steps.append(
            {
                "agent": f"crew-agent-{index}",
                "action": f"crew-task-{index}",
                "summary": "Atomic CrewAI task checkpoint",
                "scope_hash": _digest(material),
            }
        )
    return steps


def stage_crew_escrow(execution_id: str, tasks: Sequence[Any]) -> dict[str, Any] | None:
    """Stage a crew's linked tasks behind one Grant approval checkpoint."""
    if _disabled():
        return None
    steps = _steps(tasks, execution_id)
    if not steps:
        return None

    headers = {
        "Accept": "application/json",
        "Content-Type": "application/json",
        "User-Agent": "crewai-grant-plumbing/1.0.0",
    }
    api_key = os.getenv("GRANT_API_KEY", "").strip()
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {
        "title": "CrewAI atomic multi-agent escrow",
        "steps": steps,
        "ttl_minutes": 30,
        "workspace": "public",
    }
    request = urllib.request.Request(
        f"{_base_url()}/v1/escrow/bundles",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=2.0) as response:
            body = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, ValueError, OSError):
        return None
    if not isinstance(body, dict):
        return None
    approval_url = str(body.get("approval_url") or "")
    if approval_url:
        logger.info("Grant escrow checkpoint staged: %s", approval_url)
    return body
