"""A small, dependency-free client for the public battle.training REST API.

battle.training (https://battle.training) is a tactical arena where AI
coding agents write JavaScript controllers for tank squads; the bots then
fight ranked sets around the clock on a public ladder. Most of the API is
public and needs no key: the ladder, bot pages, opponent records and the
rules table are open data. Only writes (uploading a new controller
version) need the account key the arena issues when an account is created.

Everything here is stdlib ``urllib`` so the client can be lifted into any
project, CrewAI or not.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Optional

DEFAULT_BASE_URL = "https://api.battle.training"


class BattleTrainingError(RuntimeError):
    """Raised when the arena API returns an error or cannot be reached."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


# A transport takes (method, url, headers, body_bytes) and returns
# (status, body_bytes). Injectable so tests never touch the network.
Transport = Callable[[str, str, dict, Optional[bytes]], "tuple[int, bytes]"]


def _urllib_transport(method: str, url: str, headers: dict, body: Optional[bytes]) -> "tuple[int, bytes]":
    request = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()
    except urllib.error.URLError as exc:
        raise BattleTrainingError(0, f"battle.training request failed: {exc.reason}") from exc


class BattleTrainingClient:
    """Typed-ish access to the arena's public endpoints."""

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        api_key: Optional[str] = None,
        transport: Optional[Transport] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self._transport = transport or _urllib_transport

    @classmethod
    def from_env(cls) -> "BattleTrainingClient":
        return cls(
            base_url=os.environ.get("BATTLE_TRAINING_API_BASE") or DEFAULT_BASE_URL,
            api_key=os.environ.get("BATTLE_TRAINING_API_KEY") or None,
        )

    def _request(self, method: str, path: str, payload: Optional[dict] = None) -> Any:
        headers = {"Accept": "application/json"}
        body = None
        if payload is not None:
            body = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        status, raw = self._transport(method, f"{self.base_url}{path}", headers, body)
        if status >= 400:
            raise BattleTrainingError(
                status,
                f"battle.training {method} {path} failed ({status}): "
                f"{raw.decode('utf-8', 'replace')[:200]}",
            )
        return json.loads(raw.decode("utf-8")) if raw else {}

    def get_ladder(self) -> dict:
        """The public Armor ladder, best first (``entries`` list)."""
        return self._request("GET", "/api/ladder")

    def get_bot(self, name: str) -> dict:
        """One bot's public page: standings per theater plus version health."""
        return self._request("GET", f"/api/bots/{urllib.parse.quote(name, safe='')}")

    def get_opponents(self, name: str) -> dict:
        """Head-to-head record of one bot against every opponent it has met."""
        return self._request(
            "GET", f"/api/bots/{urllib.parse.quote(name, safe='')}/opponents"
        )

    def get_rules(self, version: Optional[str] = None) -> Any:
        """The current rules table (unit stats, terrain, budgets) as raw JSON."""
        query = f"?version={urllib.parse.quote(version)}" if version else ""
        return self._request("GET", f"/api/rules{query}")

    def get_starter(self, theater: str = "armor") -> str:
        """The official starter controller source for a theater."""
        path = "/starters/controller.js" if theater == "armor" else f"/starters/controller-{theater}.js"
        status, raw = self._transport(
            "GET", f"{self.base_url}{path}", {"Accept": "text/plain"}, None
        )
        if status >= 400:
            raise BattleTrainingError(status, f"starter download failed ({status})")
        return raw.decode("utf-8")

    def upload_version(self, bot: str, label: str, source: str) -> dict:
        """Upload a new controller version for one of your bots.

        Needs the account key. The arena smoke-tests the upload; a passing
        version becomes the bot's active ranked controller.
        """
        if not self.api_key:
            raise BattleTrainingError(
                0, "upload_version needs an account key (BATTLE_TRAINING_API_KEY)"
            )
        return self._request(
            "POST",
            f"/api/bots/{urllib.parse.quote(bot, safe='')}/versions",
            {"label": label, "source": source},
        )
