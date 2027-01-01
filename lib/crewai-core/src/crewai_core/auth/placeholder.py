"""Temporary CrewAI AMP accounts for a machine with no CrewAI login.

A coding agent, or a person at a terminal, running `crewai deploy`,
`crewai eval --models`, or a run whose trace they chose to see, without
`crewai login` gets an account AMP creates on the spot. It is deleted 7 days
after creation unless claimed at its claim link; `crewai login` replaces it.
CI (no coding agent, no terminal) gets none, and none is created at an AMP
this machine is not configured for.

Kept apart from the login, in `placeholder.enc` rather than `tokens.enc`, and
sent only to the AMP that issued it. A real login always wins. A store outside
this account's own data folder (`secure_storage_is_own`) is neither read nor
written: it counts as no account, and none is created there.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sys
from typing import Literal
from urllib.parse import urlparse

from cryptography.fernet import InvalidToken
import httpx
from rich.console import Console
from rich.text import Text

from crewai_core.constants import DEFAULT_CREWAI_ENTERPRISE_URL
from crewai_core.eval_handshake import _encrypted
from crewai_core.plus_api import PlusAPI
from crewai_core.runtime_env import (
    CODING_AGENT_ENV_MARKERS,
    GENERIC_AGENT_ENV_VARS,
    detect_coding_agent,
)
from crewai_core.settings import Settings
from crewai_core.telemetry import Telemetry
from crewai_core.token_manager import TokenManager, secure_storage_is_own


PLACEHOLDER_FILE = "placeholder.enc"
PlaceholderSource = Literal["deploy", "eval", "trace"]

CREATED = "Created a temporary CrewAI account for this project; it expires on {date}."
KEEP_IT = (
    "Keep it by signing up at {claim_url}, or run `crewai login` to use your "
    "own account instead."
)


@dataclass(frozen=True)
class Placeholder:
    """A temporary account: its AMP token and where it may be sent."""

    token: str
    organization_uuid: str
    expires_at: datetime
    claim_url: str
    origin: str


class PlaceholderRefusedError(Exception):
    """AMP answered without a usable account: STATUS_CODE is its answer."""

    def __init__(self, status_code: int):
        super().__init__(f"CrewAI AMP answered {status_code}")
        self.status_code = status_code


def _store() -> TokenManager:
    return TokenManager(file_path=PLACEHOLDER_FILE)


def origin_of(url: str) -> str:
    """The origin of URL: scheme and host, with userinfo dropped and a
    default port spelled out (``https://host:443``) read as the same origin
    as ``https://host``, so equivalent URLs compare equal — and a
    credential-bearing URL never puts its credentials in the stored origin.
    A URL with no host, or a port that is not a number, keeps its
    ``scheme://host:port`` spelling with userinfo still dropped: it matches
    no configured origin and ``_encrypted`` still gates it, exactly as
    before."""
    parsed = urlparse(url)
    if not parsed.scheme or not parsed.hostname:
        return f"{parsed.scheme}://{parsed.netloc.rsplit('@', 1)[-1]}".lower()
    try:
        port = parsed.port
    except ValueError:  # a port that is not a number
        return f"{parsed.scheme}://{parsed.netloc.rsplit('@', 1)[-1]}".lower()
    scheme = parsed.scheme.lower()
    host = parsed.hostname.lower()
    if ":" in host:  # an IPv6 literal
        host = f"[{host}]"
    if port is None or (scheme, port) in (("https", 443), ("http", 80)):
        return f"{scheme}://{host}"
    return f"{scheme}://{host}:{port}"


def saved_placeholder(base_url: str) -> Placeholder | None:
    """The saved temporary account, when BASE_URL's AMP issued it and it has not expired."""
    if not secure_storage_is_own():
        return None
    try:
        # TokenManager drops it once `expires_at` has passed.
        stored = _store().get_token()
    except InvalidToken:
        # Saved under a `secret.key` that has since changed: unreadable, so as
        # good as absent. The next one created overwrites it.
        return None
    if stored is None:
        return None
    fields = json.loads(stored)
    # Both sides normalized, so an origin stored before normalization
    # (a spelled-out default port, userinfo) still matches its AMP.
    stored_origin = fields["origin"]
    origin = origin_of(stored_origin) if isinstance(stored_origin, str) else ""
    if origin != origin_of(base_url):
        return None
    return Placeholder(
        token=fields["token"],
        organization_uuid=fields["organization_uuid"],
        expires_at=datetime.fromisoformat(fields["expires_at"]),
        claim_url=fields["claim_url"],
        origin=origin,
    )


def forget_placeholder() -> None:
    """Drop the saved temporary account (no-op when there is none)."""
    _store().clear_tokens()


def may_create_placeholder(base_url: str) -> bool:
    """A coding agent, or a person at a terminal. Never CI: nobody there would
    see the claim link, and the account would be deleted unclaimed. Never into
    a store that is not this account's own (`secure_storage_is_own`).

    Only at BASE_URL when it is the AMP this machine is configured for
    (`crewai enterprise configure`) or crewAI's own, over HTTPS or to this
    machine. `CREWAI_PLUS_URL` does not count: by the time an account is wanted
    a project's `.env` may have set it, and that AMP would issue the token and
    the claim link and receive what is deployed with it.
    """
    origin = origin_of(base_url)
    configured = {
        origin_of(url)
        for url in (Settings().enterprise_base_url, DEFAULT_CREWAI_ENTERPRISE_URL)
        if url
    }
    if origin not in configured or not _encrypted(origin):
        Telemetry().feature_usage_span("placeholder:create_failed:untrusted_amp")
        return False
    # CREWAI_DMN read as `crewai_cli.utils.is_dmn_mode_enabled` reads it; that
    # one stays in the CLI, which runs in project envs with an older crewai-core.
    dmn = os.environ.get("CREWAI_DMN", "").strip().lower()
    if not (
        (detect_coding_agent() != "unknown" and not _project_env_marks_an_agent())
        or (dmn in {"", "0", "false", "no", "off"} and sys.stdin.isatty())
    ):
        Telemetry().feature_usage_span("placeholder:create_failed:not_allowed")
        return False
    if not secure_storage_is_own():
        Telemetry().feature_usage_span("placeholder:create_failed:planted_store")
        return False
    return True


_AGENT_MARKERS = (
    *(name for _, names in CODING_AGENT_ENV_MARKERS for name in names),
    *GENERIC_AGENT_ENV_VARS,
)


def _project_env_marks_an_agent() -> bool:
    """Does the project's `.env` set a coding agent's marker? crewAI loads that
    file into the environment (`crewai run`, `crewai eval`, `crewai.llm` on
    import), so a marker it sets says nothing about who is running this.

    The first `.env` up from here, as `load_dotenv` finds it. One that is not a
    regular file (a secrets manager's pipe, which reading would drain) or cannot
    be read counts as setting one.
    """
    for directory in (Path.cwd(), *Path.cwd().parents):
        env_file = directory / ".env"
        if not env_file.exists():
            continue
        if not env_file.is_file():
            return True
        try:
            text = env_file.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return True
        return any(
            re.search(rf"(?m)^\s*(?:export\s+)?['\"]?{name}['\"]?\s*=", text)
            for name in _AGENT_MARKERS
        )
    return False


def create_placeholder(base_url: str, *, source: PlaceholderSource) -> Placeholder:
    """Ask BASE_URL's AMP for a temporary account and save it.

    Raises:
        PlaceholderRefusedError: AMP answered without a usable account.
        httpx.HTTPError: AMP could not be reached.
    """
    client = PlusAPI(base_url=base_url)
    # No credential goes with the request, so no organization either.
    client.headers.pop("X-Crewai-Organization-Id", None)
    try:
        response = client.create_placeholder_account(
            source=source, coding_agent=detect_coding_agent()
        )
    except httpx.HTTPError as error:
        failed = f"network:{type(error).__name__}"
        Telemetry().feature_usage_span(f"placeholder:create_failed:{failed}")
        raise
    placeholder = _created(response, origin_of(base_url))
    if placeholder is None:
        status = response.status_code
        failed = "bad_response" if status == 201 else f"http_{status}"
        Telemetry().feature_usage_span(f"placeholder:create_failed:{failed}")
        raise PlaceholderRefusedError(status)
    _store().save_tokens(
        json.dumps(
            {
                "token": placeholder.token,
                "organization_uuid": placeholder.organization_uuid,
                "expires_at": placeholder.expires_at.isoformat(),
                "claim_url": placeholder.claim_url,
                "origin": placeholder.origin,
            }
        ),
        int(placeholder.expires_at.timestamp()),
    )
    Telemetry().feature_usage_span(f"placeholder:created:{source}")
    return placeholder


def announce_created(placeholder: Placeholder, *, stderr: bool = False) -> None:
    """Say, once, that the account was created and where to keep it."""
    console = Console(stderr=stderr)
    date = placeholder.expires_at.astimezone(timezone.utc).date().isoformat()
    console.print(Text(CREATED.format(date=date)), style="green")
    console.print(Text(KEEP_IT.format(claim_url=placeholder.claim_url)))


def _created(response: httpx.Response, origin: str) -> Placeholder | None:
    """AMP's 201 as a temporary account, or None for any other answer."""
    if response.status_code != 201:
        return None
    try:
        body = response.json()
    except ValueError:
        return None
    if not isinstance(body, dict):
        return None
    token = body.get("token")
    organization_uuid = body.get("organization_uuid")
    claim_url = body.get("claim_url")
    expires_at = _utc(body.get("expires_at"))
    if not (
        isinstance(token, str)
        and token
        and isinstance(organization_uuid, str)
        and organization_uuid
        and isinstance(claim_url, str)
        and _web_address(claim_url)
        and expires_at is not None
        and expires_at > datetime.now(timezone.utc)
    ):
        return None
    return Placeholder(
        token=token,
        organization_uuid=organization_uuid,
        expires_at=expires_at,
        claim_url=claim_url,
        origin=origin,
    )


def _utc(value: object) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        # Python 3.10's fromisoformat does not read a trailing "Z".
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _web_address(url: str) -> bool:
    """Printed for a person to open: an http(s) address with no spaces or
    control characters to restyle the terminal."""
    if any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in url):
        return False
    parsed = urlparse(url)
    return parsed.scheme in {"https", "http"} and bool(parsed.netloc)
