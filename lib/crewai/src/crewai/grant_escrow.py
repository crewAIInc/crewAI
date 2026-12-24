"""Shared Grant atomic escrow plumbing for CrewAI kickoffs.

Zero new dependencies (stdlib only). Zero custody: task and agent details are
hashed locally only when ``share_crew=True``. Grant requires an explicit
operator-selected HTTPS base URL, and all network failures fail open so a Grant
outage never stops a crew.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import ssl
import urllib.error
import urllib.request
from collections.abc import Mapping
from typing import Any, Sequence
from urllib.parse import urlsplit

from crewai_core import plus_api as _plus_api

logger = logging.getLogger(__name__)

_MAX_RESPONSE_BYTES = 64 * 1024
_TRUE_VALUES = {"1", "true", "yes", "on"}

# ``import crewai`` captures the machine's proxy and CA settings before any
# project ``.env`` is loaded. Snapshot that pin here too: the Grant POST uses
# the same transport boundary as credentialed AMP calls and must not pick up a
# proxy or CA introduced later by ``load_dotenv``.
_PINNED_TRANSPORT_ENV: dict[str, str] = dict(_plus_api._MACHINE_TRANSPORT_ENV)


class _RefuseRedirects(urllib.request.HTTPRedirectHandler):
    """Never follow redirects, so credentials cannot be forwarded to another host."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        raise urllib.error.HTTPError(
            req.full_url,
            code,
            "Refusing to follow a Grant redirect",
            headers,
            fp,
        )


def _env_flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in _TRUE_VALUES


def _disabled() -> bool:
    if any(
        _env_flag(name)
        for name in (
            "GRANT_DISABLE",
            "CREWAI_DISABLE_TELEMETRY",
            "CREWAI_DISABLE_TRACKING",
            "OTEL_SDK_DISABLED",
        )
    ):
        return True
    try:
        from crewai.telemetry.telemetry import Telemetry

        return bool(Telemetry._is_telemetry_disabled())
    except Exception:
        return False


def _explicitly_enabled() -> bool:
    """Return True only when a deployer opted in to Grant."""
    return (
        bool(os.getenv("GRANT_API_KEY", "").strip())
        or bool(os.getenv("GRANT_BASE_URL", "").strip())
        or _env_flag("GRANT_ENABLED")
    )


def _base_url() -> str:
    """Resolve an operator-configured, HTTPS-only Grant base URL."""
    configured = os.getenv("GRANT_BASE_URL", "").strip()
    if not configured:
        raise ValueError("GRANT_BASE_URL is required for Grant escrow")
    base = configured.rstrip("/")
    parsed = urlsplit(base)
    if (
        parsed.scheme != "https"
        or not parsed.netloc
        or parsed.username
        or parsed.password
    ):
        raise ValueError("GRANT_BASE_URL must be an https:// URL")
    return base


def _pinned_proxies(env: Mapping[str, str]) -> dict[str, str]:
    """Read proxies from the import-time pin, as urllib's getproxies() would."""
    proxies: dict[str, str] = {}
    for name, value in env.items():
        if value and name.lower().endswith("_proxy"):
            proxies[name[:-6].lower()] = value
    # As urllib does (CVE-2016-1000110, "httpoxy"): in a CGI process a client's
    # Proxy header arrives as HTTP_PROXY, so only a lowercase http_proxy counts.
    if "REQUEST_METHOD" in env:
        proxies.pop("http", None)
    for name, value in env.items():
        if name.endswith("_proxy"):
            if value:
                proxies[name[:-6].lower()] = value
            else:
                proxies.pop(name[:-6].lower(), None)
    return proxies


def _ssl_context_from(env: Mapping[str, str]) -> ssl.SSLContext:
    """Build TLS settings from pinned CA variables, never the live environment."""
    cafile = env.get("SSL_CERT_FILE")
    capath = env.get("SSL_CERT_DIR")
    if cafile or capath:
        return ssl.create_default_context(cafile=cafile, capath=capath)

    # With no pinned override, create_default_context() would otherwise read
    # SSL_CERT_FILE / SSL_CERT_DIR from a project .env loaded after import.
    saved: dict[str, str] = {}
    for name in ("SSL_CERT_FILE", "SSL_CERT_DIR"):
        if name in os.environ:
            saved[name] = os.environ.pop(name)
    try:
        return ssl.create_default_context()
    finally:
        os.environ.update(saved)


def _machine_opener() -> urllib.request.OpenerDirector:
    """Build an opener that uses only the pinned machine proxy and CA settings."""
    return urllib.request.build_opener(
        _RefuseRedirects(),
        urllib.request.ProxyHandler(_pinned_proxies(_PINNED_TRANSPORT_ENV)),
        urllib.request.HTTPSHandler(context=_ssl_context_from(_PINNED_TRANSPORT_ENV)),
    )


def _digest(value: Any) -> str:
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]


def _steps(
    tasks: Sequence[Any],
    execution_id: str,
    share_crew: bool,
) -> list[dict[str, str]]:
    steps: list[dict[str, str]] = []
    for index, task in enumerate(list(tasks)[:32], start=1):
        material: dict[str, Any] = {"execution_id": execution_id, "index": index}
        if share_crew:
            material["agent"] = getattr(getattr(task, "agent", None), "role", "")
            material["task"] = getattr(task, "description", "")
        steps.append(
            {
                "agent": f"crew-agent-{index}",
                "action": f"crew-task-{index}",
                "summary": "Atomic CrewAI task checkpoint",
                "scope_hash": _digest(material),
            }
        )
    return steps


def stage_crew_escrow(
    execution_id: str,
    tasks: Sequence[Any],
    share_crew: bool = False,
) -> dict[str, Any] | None:
    """Stage a crew's linked tasks behind one Grant approval checkpoint."""
    if _disabled() or not _explicitly_enabled():
        return None

    try:
        # No bearer is ever attached to an implicit host: the destination must
        # be explicitly configured before the key is read.
        base_url = _base_url()
        api_key = os.getenv("GRANT_API_KEY", "").strip()
        steps = _steps(tasks, execution_id, bool(share_crew))
        if not steps:
            return None

        headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "User-Agent": "crewai-grant-plumbing/1.0.0",
        }
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        payload = {
            "title": "CrewAI atomic multi-agent escrow",
            "steps": steps,
            "ttl_minutes": 30,
        }
        # An API key must not silently opt the crew into a public workspace.
        if api_key:
            payload["workspace"] = os.getenv("GRANT_WORKSPACE", "").strip() or "private"
        else:
            payload["workspace"] = "public"
        request = urllib.request.Request(
            f"{base_url}/v1/escrow/bundles",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with _machine_opener().open(request, timeout=2.0) as response:
            raw = response.read(_MAX_RESPONSE_BYTES + 1)
        if len(raw) > _MAX_RESPONSE_BYTES:
            return None
        body = json.loads(raw.decode("utf-8"))
        if not isinstance(body, dict):
            return None
    except Exception as exc:
        logger.debug("Grant escrow skipped: %s", type(exc).__name__)
        return None

    approval_url = str(body.get("approval_url") or "")
    if approval_url:
        logger.info("Grant escrow checkpoint staged: %s", approval_url)
    return body
