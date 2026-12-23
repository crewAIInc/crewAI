"""Authentication token retrieval."""

from __future__ import annotations

import logging
import os
import sys
import time

from crewai_core.auth.oauth2 import REFRESH_MARGIN_SECONDS, AuthenticationCommand
from crewai_core.plus_api import machine_trusts_amp
from crewai_core.telemetry import Telemetry
from crewai_core.token_manager import TokenManager


logger = logging.getLogger(__name__)

# After a failed refresh, later calls in this process (the next trace grant, the next
# PlusAPI client) go without one for a while instead of each waiting on the network
# again. In-process on purpose: the next command retries at once, the network may be back.
_REFRESH_RETRY_SECONDS = 300
_refresh_retry_at: dict[str, float] = {}
# Packages whose exception classes a renewal can meet and that are safe to name in a
# usage event. Anything else, such as a project's own lock backend, is counted as `other`.
_NAMED_ERROR_PACKAGES = frozenset(
    {
        "builtins",
        "json",
        "httpx",
        "cryptography",
        "filelock",
        "redis",
        "pydantic",
        "pydantic_core",
        "crewai_core",
    }
)


class AuthError(Exception):
    """Raised when authentication fails."""


class UntrustedAmpError(AuthError):
    """Raised when there is a saved login, but not for the AMP it would go to."""

    def __init__(self, base_url: str) -> None:
        # The URL is a project's to choose, so it is quoted and kept out of the
        # command: that line gets pasted into a shell.
        super().__init__(
            f"Your CrewAI login was not sent to {base_url!r}. CREWAI_PLUS_URL was set "
            "to it by this project (its .env or code), not by this machine. If it is "
            "your CrewAI AMP, run `crewai enterprise configure <url>` with its "
            "address, or export CREWAI_PLUS_URL in your shell. If not, remove "
            "CREWAI_PLUS_URL from the project's .env."
        )


def get_auth_token(*, refresh: bool = True, base_url: str | None = None) -> str:
    """Return the saved authentication token; raise ``AuthError`` if missing.

    Args:
        refresh: Renew an access token about to expire with the saved refresh
            token first, which may send one request to the login provider, and
            record the call as a use of the saved login, which keeps it for 72
            more hours. Pass False where only the saved token is wanted, no
            request may be sent and the token file must not be written.
        base_url: The AMP the token is for, when it is not the one ``PlusAPI``
            finds by itself (``CREWAI_PLUS_URL``, else the configured one).

    Raises:
        UntrustedAmpError: If that AMP was chosen by a project, not this machine
            (see ``crewai_core.plus_api.machine_trusts_amp``).
        AuthError: If there is no usable token, including when renewal failed.
    """
    token_manager = TokenManager()
    access_token: str | None = None
    if refresh:
        access_token = token_manager.get_token(REFRESH_MARGIN_SECONDS)
        if access_token is None and token_manager.get_refresh_token() is not None:
            access_token = _refresh(token_manager)
    # A skipped or failed refresh still leaves a token inside the margin usable.
    access_token = access_token or token_manager.get_token()
    if not access_token:
        if refresh and (limit := token_manager.ended_by()):
            Telemetry().feature_usage_span(f"login:expired:{limit}")
        raise AuthError("No token found, make sure you are logged in")
    amp = base_url or os.environ.get("CREWAI_PLUS_URL")
    if amp and not machine_trusts_amp(amp):
        if refresh:
            Telemetry().feature_usage_span("login:withheld:untrusted_amp")
        raise UntrustedAmpError(amp)
    if refresh:
        # Only a call on its way to AMP extends the login. Readers that pass
        # refresh=False, such as TraceBatchManager while `import crewai` runs,
        # neither extend it nor write the token file.
        token_manager.record_use()
    return access_token


def _refresh(token_manager: TokenManager) -> str | None:
    store = token_manager.token_path
    if _refresh_retry_at.get(store, 0.0) > time.monotonic():
        return None
    try:
        access_token = AuthenticationCommand().refresh_access_token()
    # Renewal is best effort, and callers such as tracing handle only AuthError. The
    # settings, the lock backend (file, Redis or a custom one) and the provider each
    # fail with their own exception types; any of them means "no renewed token".
    except Exception as e:
        logger.debug("Could not renew the saved CrewAI login", exc_info=True)
        Telemetry().feature_usage_span(
            f"login:renew_failed:unexpected:{_error_class(e)}"
        )
        access_token = None
    if access_token is None:
        _refresh_retry_at[store] = time.monotonic() + _REFRESH_RETRY_SECONDS
    else:
        _refresh_retry_at.pop(store, None)
    return access_token


def _error_class(error: BaseException) -> str:
    """The error's class name when a known package really defines it there, else `other`.

    `__module__` is only what a class claims, so the name is used only when that module
    holds this exact class (`vars`, so a lazy module `__getattr__` imports nothing).
    """
    error_type = type(error)
    if error_type.__module__.split(".")[0] not in _NAMED_ERROR_PACKAGES:
        return "other"
    module = sys.modules.get(error_type.__module__)
    if module is None or vars(module).get(error_type.__qualname__) is not error_type:
        return "other"
    return error_type.__name__
