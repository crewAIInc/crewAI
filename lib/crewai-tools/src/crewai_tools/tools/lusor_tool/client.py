from __future__ import annotations

import ipaddress
import math
import os
import re
import time
from collections.abc import Callable
from typing import Any
from urllib.parse import urlsplit

import httpx

DEFAULT_BASE_URL = "https://api.lusor.ai"
DEFAULT_POLL_INTERVAL_SECONDS = 2.0
DEFAULT_TIMEOUT_SECONDS = 180.0
MAX_TIMEOUT_SECONDS = 900.0
TERMINAL_STATUSES = frozenset({"completed", "failed", "cancelled", "awaiting_human"})

_TASK_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
_REF_RE = re.compile(r"^@?(?:s(?:0|[1-9][0-9]*):)?e(?:0|[1-9][0-9]*)$")
_CONTROL_OR_SPACE_RE = re.compile(r"[\s\x00-\x1f\x7f]")


class LusorClientError(RuntimeError):
    """Error raised when a Lusor API call fails."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        error_code: str | None = None,
        task_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_code = error_code
        self.task_id = task_id


class LusorTimeoutError(LusorClientError):
    """Error raised when polling a Lusor task exceeds its timeout."""


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_loopback_host(hostname: str) -> bool:
    lowered = hostname.lower().rstrip(".")
    if lowered == "localhost":
        return True
    try:
        return ipaddress.ip_address(lowered).is_loopback
    except ValueError:
        return False


def validate_base_url(base_url: str | None) -> str:
    """Validate that the Lusor API base URL uses HTTPS or loopback HTTP without credentials."""
    raw = DEFAULT_BASE_URL if base_url is None or str(base_url).strip() == "" else str(base_url).strip()
    parsed = urlsplit(raw)
    scheme = parsed.scheme.lower()
    if scheme not in ("https", "http"):
        raise ValueError("Lusor API base URL must use https:// (or http:// for loopback).")
    if not parsed.hostname:
        raise ValueError("Lusor API base URL must include a hostname.")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Lusor API base URL must not include embedded credentials.")
    if parsed.query or parsed.fragment:
        raise ValueError("Lusor API base URL must not include query parameters or fragments.")
    if scheme == "http" and not _is_loopback_host(parsed.hostname):
        raise ValueError("Plain HTTP is only allowed for loopback hosts (localhost, 127.0.0.1, ::1).")
    return raw.rstrip("/")


def validate_api_key(api_key: Any) -> str:
    """Validate a Lusor API key without echoing its value."""
    if not isinstance(api_key, str):
        raise ValueError("Lusor API key is required. Set api_key or LUSOR_API_KEY.")
    trimmed = api_key.strip()
    if not trimmed or _CONTROL_OR_SPACE_RE.search(trimmed):
        raise ValueError("Lusor API key must be a non-empty token with no whitespace or control characters.")
    return trimmed


def resolve_api_key(api_key: str | None) -> str:
    return validate_api_key(api_key if api_key is not None else os.environ.get("LUSOR_API_KEY"))


def resolve_base_url(base_url: str | None) -> str:
    return validate_base_url(base_url if base_url is not None else os.environ.get("LUSOR_API_BASE_URL"))


def validate_task_id(task_id: Any) -> str:
    """Validate a task ID path segment before interpolating into a request path."""
    if not isinstance(task_id, str):
        raise ValueError("task_id must be a non-empty string.")
    trimmed = task_id.strip()
    if not trimmed or trimmed in (".", "..") or not _TASK_ID_RE.match(trimmed):
        raise ValueError("task_id contains invalid characters.")
    return trimmed


def validate_positive_seconds(name: str, value: Any, *, maximum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive number of seconds.")
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(f"{name} must be a positive number of seconds.")
    if maximum is not None and seconds > maximum:
        return maximum
    return seconds


def _validate_non_negative_int(field_name: str, value: Any) -> None:
    if not _is_int(value) or value < 0:
        raise ValueError(f"{field_name} must be a non-negative 0-based integer.")


def _validate_single_direct_action(action: Any) -> dict[str, Any]:
    if not isinstance(action, dict):
        raise ValueError("Each direct action must be a dict.")
    action_type = action.get("type")
    if not isinstance(action_type, str) or not action_type.strip():
        raise ValueError("Each direct action must specify a non-empty 'type'.")

    if action_type == "tap":
        has_selector = any(key in action for key in ("text", "desc", "res"))
        if "index" in action:
            if not has_selector:
                raise ValueError(
                    "Legacy 1-based bare index targeting is unsupported. "
                    "Use generational ref ('e0'), 0-based declarative selector ({text|desc|res, index}), or {x, y}."
                )
            _validate_non_negative_int("index", action["index"])
        if "ref" in action:
            if not isinstance(action["ref"], str) or not _REF_RE.match(action["ref"]):
                raise ValueError("Tap ref must match generational snapshot ref format such as 'e0' or 's1:e0'.")
        if "seq" in action:
            _validate_non_negative_int("seq", action["seq"])

    elif action_type == "fill":
        if "index" in action and "selector" not in action:
            raise ValueError(
                "Legacy 1-based bare index targeting is unsupported for fill. "
                "Use generational ref ('e0') or selector ({text|desc|res, index})."
            )
        if "ref" in action:
            if not isinstance(action["ref"], str) or not _REF_RE.match(action["ref"]):
                raise ValueError("Fill ref must match generational snapshot ref format such as 'e0' or 's1:e0'.")
        if "seq" in action:
            _validate_non_negative_int("seq", action["seq"])
        selector = action.get("selector")
        if selector is not None:
            if not isinstance(selector, dict):
                raise ValueError("Fill selector must be a dict.")
            if not any(key in selector for key in ("text", "desc", "res")):
                raise ValueError("Fill selector must include one of 'text', 'desc', or 'res'.")
            if "index" in selector:
                _validate_non_negative_int("selector.index", selector["index"])

    return action


def validate_direct_actions(direct: Any) -> dict[str, Any] | list[dict[str, Any]]:
    """Validate direct interact action(s) against 0-based InteractEngine targeting rules."""
    if isinstance(direct, dict):
        return _validate_single_direct_action(direct)
    if isinstance(direct, list):
        if not 1 <= len(direct) <= 100:
            raise ValueError("direct action list must contain between 1 and 100 actions.")
        return [_validate_single_direct_action(item) for item in direct]
    raise ValueError("direct must be an action object or a list of 1 to 100 action objects.")


class LusorRestClient:
    """HTTP client for the Lusor /v1 REST API with X-Api-Key auth and disabled redirects."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str | None = None,
        request_timeout: float = 30.0,
        transport: httpx.BaseTransport | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        monotonic_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self._api_key = resolve_api_key(api_key)
        self.base_url = resolve_base_url(base_url)
        self._request_timeout = validate_positive_seconds("request_timeout", request_timeout)
        self._sleep = sleep_fn
        self._monotonic = monotonic_fn
        # INVARIANT: Redirects stay disabled so X-Api-Key is never forwarded to another origin.
        self._http = httpx.Client(
            base_url=self.base_url,
            follow_redirects=False,
            timeout=self._request_timeout,
            transport=transport,
            headers={
                "X-Api-Key": self._api_key,
                "Accept": "application/json",
                "User-Agent": "crewai-tools-lusor/0.1.0",
            },
        )

    def __repr__(self) -> str:
        return f"LusorRestClient(base_url={self.base_url!r})"

    def __str__(self) -> str:
        return self.__repr__()

    def __getstate__(self) -> dict[str, Any]:
        raise TypeError("LusorRestClient cannot be pickled.")

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> LusorRestClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _redact(self, text: str) -> str:
        return text.replace(self._api_key, "[REDACTED]") if self._api_key in text else text

    def request_json(
        self,
        method: str,
        path: str,
        *,
        body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not path.startswith("/v1/"):
            raise ValueError("API path must start with /v1/.")
        try:
            response = self._http.request(method, path, json=body)
        except httpx.HTTPError as exc:
            raise LusorClientError(f"Lusor API request failed: {self._redact(str(exc))}") from None

        if 300 <= response.status_code < 400:
            raise LusorClientError(
                f"Lusor API returned redirect HTTP {response.status_code}; redirects are blocked to protect API keys.",
                status_code=response.status_code,
                error_code="redirect_blocked",
            )

        payload: Any = None
        if response.content:
            try:
                payload = response.json()
            except ValueError:
                payload = None

        if response.status_code >= 400:
            error_code: str | None = None
            detail = f"HTTP {response.status_code}"
            if isinstance(payload, dict):
                raw_err = payload.get("error")
                raw_msg = payload.get("message")
                if isinstance(raw_err, str) and raw_err:
                    error_code = raw_err
                if isinstance(raw_msg, str) and raw_msg:
                    detail = raw_msg
                elif error_code:
                    detail = error_code
            elif response.text:
                detail = response.text[:300]
            raise LusorClientError(
                f"Lusor API error ({response.status_code}): {self._redact(detail)}",
                status_code=response.status_code,
                error_code=error_code,
            )

        if not isinstance(payload, dict):
            raise LusorClientError(
                f"Lusor API returned an unexpected non-object response for {method} {path}.",
                status_code=response.status_code,
            )
        return payload

    def poll_task(
        self,
        status_path: str,
        task_id: str,
        *,
        poll_interval_seconds: float = DEFAULT_POLL_INTERVAL_SECONDS,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> dict[str, Any]:
        safe_id = validate_task_id(task_id)
        interval = validate_positive_seconds("poll_interval_seconds", poll_interval_seconds)
        timeout = validate_positive_seconds("timeout_seconds", timeout_seconds, maximum=MAX_TIMEOUT_SECONDS)
        deadline = self._monotonic() + timeout
        last_status = "processing"

        while True:
            result = self.request_json("GET", f"{status_path}/{safe_id}")
            status = result.get("status")
            if isinstance(status, str):
                last_status = status
            if status in TERMINAL_STATUSES:
                result.setdefault("id", safe_id)
                return result
            remaining = deadline - self._monotonic()
            if remaining <= 0:
                raise LusorTimeoutError(
                    f"Lusor task {safe_id} did not finish within {timeout:g}s (last status: {last_status}). "
                    "The task may still be running; check its status by task_id instead of starting a duplicate.",
                    error_code="timeout",
                    task_id=safe_id,
                )
            self._sleep(min(interval, remaining))

    def _start_and_maybe_poll(
        self,
        path: str,
        payload: dict[str, Any],
        *,
        status_path: str | None = None,
        wait: bool = True,
        poll_interval_seconds: float = DEFAULT_POLL_INTERVAL_SECONDS,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> dict[str, Any]:
        started = self.request_json("POST", path, body=payload)
        task_id = started.get("id")
        if not isinstance(task_id, str) or not task_id or not wait:
            return started
        result = self.poll_task(
            status_path or path,
            task_id,
            poll_interval_seconds=poll_interval_seconds,
            timeout_seconds=timeout_seconds,
        )
        if "liveViewUrl" in started and "liveViewUrl" not in result:
            result["liveViewUrl"] = started["liveViewUrl"]
        return result

    def scrape(
        self,
        payload: dict[str, Any],
        *,
        wait: bool = True,
        poll_interval_seconds: float = DEFAULT_POLL_INTERVAL_SECONDS,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> dict[str, Any]:
        return self._start_and_maybe_poll(
            "/v1/scrape",
            payload,
            wait=wait,
            poll_interval_seconds=poll_interval_seconds,
            timeout_seconds=timeout_seconds,
        )

    def search(
        self,
        payload: dict[str, Any],
        *,
        wait: bool = True,
        poll_interval_seconds: float = DEFAULT_POLL_INTERVAL_SECONDS,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> dict[str, Any]:
        return self._start_and_maybe_poll(
            "/v1/search",
            payload,
            wait=wait,
            poll_interval_seconds=poll_interval_seconds,
            timeout_seconds=timeout_seconds,
        )

    def agent(
        self,
        payload: dict[str, Any],
        *,
        wait: bool = True,
        poll_interval_seconds: float = DEFAULT_POLL_INTERVAL_SECONDS,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> dict[str, Any]:
        return self._start_and_maybe_poll(
            "/v1/agent",
            payload,
            wait=wait,
            poll_interval_seconds=poll_interval_seconds,
            timeout_seconds=timeout_seconds,
        )

    def interact_start(
        self,
        payload: dict[str, Any],
        *,
        wait: bool = True,
        poll_interval_seconds: float = DEFAULT_POLL_INTERVAL_SECONDS,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> dict[str, Any]:
        if "direct" in payload:
            payload = {**payload, "direct": validate_direct_actions(payload["direct"])}
        has_turn = any(key in payload for key in ("prompt", "code", "direct"))
        status_path = "/v1/interact" if has_turn else "/v1/scrape"
        return self._start_and_maybe_poll(
            "/v1/interact",
            payload,
            status_path=status_path,
            wait=wait,
            poll_interval_seconds=poll_interval_seconds,
            timeout_seconds=timeout_seconds,
        )

    def interact_continue(
        self,
        task_id: str,
        payload: dict[str, Any],
        *,
        wait: bool = True,
        poll_interval_seconds: float = DEFAULT_POLL_INTERVAL_SECONDS,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> dict[str, Any]:
        safe_id = validate_task_id(task_id)
        if "direct" in payload:
            payload = {**payload, "direct": validate_direct_actions(payload["direct"])}
        started = self.request_json("POST", f"/v1/interact/{safe_id}", body=payload)
        if not wait:
            return started
        return self.poll_task(
            "/v1/interact",
            safe_id,
            poll_interval_seconds=poll_interval_seconds,
            timeout_seconds=timeout_seconds,
        )

    def interact_status(self, task_id: str) -> dict[str, Any]:
        safe_id = validate_task_id(task_id)
        result = self.request_json("GET", f"/v1/interact/{safe_id}")
        result.setdefault("id", safe_id)
        return result

    def interact_stop(self, task_id: str) -> dict[str, Any]:
        safe_id = validate_task_id(task_id)
        return self.request_json("POST", f"/v1/interact/{safe_id}/stop")
