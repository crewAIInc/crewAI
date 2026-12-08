"""Canonical Paymos HMAC-SHA256 request signing, URL validation, webhook verification, and secret redaction."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import re
import time
from collections.abc import Iterable, Mapping, Sequence
from typing import Any
from urllib.parse import quote, urlparse

DEFAULT_BASE_URL = "https://api.paymos.io"
VERSION = "1.0.0"
DEFAULT_USER_AGENT = f"paymos-crewai/{VERSION}"

REDACTED = "[REDACTED]"

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:sk|rk)_(?:test|live)_[A-Za-z0-9_-]+"),
    re.compile(r"\bwhsec_[A-Za-z0-9_-]+"),
    re.compile(r"HMAC-SHA256\s+[^\s,;\"']+", re.IGNORECASE),
    re.compile(r"Bearer\s+[A-Za-z0-9._~+/-]+=*", re.IGNORECASE),
)

_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")


class PaymosError(Exception):
    """Base exception for Paymos CrewAI tool errors."""


class PaymosConfigurationError(PaymosError, ValueError):
    """Raised when credentials, base URL, timeout, or key scope configuration is invalid."""


class PaymosApiError(PaymosError):
    """Raised when the Paymos Merchant API returns a non-2xx HTTP response."""

    def __init__(
        self,
        status: int,
        body: str,
        headers: Mapping[str, str] | None = None,
        *,
        secrets: Iterable[str] | None = None,
    ) -> None:
        secrets_tuple = tuple(secrets) if secrets is not None else ()
        self.status = status
        self.headers = {
            sanitize_error_message(str(k).lower(), secrets_tuple): sanitize_error_message(str(v), secrets_tuple)
            for k, v in (headers or {}).items()
        }
        raw_problem = _parse_problem_details(body, status=status)
        self.problem: dict[str, Any] | None = (
            _sanitize_value(raw_problem, secrets_tuple) if raw_problem is not None else None
        )
        self.code: str = sanitize_error_message(str((self.problem or {}).get("code") or ""), secrets_tuple)
        raw_field = (self.problem or {}).get("field")
        self.field: str | None = (
            sanitize_error_message(str(raw_field), secrets_tuple) if raw_field is not None else None
        )
        self.detail: str = sanitize_error_message(str((self.problem or {}).get("detail") or ""), secrets_tuple)
        raw_errors = (self.problem or {}).get("errors")
        self.errors: list[dict[str, Any]] = (
            [_sanitize_value(dict(item), secrets_tuple) for item in raw_errors if isinstance(item, dict)]
            if isinstance(raw_errors, list)
            else []
        )
        raw_summary = (
            self.detail
            or self.code
            or sanitize_error_message(str((self.problem or {}).get("title") or ""), secrets_tuple)
            or body
            or "empty response"
        )
        safe_summary = sanitize_error_message(raw_summary, secrets_tuple)
        if len(safe_summary) > 500:
            safe_summary = safe_summary[:497] + "..."
        message = f"Paymos API {status}"
        if self.code:
            message += f" ({self.code})"
        message += f": {safe_summary}"
        super().__init__(message)


class SignatureMismatchError(PaymosError):
    """Raised when a Paymos webhook signature header is missing, malformed, or does not match."""


class TimestampSkewError(PaymosError):
    """Raised when a Paymos webhook timestamp falls outside the configured tolerance window."""


def _parse_problem_details(raw_body: str, *, status: int) -> dict[str, Any] | None:
    if not isinstance(raw_body, str) or not raw_body.strip():
        return None
    try:
        parsed = json.loads(raw_body)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None
    parsed_status = parsed.get("status")
    if (
        isinstance(parsed.get("type"), str)
        and isinstance(parsed.get("title"), str)
        and isinstance(parsed_status, int)
        and not isinstance(parsed_status, bool)
        and parsed_status == status
        and isinstance(parsed.get("detail"), str)
        and isinstance(parsed.get("code"), str)
    ):
        return parsed
    return None


def _sanitize_value(value: Any, secrets: Iterable[str] | None) -> Any:
    """Recursively sanitize strings inside nested mappings and sequences."""
    if isinstance(value, str):
        return sanitize_error_message(value, secrets)
    if isinstance(value, list):
        return [_sanitize_value(item, secrets) for item in value]
    if isinstance(value, tuple):
        return tuple(_sanitize_value(item, secrets) for item in value)
    if isinstance(value, dict):
        return {
            sanitize_error_message(str(k), secrets): _sanitize_value(v, secrets)
            for k, v in value.items()
        }
    return value


def sanitize_error_message(message: str, secrets: Iterable[str] | None = None) -> str:
    """Redact explicit secret values and common Paymos/HTTP credential patterns from text."""
    sanitized = str(message)
    if secrets is not None:
        unique_secrets = sorted(
            {secret for secret in secrets if isinstance(secret, str) and secret},
            key=len,
            reverse=True,
        )
        for secret in unique_secrets:
            sanitized = sanitized.replace(secret, REDACTED)

    for pattern in _SECRET_PATTERNS:
        sanitized = pattern.sub(REDACTED, sanitized)

    return sanitized


def validate_base_url(value: str, *, allow_insecure_http: bool = False) -> str:
    """Validate and normalize a Paymos API base URL.

    Enforces HTTPS unless ``allow_insecure_http=True``. Always rejects control characters,
    CRLF sequences, embedded whitespace, userinfo/credentials, path prefixes, path params,
    query strings, fragments, invalid or zero ports, trailing empty colons, and non-HTTP(S)
    schemes.
    """
    if not isinstance(value, str):
        raise PaymosConfigurationError("base_url must be a non-empty URL string.")
    if _CONTROL_CHAR_RE.search(value):
        raise PaymosConfigurationError("base_url must not contain control or CR/LF characters.")

    candidate = value.strip()
    if not candidate:
        raise PaymosConfigurationError("base_url must be a non-empty URL string.")
    if any(ch.isspace() for ch in candidate):
        raise PaymosConfigurationError("base_url must not contain whitespace.")

    parsed = urlparse(candidate)
    scheme = (parsed.scheme or "").lower()
    if scheme not in {"https", "http"}:
        raise PaymosConfigurationError("base_url must use the HTTPS scheme.")
    if scheme == "http" and not allow_insecure_http:
        raise PaymosConfigurationError(
            "base_url must use HTTPS (pass allow_insecure_http=True only for local testing)."
        )
    if not parsed.hostname:
        raise PaymosConfigurationError("base_url must include a valid hostname.")
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise PaymosConfigurationError("base_url must not contain userinfo or embedded credentials.")
    if parsed.netloc.endswith(":"):
        raise PaymosConfigurationError("base_url must not end with an empty port ':'.")
    if parsed.params or ";" in candidate:
        raise PaymosConfigurationError("base_url must not contain URL path parameters.")
    if parsed.path not in {"", "/"}:
        raise PaymosConfigurationError("base_url must not contain a path prefix.")
    if parsed.query or parsed.fragment or "?" in candidate or "#" in candidate:
        raise PaymosConfigurationError("base_url must not contain query parameters or fragments.")
    try:
        port = parsed.port
    except ValueError as exc:
        raise PaymosConfigurationError("base_url contains an invalid port.") from exc
    if port is not None and not (1 <= port <= 65535):
        raise PaymosConfigurationError("base_url port must be between 1 and 65535.")

    return candidate.rstrip("/")


def validate_credential_value(
    value: str,
    field_name: str,
    *,
    forbid_colon: bool = False,
    ascii_no_whitespace: bool = False,
) -> str:
    """Validate an API key or secret has no control characters or header-encoding hazards."""
    if not isinstance(value, str):
        raise PaymosConfigurationError(f"{field_name} must be a non-empty string.")
    if _CONTROL_CHAR_RE.search(value):
        raise PaymosConfigurationError(f"{field_name} must not contain control or CR/LF characters.")
    if ascii_no_whitespace:
        if any(ch.isspace() for ch in value):
            raise PaymosConfigurationError(f"{field_name} must not contain whitespace.")
        if not value.isascii():
            raise PaymosConfigurationError(f"{field_name} must contain only ASCII characters.")
    cleaned = value.strip()
    if not cleaned:
        raise PaymosConfigurationError(f"{field_name} is required and cannot be empty.")
    if forbid_colon and ":" in cleaned:
        raise PaymosConfigurationError(f"{field_name} must not contain ':'.")
    return cleaned


def sha256_hex(body: str | bytes = "") -> str:
    """Return lowercase hex SHA-256 of body bytes, or empty string when body is empty.

    Paymos canonical signing uses an empty string (never ``sha256("")``) for body-less requests.
    """
    if isinstance(body, str):
        if body == "":
            return ""
        raw = body.encode("utf-8")
    else:
        if len(body) == 0:
            return ""
        raw = body
    return hashlib.sha256(raw).hexdigest()


def string_to_sign(
    timestamp: str | int,
    method: str,
    path: str,
    query: str = "",
    body: str | bytes = "",
) -> str:
    """Build the canonical Paymos HMAC-SHA256 signing string."""
    return f"{timestamp}\n{method.upper()}\n{path}\n{query}\n{sha256_hex(body)}"


def sign(secret: str, value: str) -> str:
    """Compute base64-encoded HMAC-SHA256 digest over ``value`` using ``secret``."""
    digest = hmac.new(secret.encode("utf-8"), value.encode("utf-8"), hashlib.sha256).digest()
    return base64.b64encode(digest).decode("ascii")


def authorization_header(
    api_key: str,
    api_secret: str,
    timestamp: str | int,
    method: str,
    path: str,
    query: str = "",
    body: str | bytes = "",
) -> str:
    """Format the canonical Paymos ``Authorization`` header: ``HMAC-SHA256 {api_key}:{signature}``."""
    signature = sign(api_secret, string_to_sign(timestamp, method, path, query, body))
    return f"HMAC-SHA256 {api_key}:{signature}"


def build_signed_headers(
    *,
    api_key: str,
    api_secret: str,
    timestamp: str | int,
    method: str,
    path: str,
    query: str = "",
    body: str | bytes = "",
    user_agent: str = DEFAULT_USER_AGENT,
) -> dict[str, str]:
    """Build canonical signed HTTP headers for a Paymos Merchant API request.

    Uses Paymos's production wire headers:
    - ``Authorization: HMAC-SHA256 {api_key}:{signature}``
    - ``X-Request-Timestamp: {unix_seconds}``
    """
    ts = str(timestamp)
    headers: dict[str, str] = {
        "Authorization": authorization_header(api_key, api_secret, ts, method, path, query, body),
        "X-Request-Timestamp": ts,
        "Accept": "application/json",
        "User-Agent": user_agent,
    }
    has_body = len(body) > 0
    if has_body:
        headers["Content-Type"] = "application/json"
    return headers


def encode_path_segment(value: str) -> str:
    """RFC 3986 percent-encode a single URL path segment, rejecting dot-segments and control chars."""
    raw = str(value)
    if _CONTROL_CHAR_RE.search(raw):
        raise PaymosConfigurationError("Path segment must not contain control characters.")
    if raw in {".", ".."}:
        raise PaymosConfigurationError("Path segment must not be '.' or '..'.")
    return quote(raw, safe="-._~")


def build_query(filters: Mapping[str, object] | None) -> str:
    """Build a canonical RFC 3986 query string with sorted keys and sorted repeated values.

    Includes the leading ``?`` when non-empty to match Paymos canonical request signing.
    """
    if not filters:
        return ""
    parts: list[str] = []
    for key in sorted(filters):
        raw = filters[key]
        if raw is None:
            continue
        if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes, bytearray)):
            values = sorted(raw, key=str)
            if not values:
                raise ValueError(f"Paymos list filter cannot be empty: {key}")
        else:
            values = [raw]
        for value in values:
            if isinstance(value, bool) or not isinstance(value, (str, int)) or str(value) == "":
                raise ValueError(f"Invalid Paymos list filter: {key}")
            parts.append(f"{quote(str(key), safe='-._~')}={quote(str(value), safe='-._~')}")
    return "?" + "&".join(parts) if parts else ""


class WebhookVerifier:
    """Verify Paymos webhook signatures (``t={unix},v1={hex}``) and construct validated event dicts."""

    def __init__(self, secret: str, tolerance_seconds: int = 300) -> None:
        if not isinstance(secret, str) or not secret.strip():
            raise ValueError("Webhook secret must be a non-empty string.")
        if isinstance(tolerance_seconds, bool) or not isinstance(tolerance_seconds, int) or tolerance_seconds < 0:
            raise ValueError("Webhook tolerance must be a non-negative integer.")
        self.secret = secret
        self.tolerance_seconds = tolerance_seconds

    def __repr__(self) -> str:
        return f"WebhookVerifier(secret={REDACTED!r}, tolerance_seconds={self.tolerance_seconds!r})"

    def verify(self, signature_header: str, raw_body: str | bytes, now: int | None = None) -> bool:
        try:
            self.assert_valid(signature_header, raw_body, now)
            return True
        except (SignatureMismatchError, TimestampSkewError, TypeError, ValueError):
            return False

    def assert_valid(self, signature_header: str, raw_body: str | bytes, now: int | None = None) -> None:
        if not isinstance(raw_body, (str, bytes)):
            raise TypeError("raw_body must be str or bytes.")
        timestamp, signatures = self._parse_header(signature_header)
        current = int(time.time()) if now is None else int(now)
        if abs(current - timestamp) > self.tolerance_seconds:
            raise TimestampSkewError("Webhook timestamp is outside the allowed tolerance.")
        body = raw_body if isinstance(raw_body, bytes) else raw_body.encode("utf-8")
        expected = hmac.new(
            self.secret.encode("utf-8"),
            str(timestamp).encode("ascii") + b"." + body,
            hashlib.sha256,
        ).hexdigest()
        if not any(len(value) == 64 and hmac.compare_digest(expected, value.lower()) for value in signatures):
            raise SignatureMismatchError("Webhook signature does not match payload.")

    def construct_event(self, signature_header: str, raw_body: str | bytes, now: int | None = None) -> dict[str, Any]:
        self.assert_valid(signature_header, raw_body, now)
        value = json.loads(raw_body)
        if not isinstance(value, dict):
            raise ValueError("Webhook payload must be a JSON object.")
        _validate_webhook_envelope(value)
        return value

    @staticmethod
    def _parse_header(header: str) -> tuple[int, list[str]]:
        timestamp: int | None = None
        timestamp_count = 0
        signatures: list[str] = []
        for part in str(header).split(","):
            key, separator, value = part.strip().partition("=")
            if separator and key == "t":
                if not value.isascii() or not value.isdigit():
                    raise SignatureMismatchError("Webhook signature header is missing or malformed.")
                try:
                    timestamp = int(value)
                except ValueError as exc:
                    raise SignatureMismatchError("Webhook signature header is missing or malformed.") from exc
                timestamp_count += 1
            elif separator and key == "v1" and value:
                signatures.append(value)
        if timestamp is None or timestamp_count != 1 or not signatures:
            raise SignatureMismatchError("Webhook signature header is missing or malformed.")
        return timestamp, signatures


def _validate_webhook_envelope(value: dict[str, Any]) -> None:
    if not isinstance(value.get("event_id"), str) or not value["event_id"].strip():
        raise ValueError("Webhook event_id must be a non-empty string.")
    if not isinstance(value.get("event_type"), str) or not value["event_type"].strip():
        raise ValueError("Webhook event_type must be a non-empty string.")
    version = value.get("version")
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise ValueError("Webhook version must be a positive integer.")
    occurred_at = value.get("occurred_at")
    if isinstance(occurred_at, bool) or not isinstance(occurred_at, int) or occurred_at < 0:
        raise ValueError("Webhook occurred_at must be a non-negative Unix timestamp.")
    if not isinstance(value.get("data"), dict):
        raise ValueError("Webhook data must be a JSON object.")
