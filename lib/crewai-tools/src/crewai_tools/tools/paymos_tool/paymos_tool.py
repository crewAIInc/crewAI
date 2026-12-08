"""CrewAI tools for the Paymos Merchant API.

Provides two strictly key-scoped ``crewai.tools.BaseTool`` implementations:

- :class:`PaymosPaymentTool` — scoped exclusively to Paymos Payment API keys (``pk_live_*`` / ``pk_test_*``)
  for creating/managing invoices, creating static per-customer payment channels, and reading confirmed
  payment channel deposits.
- :class:`PaymosBalanceTool` — scoped exclusively to Paymos Payout API keys (``rk_live_*`` / ``rk_test_*``)
  and restricted to read-only balance and withdrawal inspection actions so autonomous agents cannot
  trigger unguarded payouts.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from collections.abc import Callable, Mapping
from decimal import Decimal
from typing import Any, ClassVar, Literal

import requests
from crewai.tools import BaseTool, EnvVar
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, field_validator, model_validator

from .signing import (
    DEFAULT_BASE_URL,
    DEFAULT_USER_AGENT,
    REDACTED,
    PaymosApiError,
    PaymosConfigurationError,
    PaymosError,
    build_query,
    build_signed_headers,
    encode_path_segment,
    sanitize_error_message,
    validate_base_url,
    validate_credential_value,
)

DEFAULT_TIMEOUT_SECONDS = 30.0
MAX_RESPONSE_BYTES = 2 * 1024 * 1024
_RESPONSE_CHUNK_SIZE = 16_384

_DECIMAL_AMOUNT_RE = re.compile(r"^(?:0|[1-9][0-9]{0,19})(?:\.[0-9]{1,18})?$")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")

InvoiceStatus = Literal[
    "awaiting_client",
    "awaiting_payment",
    "confirming",
    "underpaid_waiting",
    "paid",
    "paid_over",
    "underpaid",
    "expired",
    "cancelled",
]

WithdrawalStatus = Literal[
    "created",
    "pending_review",
    "signed",
    "cancelling",
    "completed",
    "failed",
    "cancelled",
]

PaymentAction = Literal[
    "create_invoice",
    "get_invoice",
    "list_invoices",
    "cancel_invoice",
    "create_payment_channel",
    "list_payment_channel_deposits",
]

BalanceAction = Literal[
    "get_balances",
    "list_withdrawals",
    "get_withdrawal",
]

VALID_INVOICE_STATUSES: frozenset[str] = frozenset(
    {
        "awaiting_client",
        "awaiting_payment",
        "confirming",
        "underpaid_waiting",
        "paid",
        "paid_over",
        "underpaid",
        "expired",
        "cancelled",
    }
)

VALID_WITHDRAWAL_STATUSES: frozenset[str] = frozenset(
    {
        "created",
        "pending_review",
        "signed",
        "cancelling",
        "completed",
        "failed",
        "cancelled",
    }
)

PAYMENT_ACTIONS: frozenset[str] = frozenset(
    {
        "create_invoice",
        "get_invoice",
        "list_invoices",
        "cancel_invoice",
        "create_payment_channel",
        "list_payment_channel_deposits",
    }
)

BALANCE_ACTIONS: frozenset[str] = frozenset(
    {
        "get_balances",
        "list_withdrawals",
        "get_withdrawal",
    }
)


def _never_cache(*_args: Any, **_kwargs: Any) -> bool:
    """Disable CrewAI tool result caching so live payment/balance state is never served stale."""
    return False


def _mask_api_key(api_key: str) -> str:
    if not api_key:
        return REDACTED
    for prefix in ("pk_live_", "pk_test_", "rk_live_", "rk_test_"):
        if api_key.startswith(prefix):
            return f"{prefix}***"
    return REDACTED


def _require_non_empty_str(value: Any, field_name: str, *, max_length: int | None = None) -> str:
    if not isinstance(value, str) or not value.strip():
        raise PaymosConfigurationError(f"Parameter '{field_name}' is required and must be a non-empty string.")
    cleaned = value.strip()
    if max_length is not None and len(cleaned) > max_length:
        raise PaymosConfigurationError(f"Parameter '{field_name}' must not exceed {max_length} characters.")
    return cleaned


def _require_path_id(value: Any, field_name: str) -> str:
    """Validate an identifier embedded as a URL path segment (blocks traversal and control chars)."""
    if not isinstance(value, str):
        raise PaymosConfigurationError(f"Parameter '{field_name}' is required and must be a non-empty string.")
    if _CONTROL_CHAR_RE.search(value):
        raise PaymosConfigurationError(f"Parameter '{field_name}' must not contain control characters.")
    cleaned = value.strip()
    if not cleaned:
        raise PaymosConfigurationError(f"Parameter '{field_name}' is required and must be a non-empty string.")
    if cleaned in {".", ".."} or "/" in cleaned or "\\" in cleaned:
        raise PaymosConfigurationError(
            f"Parameter '{field_name}' must be a single path identifier without '.', '..', '/', or '\\'."
        )
    return cleaned


def _optional_non_empty_str(value: Any, field_name: str, *, max_length: int | None = None) -> str | None:
    if value is None:
        return None
    return _require_non_empty_str(value, field_name, max_length=max_length)


def _validate_positive_decimal(value: Any, field_name: str) -> str:
    cleaned = _require_non_empty_str(value, field_name)
    if not _DECIMAL_AMOUNT_RE.match(cleaned) or Decimal(cleaned) <= 0:
        raise PaymosConfigurationError(
            f"Parameter '{field_name}' must be a canonical positive decimal string "
            "(up to 20 integer and 18 fractional digits, no leading zeros, e.g. '25.00')."
        )
    return cleaned


def _validate_non_negative_decimal(value: Any, field_name: str) -> str:
    cleaned = _require_non_empty_str(value, field_name)
    if not _DECIMAL_AMOUNT_RE.match(cleaned) or Decimal(cleaned) < 0:
        raise PaymosConfigurationError(
            f"Parameter '{field_name}' must be a canonical non-negative decimal string "
            "(up to 20 integer and 18 fractional digits, no leading zeros, e.g. '24.50' or '0.00')."
        )
    return cleaned


def _validate_int_range(
    value: Any,
    field_name: str,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise PaymosConfigurationError(f"Parameter '{field_name}' must be an integer.")
    if minimum is not None and value < minimum:
        raise PaymosConfigurationError(f"Parameter '{field_name}' must be >= {minimum}.")
    if maximum is not None and value > maximum:
        raise PaymosConfigurationError(f"Parameter '{field_name}' must be <= {maximum}.")
    return value


def _validate_status_list(
    value: Any,
    *,
    allowed: frozenset[str],
    field_name: str = "status",
) -> list[str] | None:
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) == 0:
        raise PaymosConfigurationError(f"Parameter '{field_name}' must be a non-empty list of statuses.")
    validated: list[str] = []
    for item in value:
        if not isinstance(item, str) or item not in allowed:
            raise PaymosConfigurationError(f"Invalid {field_name} value: {item!r}.")
        validated.append(item)
    return validated


def _validate_timeout_value(timeout: Any) -> float:
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise PaymosConfigurationError("timeout must be a positive finite number.")
    return float(timeout)


class PaymosInvoiceProduct(BaseModel):
    """Checkout line item accepted by ``POST /v1/invoices``."""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(..., min_length=1, max_length=200, description="Line item title (1-200 characters).")
    quantity: int = Field(..., ge=1, le=2_147_483_647, description="Positive integer quantity.")
    unit_amount: str = Field(
        ...,
        min_length=1,
        description=(
            "Unit price as a canonical non-negative decimal string in the invoice currency "
            "(up to 20 integer and 18 fractional digits, no leading zeros, e.g. '24.50' or '0.00')."
        ),
    )
    description: str | None = Field(
        default=None,
        max_length=2000,
        description="Optional plain-text line item description (up to 2000 characters).",
    )

    @field_validator("title")
    @classmethod
    def _validate_title(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Line item title must not be blank.")
        return value

    @field_validator("unit_amount")
    @classmethod
    def _validate_unit_amount(cls, value: str) -> str:
        return _validate_non_negative_decimal(value, "unit_amount")

    def to_wire_dict(self) -> dict[str, Any]:
        """Serialize to the canonical Paymos wire shape (omits ``description`` when ``None``)."""
        item: dict[str, Any] = {
            "title": self.title,
            "quantity": self.quantity,
            "unit_amount": self.unit_amount,
        }
        if self.description is not None:
            item["description"] = self.description
        return item


class PaymosPaymentInput(BaseModel):
    """Input schema for :class:`PaymosPaymentTool`."""

    model_config = ConfigDict(extra="forbid")

    action: PaymentAction = Field(
        ...,
        description=(
            "Paymos Payment API action to run: 'create_invoice', 'get_invoice', 'list_invoices', "
            "'cancel_invoice', 'create_payment_channel', or 'list_payment_channel_deposits'."
        ),
    )
    project_id: str | None = Field(
        default=None,
        description=(
            "Paymos project ID (e.g. 'prj_...'). Required for 'create_invoice' and 'create_payment_channel'; "
            "optional filter for 'list_invoices' and 'list_payment_channel_deposits'."
        ),
    )
    invoice_id: str | None = Field(
        default=None,
        description="Paymos invoice ID (e.g. 'inv_...'). Required for 'get_invoice' and 'cancel_invoice'.",
    )
    amount: str | None = Field(
        default=None,
        description=(
            "Invoice amount as a canonical positive decimal string (up to 20 integer and 18 fractional digits, "
            "no leading zeros, e.g. '49.00'). Required for 'create_invoice'."
        ),
    )
    currency: str | None = Field(
        default=None,
        description=(
            "Invoice currency code: 45 fiat currencies (e.g. 'USD', 'EUR') or supported crypto "
            "('USDT', 'USDC', 'USD1', 'DAI', 'XAUT'). Required for 'create_invoice'."
        ),
    )
    external_order_id: str | None = Field(
        default=None,
        description=(
            "Merchant-side idempotent order ID (max 128 chars, cannot start with 'wgt_'). "
            "Required for 'create_invoice'; optional filter for 'list_invoices'."
        ),
    )
    network: str | None = Field(
        default=None,
        description=(
            "Optional pre-selected deposit network rail for 'create_invoice' "
            "(e.g. 'TRC20', 'ARBITRUM', 'BASE', 'TON', 'SOL')."
        ),
    )
    customer_fee_percent: int | None = Field(
        default=None,
        ge=0,
        le=100,
        description="Optional percentage (0-100) of the Paymos processing fee passed to the payer on 'create_invoice'.",
    )
    client_id: str | None = Field(
        default=None,
        max_length=200,
        description="Optional merchant-side customer identifier for 'create_invoice'.",
    )
    products: list[PaymosInvoiceProduct] | None = Field(
        default=None,
        min_length=1,
        max_length=50,
        description="Optional checkout line items (1-50 items) for 'create_invoice'.",
    )
    reason: str | None = Field(
        default=None,
        min_length=1,
        max_length=500,
        description="Mandatory cancellation reason (1-500 characters) for 'cancel_invoice'.",
    )
    external_id: str | None = Field(
        default=None,
        max_length=128,
        description=(
            "Stable customer identifier (max 128 chars) for idempotent lookup/creation in 'create_payment_channel'."
        ),
    )
    payment_channel_id: str | None = Field(
        default=None,
        description="Optional payment channel ID filter (e.g. 'pc_...') for 'list_payment_channel_deposits'.",
    )
    status: list[InvoiceStatus] | None = Field(
        default=None,
        min_length=1,
        description="Optional list of invoice statuses to filter by in 'list_invoices'.",
    )
    limit: int | None = Field(
        default=None,
        ge=1,
        le=100,
        description="Maximum items per page (1-100) for 'list_invoices' and 'list_payment_channel_deposits'.",
    )
    cursor: str | None = Field(
        default=None,
        description="Pagination cursor returned by a previous page for 'list_invoices' or 'list_payment_channel_deposits'.",
    )
    created_from: int | None = Field(
        default=None,
        ge=0,
        description="Optional lower bound creation time as Unix timestamp in seconds for 'list_invoices'.",
    )
    created_to: int | None = Field(
        default=None,
        ge=0,
        description="Optional upper bound creation time as Unix timestamp in seconds for 'list_invoices'.",
    )
    confirmed_from: int | None = Field(
        default=None,
        ge=0,
        description="Optional initial-sync lower bound confirmation Unix timestamp (seconds) for 'list_payment_channel_deposits'.",
    )


class PaymosBalanceInput(BaseModel):
    """Input schema for :class:`PaymosBalanceTool` (read-only Payout API scope)."""

    model_config = ConfigDict(extra="forbid")

    action: BalanceAction = Field(
        ...,
        description="Read-only Paymos Payout API action: 'get_balances', 'list_withdrawals', or 'get_withdrawal'.",
    )
    withdrawal_id: str | None = Field(
        default=None,
        description="Paymos withdrawal ID (e.g. 'wdr_...'). Required for 'get_withdrawal'.",
    )
    limit: int | None = Field(
        default=None,
        ge=1,
        le=100,
        description="Maximum items per page (1-100) for 'list_withdrawals'.",
    )
    cursor: str | None = Field(
        default=None,
        description="Pagination cursor returned by a previous page for 'list_withdrawals'.",
    )
    status: list[WithdrawalStatus] | None = Field(
        default=None,
        min_length=1,
        description="Optional list of withdrawal statuses to filter by in 'list_withdrawals'.",
    )
    external_order_id: str | None = Field(
        default=None,
        description="Optional merchant external order ID filter for 'list_withdrawals'.",
    )
    created_from: int | None = Field(
        default=None,
        ge=0,
        description="Optional lower bound creation time as Unix timestamp in seconds for 'list_withdrawals'.",
    )
    created_to: int | None = Field(
        default=None,
        ge=0,
        description="Optional upper bound creation time as Unix timestamp in seconds for 'list_withdrawals'.",
    )


class _PaymosBaseTool(BaseTool):
    """Shared fail-closed HMAC-SHA256 HTTP client base for Paymos CrewAI tools."""

    model_config = ConfigDict(arbitrary_types_allowed=True, validate_assignment=True)

    base_url: str = Field(
        default=DEFAULT_BASE_URL,
        description="Paymos Merchant API base URL (HTTPS required unless allow_insecure_http=True).",
    )
    timeout: float = Field(
        default=DEFAULT_TIMEOUT_SECONDS,
        description="HTTP request timeout in seconds (must be positive).",
    )
    allow_insecure_http: bool = Field(
        default=False,
        description="Allow plain HTTP base_url (intended strictly for local test servers).",
    )
    cache_function: Any = Field(
        default=_never_cache,
        exclude=True,
        description="Caching predicate; disabled by default so financial data is never served stale.",
    )

    _key_env_var: ClassVar[str]
    _secret_env_var: ClassVar[str]
    _required_key_prefix: ClassVar[str]
    _forbidden_key_prefix: ClassVar[str]
    _scope_label: ClassVar[str]
    _other_tool_name: ClassVar[str]

    _api_key: str = PrivateAttr(default="")
    _api_secret: str = PrivateAttr(default="")
    _clock: Callable[[], float] = PrivateAttr(default=time.time)

    @model_validator(mode="after")
    def _validate_runtime_settings(self) -> _PaymosBaseTool:
        normalized_timeout = _validate_timeout_value(self.timeout)
        normalized_url = validate_base_url(self.base_url, allow_insecure_http=self.allow_insecure_http)
        object.__setattr__(self, "timeout", normalized_timeout)
        object.__setattr__(self, "base_url", normalized_url)
        return self

    def __setattr__(self, name: str, value: Any) -> None:
        if name in {"base_url", "timeout", "allow_insecure_http"} and name in self.__dict__:
            next_base_url = value if name == "base_url" else self.base_url
            next_timeout = value if name == "timeout" else self.timeout
            next_allow_http = value if name == "allow_insecure_http" else self.allow_insecure_http
            if not isinstance(next_allow_http, bool):
                raise PaymosConfigurationError("allow_insecure_http must be a boolean.")
            validated_timeout = _validate_timeout_value(next_timeout)
            validated_url = validate_base_url(next_base_url, allow_insecure_http=next_allow_http)
            if name == "base_url":
                value = validated_url
            elif name == "timeout":
                value = validated_timeout
        super().__setattr__(name, value)

    def __init__(
        self,
        *,
        api_key: str | None = None,
        api_secret: str | None = None,
        base_url: str | None = None,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        allow_insecure_http: bool = False,
        clock: Callable[[], float] | None = None,
        **kwargs: Any,
    ) -> None:
        normalized_timeout = _validate_timeout_value(timeout)

        raw_url = base_url if base_url is not None else os.environ.get("PAYMOS_API_URL", DEFAULT_BASE_URL)
        normalized_url = validate_base_url(raw_url, allow_insecure_http=allow_insecure_http)

        raw_key = api_key if api_key is not None else os.environ.get(self._key_env_var)
        raw_secret = api_secret if api_secret is not None else os.environ.get(self._secret_env_var)

        if raw_key is None or not str(raw_key).strip():
            raise PaymosConfigurationError(
                f"{self._key_env_var} environment variable or api_key parameter is required."
            )
        if raw_secret is None or not str(raw_secret).strip():
            raise PaymosConfigurationError(
                f"{self._secret_env_var} environment variable or api_secret parameter is required."
            )

        clean_key = validate_credential_value(
            str(raw_key),
            self._key_env_var,
            forbid_colon=True,
            ascii_no_whitespace=True,
        )
        clean_secret = validate_credential_value(str(raw_secret), self._secret_env_var)

        if clean_key.startswith(self._forbidden_key_prefix):
            raise PaymosConfigurationError(
                f"{self.__class__.__name__} requires a {self._scope_label} API key "
                f"({self._required_key_prefix}*), not a {self._forbidden_key_prefix}* key. "
                f"Use {self._other_tool_name} instead."
            )
        if not clean_key.startswith(self._required_key_prefix):
            raise PaymosConfigurationError(
                f"{self.__class__.__name__} requires a {self._scope_label} API key "
                f"starting with '{self._required_key_prefix}' "
                f"({self._required_key_prefix}live_* or {self._required_key_prefix}test_*)."
            )

        super().__init__(
            base_url=normalized_url,
            timeout=normalized_timeout,
            allow_insecure_http=allow_insecure_http,
            **kwargs,
        )
        self._api_key = clean_key
        self._api_secret = clean_secret
        self._clock = clock if clock is not None else time.time

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"name={self.name!r}, "
            f"base_url={self.base_url!r}, "
            f"timeout={self.timeout!r}, "
            f"api_key={_mask_api_key(self._api_key)!r}, "
            f"api_secret={REDACTED!r})"
        )

    def __str__(self) -> str:
        return self.__repr__()

    def _secrets(self) -> tuple[str, ...]:
        secrets: list[str] = []
        if self._api_secret:
            secrets.append(self._api_secret)
        if self._api_key.startswith("rk_"):
            secrets.append(self._api_key)
        return tuple(secrets)

    def _signed_request(
        self,
        method: str,
        path: str,
        *,
        query: Mapping[str, object] | None = None,
        payload: Mapping[str, Any] | None = None,
    ) -> Any:
        safe_base_url = validate_base_url(self.base_url, allow_insecure_http=self.allow_insecure_http)
        safe_timeout = _validate_timeout_value(self.timeout)
        upper_method = method.upper()
        query_string = build_query(query)
        body_text = "" if payload is None else json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
        body_bytes = body_text.encode("utf-8") if body_text else None
        timestamp = str(int(self._clock()))
        headers = build_signed_headers(
            api_key=self._api_key,
            api_secret=self._api_secret,
            timestamp=timestamp,
            method=upper_method,
            path=path,
            query=query_string,
            body=body_bytes if body_bytes is not None else b"",
            user_agent=DEFAULT_USER_AGENT,
        )
        url = f"{safe_base_url}{path}{query_string}"
        deadline = time.monotonic() + safe_timeout

        try:
            with requests.Session() as session:
                with session.request(
                    method=upper_method,
                    url=url,
                    headers=headers,
                    data=body_bytes,
                    timeout=safe_timeout,
                    allow_redirects=False,
                    stream=True,
                ) as response:
                    status_code = int(response.status_code)
                    resp_headers = dict(response.headers.items())
                    raw_cl = response.headers.get("Content-Length")
                    if raw_cl is not None:
                        try:
                            declared_length = int(raw_cl.strip())
                        except ValueError:
                            declared_length = None
                        if declared_length is not None and declared_length > MAX_RESPONSE_BYTES:
                            raise PaymosError(
                                f"Paymos API response exceeds maximum allowed size of {MAX_RESPONSE_BYTES} bytes."
                            )

                    buf = bytearray()
                    if time.monotonic() > deadline:
                        raise PaymosError("Paymos API response timed out while reading body.")
                    for chunk in response.iter_content(chunk_size=_RESPONSE_CHUNK_SIZE):
                        if time.monotonic() > deadline:
                            raise PaymosError("Paymos API response timed out while reading body.")
                        if not chunk:
                            continue
                        buf.extend(chunk)
                        if len(buf) > MAX_RESPONSE_BYTES:
                            raise PaymosError(
                                f"Paymos API response exceeds maximum allowed size of {MAX_RESPONSE_BYTES} bytes."
                            )
        except PaymosError:
            raise
        except requests.RequestException as exc:
            safe_message = sanitize_error_message(f"Paymos request failed: {exc}", self._secrets())
            raise PaymosError(safe_message) from None

        raw_bytes = bytes(buf)
        if not (200 <= status_code < 300):
            error_body = raw_bytes.decode("utf-8", errors="replace")
            raise PaymosApiError(
                status_code,
                error_body,
                resp_headers,
                secrets=self._secrets(),
            )

        try:
            response_text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            raise PaymosError("Paymos API returned invalid UTF-8 response.") from None

        if not response_text or not response_text.strip():
            return {}

        try:
            return json.loads(response_text)
        except json.JSONDecodeError:
            raise PaymosError("Paymos API returned invalid JSON.") from None


class PaymosPaymentTool(_PaymosBaseTool):
    """CrewAI tool for accepting stablecoin and XAUT payments through the Paymos Merchant API.

    Scoped strictly to Paymos Payment API keys (``pk_live_*`` or ``pk_test_*``).
    Never accepts Payout API keys (``rk_*``).
    """

    name: str = "Paymos Payment Tool"
    description: str = (
        "Interact with the Paymos Merchant Payment API using a Payment API key (pk_*). "
        "Supports creating invoices ('create_invoice'), retrieving an invoice ('get_invoice'), "
        "listing invoices ('list_invoices'), cancelling an invoice ('cancel_invoice'), "
        "creating or fetching a static per-customer payment channel ('create_payment_channel'), "
        "and reading the confirmed payment channel deposit feed ('list_payment_channel_deposits'). "
        "Accepts USDT, USDC, USD1, DAI (stablecoins) and XAUT (gold-backed asset) across 13 deposit networks. "
        "Returns JSON strings."
    )
    args_schema: type[BaseModel] = PaymosPaymentInput
    env_vars: list[EnvVar] = Field(
        default_factory=lambda: [
            EnvVar(
                name="PAYMOS_PAYMENT_API_KEY",
                description="Paymos Payment API key (pk_live_... or pk_test_...). Never use a Payout key (rk_...).",
                required=True,
            ),
            EnvVar(
                name="PAYMOS_PAYMENT_API_SECRET",
                description="Paymos Payment API secret used to compute HMAC-SHA256 request signatures.",
                required=True,
            ),
            EnvVar(
                name="PAYMOS_API_URL",
                description="Optional Paymos Merchant API base URL (defaults to https://api.paymos.io).",
                required=False,
                default=DEFAULT_BASE_URL,
            ),
        ]
    )

    _key_env_var: ClassVar[str] = "PAYMOS_PAYMENT_API_KEY"
    _secret_env_var: ClassVar[str] = "PAYMOS_PAYMENT_API_SECRET"
    _required_key_prefix: ClassVar[str] = "pk_"
    _forbidden_key_prefix: ClassVar[str] = "rk_"
    _scope_label: ClassVar[str] = "Payment"
    _other_tool_name: ClassVar[str] = "PaymosBalanceTool"

    def _run(
        self,
        action: str,
        project_id: str | None = None,
        invoice_id: str | None = None,
        amount: str | None = None,
        currency: str | None = None,
        external_order_id: str | None = None,
        network: str | None = None,
        customer_fee_percent: int | None = None,
        client_id: str | None = None,
        products: list[PaymosInvoiceProduct | dict[str, Any]] | None = None,
        reason: str | None = None,
        external_id: str | None = None,
        payment_channel_id: str | None = None,
        status: list[str] | None = None,
        limit: int | None = None,
        cursor: str | None = None,
        created_from: int | None = None,
        created_to: int | None = None,
        confirmed_from: int | None = None,
    ) -> str:
        if action not in PAYMENT_ACTIONS:
            allowed = ", ".join(sorted(PAYMENT_ACTIONS))
            raise PaymosConfigurationError(
                f"Unsupported PaymosPaymentTool action {action!r}. Allowed actions: {allowed}."
            )

        if action == "create_invoice":
            result = self._create_invoice(
                project_id=project_id,
                amount=amount,
                currency=currency,
                external_order_id=external_order_id,
                network=network,
                customer_fee_percent=customer_fee_percent,
                client_id=client_id,
                products=products,
            )
        elif action == "get_invoice":
            clean_id = _require_path_id(invoice_id, "invoice_id")
            result = self._signed_request("GET", f"/v1/invoices/{encode_path_segment(clean_id)}")
        elif action == "list_invoices":
            result = self._list_invoices(
                limit=limit,
                cursor=cursor,
                status=status,
                external_order_id=external_order_id,
                project_id=project_id,
                created_from=created_from,
                created_to=created_to,
            )
        elif action == "cancel_invoice":
            result = self._cancel_invoice(invoice_id=invoice_id, reason=reason)
        elif action == "create_payment_channel":
            clean_project_id = _require_non_empty_str(project_id, "project_id")
            clean_external_id = _require_non_empty_str(external_id, "external_id", max_length=128)
            result = self._signed_request(
                "POST",
                "/v1/payment-channels",
                payload={"project_id": clean_project_id, "external_id": clean_external_id},
            )
        else:  # list_payment_channel_deposits
            result = self._list_payment_channel_deposits(
                limit=limit,
                cursor=cursor,
                project_id=project_id,
                payment_channel_id=payment_channel_id,
                confirmed_from=confirmed_from,
            )

        return json.dumps(result, ensure_ascii=False)

    def _create_invoice(
        self,
        *,
        project_id: str | None,
        amount: str | None,
        currency: str | None,
        external_order_id: str | None,
        network: str | None,
        customer_fee_percent: int | None,
        client_id: str | None,
        products: list[PaymosInvoiceProduct | dict[str, Any]] | None,
    ) -> Any:
        clean_project_id = _require_non_empty_str(project_id, "project_id")
        clean_amount = _validate_positive_decimal(amount, "amount")
        clean_currency = _require_non_empty_str(currency, "currency")
        clean_order_id = _require_non_empty_str(external_order_id, "external_order_id", max_length=128)
        if clean_order_id.lower().startswith("wgt_"):
            raise PaymosConfigurationError(
                "Parameter 'external_order_id' must not start with the reserved 'wgt_' prefix."
            )

        payload: dict[str, Any] = {
            "project_id": clean_project_id,
            "amount": clean_amount,
            "currency": clean_currency,
            "external_order_id": clean_order_id,
        }

        clean_network = _optional_non_empty_str(network, "network")
        if clean_network is not None:
            payload["network"] = clean_network

        fee_pct = _validate_int_range(customer_fee_percent, "customer_fee_percent", minimum=0, maximum=100)
        if fee_pct is not None:
            payload["customer_fee_percent"] = fee_pct

        clean_client_id = _optional_non_empty_str(client_id, "client_id", max_length=200)
        if clean_client_id is not None:
            payload["client_id"] = clean_client_id

        if products is not None:
            if not isinstance(products, list) or not (1 <= len(products) <= 50):
                raise PaymosConfigurationError("Parameter 'products' must contain between 1 and 50 items.")
            serialized_products: list[dict[str, Any]] = []
            for item in products:
                model = item if isinstance(item, PaymosInvoiceProduct) else PaymosInvoiceProduct.model_validate(item)
                serialized_products.append(model.to_wire_dict())
            payload["products"] = serialized_products

        return self._signed_request("POST", "/v1/invoices", payload=payload)

    def _list_invoices(
        self,
        *,
        limit: int | None,
        cursor: str | None,
        status: list[str] | None,
        external_order_id: str | None,
        project_id: str | None,
        created_from: int | None,
        created_to: int | None,
    ) -> Any:
        filters: dict[str, object] = {}
        clean_limit = _validate_int_range(limit, "limit", minimum=1, maximum=100)
        if clean_limit is not None:
            filters["limit"] = clean_limit
        clean_cursor = _optional_non_empty_str(cursor, "cursor")
        if clean_cursor is not None:
            filters["cursor"] = clean_cursor
        clean_status = _validate_status_list(status, allowed=VALID_INVOICE_STATUSES)
        if clean_status is not None:
            filters["status"] = clean_status
        clean_order_id = _optional_non_empty_str(external_order_id, "external_order_id")
        if clean_order_id is not None:
            filters["external_order_id"] = clean_order_id
        clean_project_id = _optional_non_empty_str(project_id, "project_id")
        if clean_project_id is not None:
            filters["project_id"] = clean_project_id
        clean_from = _validate_int_range(created_from, "created_from", minimum=0)
        if clean_from is not None:
            filters["created_from"] = clean_from
        clean_to = _validate_int_range(created_to, "created_to", minimum=0)
        if clean_to is not None:
            filters["created_to"] = clean_to

        return self._signed_request("GET", "/v1/invoices", query=filters)

    def _cancel_invoice(self, *, invoice_id: str | None, reason: str | None) -> Any:
        clean_id = _require_path_id(invoice_id, "invoice_id")
        if not isinstance(reason, str) or not reason.strip() or len(reason) > 500:
            raise PaymosConfigurationError("Parameter 'reason' must contain 1 to 500 characters.")
        return self._signed_request(
            "POST",
            f"/v1/invoices/{encode_path_segment(clean_id)}/cancel",
            payload={"reason": reason},
        )

    def _list_payment_channel_deposits(
        self,
        *,
        limit: int | None,
        cursor: str | None,
        project_id: str | None,
        payment_channel_id: str | None,
        confirmed_from: int | None,
    ) -> Any:
        filters: dict[str, object] = {}
        clean_limit = _validate_int_range(limit, "limit", minimum=1, maximum=100)
        if clean_limit is not None:
            filters["limit"] = clean_limit
        clean_cursor = _optional_non_empty_str(cursor, "cursor")
        if clean_cursor is not None:
            filters["cursor"] = clean_cursor
        clean_project_id = _optional_non_empty_str(project_id, "project_id")
        if clean_project_id is not None:
            filters["project_id"] = clean_project_id
        clean_channel_id = _optional_non_empty_str(payment_channel_id, "payment_channel_id")
        if clean_channel_id is not None:
            filters["payment_channel_id"] = clean_channel_id
        clean_confirmed_from = _validate_int_range(confirmed_from, "confirmed_from", minimum=0)
        if clean_confirmed_from is not None:
            filters["confirmed_from"] = clean_confirmed_from

        return self._signed_request("GET", "/v1/payment-channel-deposits", query=filters)


class PaymosBalanceTool(_PaymosBaseTool):
    """Read-only CrewAI tool for inspecting Paymos merchant balances and withdrawals.

    Scoped strictly to Paymos Payout API keys (``rk_live_*`` or ``rk_test_*``).
    Never accepts Payment API keys (``pk_*``), and intentionally exposes only read-only
    operations so autonomous agents cannot initiate unguarded payouts.
    """

    name: str = "Paymos Balance Tool"
    description: str = (
        "Read-only access to Paymos merchant balances and withdrawal status using a Payout API key (rk_*). "
        "Supports fetching available per-asset balances ('get_balances'), listing withdrawals ('list_withdrawals'), "
        "and retrieving a withdrawal by ID ('get_withdrawal'). Never initiates or cancels payouts. Returns JSON strings."
    )
    args_schema: type[BaseModel] = PaymosBalanceInput
    env_vars: list[EnvVar] = Field(
        default_factory=lambda: [
            EnvVar(
                name="PAYMOS_PAYOUT_API_KEY",
                description="Paymos Payout API key (rk_live_... or rk_test_...). Never use a Payment key (pk_...).",
                required=True,
            ),
            EnvVar(
                name="PAYMOS_PAYOUT_API_SECRET",
                description="Paymos Payout API secret used to compute HMAC-SHA256 request signatures.",
                required=True,
            ),
            EnvVar(
                name="PAYMOS_API_URL",
                description="Optional Paymos Merchant API base URL (defaults to https://api.paymos.io).",
                required=False,
                default=DEFAULT_BASE_URL,
            ),
        ]
    )

    _key_env_var: ClassVar[str] = "PAYMOS_PAYOUT_API_KEY"
    _secret_env_var: ClassVar[str] = "PAYMOS_PAYOUT_API_SECRET"
    _required_key_prefix: ClassVar[str] = "rk_"
    _forbidden_key_prefix: ClassVar[str] = "pk_"
    _scope_label: ClassVar[str] = "Payout"
    _other_tool_name: ClassVar[str] = "PaymosPaymentTool"

    def _run(
        self,
        action: str,
        withdrawal_id: str | None = None,
        limit: int | None = None,
        cursor: str | None = None,
        status: list[str] | None = None,
        external_order_id: str | None = None,
        created_from: int | None = None,
        created_to: int | None = None,
    ) -> str:
        if action not in BALANCE_ACTIONS:
            allowed = ", ".join(sorted(BALANCE_ACTIONS))
            raise PaymosConfigurationError(
                f"Unsupported PaymosBalanceTool action {action!r}. Allowed read-only actions: {allowed}."
            )

        if action == "get_balances":
            result = self._signed_request("GET", "/v1/balances")
        elif action == "get_withdrawal":
            clean_id = _require_path_id(withdrawal_id, "withdrawal_id")
            result = self._signed_request("GET", f"/v1/withdrawals/{encode_path_segment(clean_id)}")
        else:  # list_withdrawals
            result = self._list_withdrawals(
                limit=limit,
                cursor=cursor,
                status=status,
                external_order_id=external_order_id,
                created_from=created_from,
                created_to=created_to,
            )

        return json.dumps(result, ensure_ascii=False)

    def _list_withdrawals(
        self,
        *,
        limit: int | None,
        cursor: str | None,
        status: list[str] | None,
        external_order_id: str | None,
        created_from: int | None,
        created_to: int | None,
    ) -> Any:
        filters: dict[str, object] = {}
        clean_limit = _validate_int_range(limit, "limit", minimum=1, maximum=100)
        if clean_limit is not None:
            filters["limit"] = clean_limit
        clean_cursor = _optional_non_empty_str(cursor, "cursor")
        if clean_cursor is not None:
            filters["cursor"] = clean_cursor
        clean_status = _validate_status_list(status, allowed=VALID_WITHDRAWAL_STATUSES)
        if clean_status is not None:
            filters["status"] = clean_status
        clean_order_id = _optional_non_empty_str(external_order_id, "external_order_id")
        if clean_order_id is not None:
            filters["external_order_id"] = clean_order_id
        clean_from = _validate_int_range(created_from, "created_from", minimum=0)
        if clean_from is not None:
            filters["created_from"] = clean_from
        clean_to = _validate_int_range(created_to, "created_to", minimum=0)
        if clean_to is not None:
            filters["created_to"] = clean_to

        return self._signed_request("GET", "/v1/withdrawals", query=filters)
