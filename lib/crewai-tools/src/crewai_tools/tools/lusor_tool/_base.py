from __future__ import annotations

from collections.abc import Callable
from typing import Any

import httpx
from crewai.tools import BaseTool, EnvVar
from pydantic import ConfigDict, Field, PrivateAttr

from .client import (
    DEFAULT_BASE_URL,
    DEFAULT_POLL_INTERVAL_SECONDS,
    DEFAULT_TIMEOUT_SECONDS,
    LusorRestClient,
    resolve_api_key,
    resolve_base_url,
)


class _LusorBaseTool(BaseTool):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    api_base_url: str = Field(default=DEFAULT_BASE_URL)
    poll_interval_seconds: float = Field(default=DEFAULT_POLL_INTERVAL_SECONDS, gt=0)
    timeout_seconds: float = Field(default=DEFAULT_TIMEOUT_SECONDS, gt=0)
    env_vars: list[EnvVar] = Field(
        default_factory=lambda: [
            EnvVar(
                name="LUSOR_API_KEY",
                description="API key for the Lusor API (sent via X-Api-Key).",
                required=True,
            ),
        ]
    )

    _api_key: str | None = PrivateAttr(default=None)
    _transport: httpx.BaseTransport | None = PrivateAttr(default=None)
    _sleep_fn: Callable[[float], None] | None = PrivateAttr(default=None)
    _monotonic_fn: Callable[[], float] | None = PrivateAttr(default=None)

    def __init__(
        self,
        api_key: str | None = None,
        *,
        api_base_url: str | None = None,
        transport: httpx.BaseTransport | None = None,
        sleep_fn: Callable[[float], None] | None = None,
        monotonic_fn: Callable[[], float] | None = None,
        **kwargs: Any,
    ) -> None:
        resolved_base_url = resolve_base_url(api_base_url)
        super().__init__(api_base_url=resolved_base_url, **kwargs)
        self._api_key = resolve_api_key(api_key) if api_key is not None else None
        self._transport = transport
        self._sleep_fn = sleep_fn
        self._monotonic_fn = monotonic_fn

    def _create_client(self) -> LusorRestClient:
        kwargs: dict[str, Any] = {
            "base_url": self.api_base_url,
            "transport": self._transport,
        }
        if self._sleep_fn is not None:
            kwargs["sleep_fn"] = self._sleep_fn
        if self._monotonic_fn is not None:
            kwargs["monotonic_fn"] = self._monotonic_fn
        return LusorRestClient(self._api_key, **kwargs)
