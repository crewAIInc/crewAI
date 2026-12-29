from __future__ import annotations

import atexit
import os
import threading
import time
from typing import Any

from crewai.tools import BaseTool, EnvVar
from pydantic import ConfigDict, Field, PrivateAttr, SecretStr


class SandcoveryBaseTool(BaseTool):
    """Shared base for tools that act on a Sandcovery sandbox.

    Sandcovery routes each sandbox to one of the sandbox providers it supports,
    chosen by `slug`.

    Lifecycle modes:
      - persistent=False (default): create a sandbox per `_run` call and
        destroy it when the call returns.
      - persistent=True: create one sandbox on first use, reuse it across
        calls, and destroy it at process exit or on `close()`.
      - sandbox_id=<existing>: act on a sandbox the caller already owns. The
        tool never destroys it.

    Sandcovery also destroys every sandbox it created at `ttl_seconds`, even
    when the process exits first.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    package_dependencies: list[str] = Field(default_factory=lambda: ["sandcovery"])

    api_key: SecretStr | None = Field(
        default_factory=lambda: (
            SecretStr(val) if (val := os.getenv("SANDCOVERY_API_KEY")) else None
        ),
        description="Sandcovery API key. Falls back to SANDCOVERY_API_KEY env var.",
        json_schema_extra={"required": False},
        repr=False,
    )
    slug: str | None = Field(
        default=None,
        description=(
            "Provider and size to route the sandbox to, such as "
            "'sandcovery/2x4' for 2 vCPU and 4 GiB on any provider "
            "or 'boat/2x4' for one provider. Sandcovery's default when omitted."
        ),
    )
    image: str | None = Field(
        default=None,
        description="Container image to start the sandbox from. The provider's default when omitted.",
    )
    ttl_seconds: int = Field(
        default=600,
        description="Seconds from creation after which Sandcovery destroys the sandbox, from 60 to 86400.",
    )
    envs: dict[str, str] | None = Field(
        default=None,
        description="Environment variables to set inside the sandbox at create time.",
    )
    persistent: bool = Field(
        default=False,
        description=(
            "If True, reuse one sandbox across all calls to this tool instance "
            "and destroy it at process exit. Default False creates and "
            "destroys a sandbox per call."
        ),
    )
    sandbox_id: str | None = Field(
        default=None,
        description=(
            "Act on an existing sandbox by id instead of creating one. The tool "
            "never destroys a sandbox it did not create."
        ),
    )

    env_vars: list[EnvVar] = Field(
        default_factory=lambda: [
            EnvVar(
                name="SANDCOVERY_API_KEY",
                description="API key for Sandcovery",
                required=True,
            ),
        ]
    )

    _client: Any | None = PrivateAttr(default=None)
    _persistent_sandbox_id: str | None = PrivateAttr(default=None)
    _persistent_created_at: float | None = PrivateAttr(default=None)
    _atexit_registered: bool = PrivateAttr(default=False)
    _lock: threading.Lock = PrivateAttr(default_factory=threading.Lock)

    def _sandcovery(self) -> Any:
        if self._client is None:
            try:
                from sandcovery import (  # type: ignore[import-not-found,unused-ignore]
                    Sandcovery,
                )
            except ImportError as exc:
                raise ImportError(
                    "The 'sandcovery' package is required for Sandcovery sandbox "
                    "tools. Install it with: uv add sandcovery  (or) pip install "
                    "sandcovery"
                ) from exc
            self._client = Sandcovery(
                self.api_key.get_secret_value() if self.api_key else None
            )
        return self._client

    def _create_sandbox(self) -> str:
        sandbox = self._sandcovery().sandboxes.create(
            slug=self.slug,
            image=self.image,
            ttl_seconds=self.ttl_seconds,
            env=self.envs,
        )
        return str(sandbox.id)

    def _acquire_sandbox(self) -> tuple[str, bool]:
        """Return (sandbox_id, should_destroy_after_use)."""
        if self.sandbox_id:
            return self.sandbox_id, False
        if self.persistent:
            with self._lock:
                if (
                    self._persistent_sandbox_id is None
                    or self._persistent_created_at is None
                    or time.monotonic() - self._persistent_created_at
                    >= self.ttl_seconds
                ):
                    created_at = time.monotonic()
                    self._persistent_sandbox_id = self._create_sandbox()
                    self._persistent_created_at = created_at
                    if not self._atexit_registered:
                        atexit.register(self.close)
                        self._atexit_registered = True
                return self._persistent_sandbox_id, False
        return self._create_sandbox(), True

    def _release_sandbox(self, sandbox_id: str, should_destroy: bool) -> None:
        if should_destroy:
            self._sandcovery().sandboxes.destroy(sandbox_id)

    def close(self) -> None:
        """Destroy the persistent sandbox if one exists."""
        with self._lock:
            sandbox_id = self._persistent_sandbox_id
            self._persistent_sandbox_id = None
            self._persistent_created_at = None
        if sandbox_id is not None:
            self._sandcovery().sandboxes.destroy(sandbox_id)
