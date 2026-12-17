from __future__ import annotations

import atexit
import logging
import os
import threading
from typing import Any, ClassVar

from crewai.tools import BaseTool, EnvVar
from pydantic import ConfigDict, Field, PrivateAttr, SecretStr


logger = logging.getLogger(__name__)


class BlinkVMBaseTool(BaseTool):
    """Shared base for tools that act on a BlinkVM sandbox.

    Lifecycle modes:
      - persistent=False (default): create a fresh sandbox per `_run` call and
        kill it when the call returns.
      - persistent=True: lazily create a single sandbox on first use, cache it
        on the instance, and register an atexit hook to kill it at process
        exit. Files, installed packages and kernel state carry over.
      - sandbox_id=<existing>: attach to a sandbox the caller already owns.
        Never killed by the tool.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    package_dependencies: list[str] = Field(default_factory=lambda: ["blinkvm"])

    api_key: SecretStr | None = Field(
        default_factory=lambda: (
            SecretStr(val) if (val := os.getenv("BLINK_SANDBOX_API_KEY")) else None
        ),
        description="BlinkVM API key. Falls back to BLINK_SANDBOX_API_KEY env var.",
        json_schema_extra={"required": False},
        repr=False,
    )
    api_url: str | None = Field(
        default_factory=lambda: os.getenv("BLINK_SANDBOX_URL"),
        description="BlinkVM API URL override. Falls back to BLINK_SANDBOX_URL env var.",
        json_schema_extra={"required": False},
    )

    template: str | None = Field(
        default=None,
        description=(
            "Optional template name or id to create the sandbox from. "
            "Defaults to BlinkVM's base template when omitted."
        ),
    )
    persistent: bool = Field(
        default=False,
        description=(
            "If True, reuse one sandbox across all calls to this tool instance "
            "and kill it at process exit. Default False creates and kills a "
            "fresh sandbox per call."
        ),
    )
    sandbox_id: str | None = Field(
        default=None,
        description=(
            "Attach to an existing sandbox by id instead of creating a new "
            "one. The tool will never kill a sandbox it did not create."
        ),
    )
    sandbox_timeout: int = Field(
        default=300,
        description=(
            "Seconds after which BlinkVM deletes the sandbox. Applied at "
            "create time and when attaching via sandbox_id."
        ),
    )
    envs: dict[str, str] | None = Field(
        default=None,
        description="Environment variables to set inside the sandbox at create time.",
    )
    metadata: dict[str, str] | None = Field(
        default=None,
        description="Metadata key-value pairs to attach to the sandbox at create time.",
    )

    env_vars: list[EnvVar] = Field(
        default_factory=lambda: [
            EnvVar(
                name="BLINK_SANDBOX_API_KEY",
                description="API key for BlinkVM sandboxes",
                required=True,
            ),
            EnvVar(
                name="BLINK_SANDBOX_URL",
                description="BlinkVM API URL (optional)",
                required=False,
            ),
        ]
    )

    _persistent_sandbox: Any | None = PrivateAttr(default=None)
    _lock: threading.Lock = PrivateAttr(default_factory=threading.Lock)
    _cleanup_registered: bool = PrivateAttr(default=False)

    _sdk_cache: ClassVar[dict[str, Any]] = {}

    @classmethod
    def _import_sandbox_class(cls) -> Any:
        """Return the `blinkvm.Sandbox` class, importing it on first use."""
        cached = cls._sdk_cache.get("blinkvm.Sandbox")
        if cached is not None:
            return cached
        try:
            from blinkvm import Sandbox  # type: ignore[import-untyped,unused-ignore]
        except ImportError as exc:
            raise ImportError(
                "The 'blinkvm' package is required for BlinkVM sandbox tools. "
                "Install it with: uv add blinkvm  (or) pip install blinkvm"
            ) from exc
        cls._sdk_cache["blinkvm.Sandbox"] = Sandbox
        return Sandbox

    def _default_template(self) -> str | None:
        """Template used when `template` is not set. Subclasses may override."""
        return None

    def _connect_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {}
        if self.api_key is not None:
            kwargs["api_key"] = self.api_key.get_secret_value()
        if self.api_url:
            kwargs["api_url"] = self.api_url
        if self.sandbox_timeout is not None:
            kwargs["timeout"] = self.sandbox_timeout
        return kwargs

    def _create_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = self._connect_kwargs()
        template = self.template or self._default_template()
        if template is not None:
            kwargs["template"] = template
        if self.envs is not None:
            kwargs["envs"] = self.envs
        if self.metadata is not None:
            kwargs["metadata"] = self.metadata
        return kwargs

    def _acquire_sandbox(self) -> tuple[Any, bool]:
        """Return (sandbox, should_kill_after_use)."""
        sandbox_cls = self._import_sandbox_class()

        if self.sandbox_id:
            return (
                sandbox_cls.connect(self.sandbox_id, **self._connect_kwargs()),
                False,
            )

        if self.persistent:
            with self._lock:
                if self._persistent_sandbox is None:
                    self._persistent_sandbox = sandbox_cls.create(
                        **self._create_kwargs()
                    )
                    if not self._cleanup_registered:
                        atexit.register(self.close)
                        self._cleanup_registered = True
                return self._persistent_sandbox, False

        sandbox = sandbox_cls.create(**self._create_kwargs())
        return sandbox, True

    def _release_sandbox(self, sandbox: Any, should_kill: bool) -> None:
        if not should_kill:
            return
        try:
            sandbox.kill()
        except Exception:
            logger.debug(
                "Best-effort sandbox cleanup failed after ephemeral use; "
                "BlinkVM deletes it when sandbox_timeout expires.",
                exc_info=True,
            )

    def close(self) -> None:
        """Kill the cached persistent sandbox if one exists."""
        with self._lock:
            sandbox = self._persistent_sandbox
            self._persistent_sandbox = None
        if sandbox is None:
            return
        try:
            sandbox.kill()
        except Exception:
            logger.debug(
                "Best-effort persistent sandbox cleanup failed at close(); "
                "BlinkVM deletes it when sandbox_timeout expires.",
                exc_info=True,
            )
