from __future__ import annotations

import atexit
from collections.abc import Callable, Sequence
import importlib
import logging
import os
import threading
import time
from typing import Any, ClassVar, TypeVar

from crewai.tools import BaseTool, EnvVar
from pydantic import ConfigDict, Field, PrivateAttr, SecretStr, model_validator


logger = logging.getLogger(__name__)

_T = TypeVar("_T")


class InstaboxBaseTool(BaseTool):
    """Shared base for tools that act on an InstaBox cloud sandbox.

    Lifecycle modes:
      - persistent=False (default): create a fresh sandbox per `_run` call and
        delete it when the call returns. Safer and stateless — nothing leaks if
        the agent forgets cleanup.
      - persistent=True: lazily create a single sandbox on first use, cache its
        ID on the instance, and register an atexit hook to delete it at process
        exit. Cheaper across many calls and lets files/state carry over.
      - sandbox_id=<existing>: attach to a sandbox the caller already owns (by
        ID or name). Never deleted by the tool.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    package_dependencies: list[str] = Field(default_factory=lambda: ["instabox-sdk"])

    api_key: SecretStr | None = Field(
        default_factory=lambda: (
            SecretStr(val) if (val := os.getenv("INSTABOX_API_KEY")) else None
        ),
        description="InstaBox API key. Falls back to INSTABOX_API_KEY env var.",
        json_schema_extra={"required": False},
        repr=False,
    )
    base_url: str | None = Field(
        default_factory=lambda: os.getenv("INSTABOX_API_URL"),
        description="InstaBox API base URL override. Falls back to INSTABOX_API_URL env var.",
        json_schema_extra={"required": False},
    )

    template: str | None = Field(
        default=None,
        description=(
            "Optional InstaBox template ID (for example 'agent-browser', "
            "'universal', or 'minimal'). Mutually exclusive with 'snapshot_id'."
        ),
    )
    snapshot_id: str | None = Field(
        default=None,
        description=(
            "Optional InstaBox snapshot ID to boot the sandbox from. "
            "Mutually exclusive with 'template'."
        ),
    )
    vcpus: int | None = Field(
        default=None,
        description="Optional vCPU count for newly created sandboxes.",
    )
    mem_mib: int | None = Field(
        default=None,
        description="Optional memory in MiB for newly created sandboxes.",
    )
    persistent_disk_gib: int | None = Field(
        default=None,
        description="Optional persistent disk size in GiB for newly created sandboxes.",
    )
    gpu: str | None = Field(
        default=None,
        description=(
            "Optional GPU specification for newly created sandboxes "
            "(for example 'l4' or 'h100:2')."
        ),
    )
    auto_suspend_after_seconds: int | None = Field(
        default=None,
        description=(
            "Optional idle auto-suspend timeout in seconds "
            "(pass 0 to disable auto-suspend where allowed by your plan)."
        ),
    )
    delete_after_seconds: int | None = Field(
        default=None,
        description=(
            "Optional TTL in seconds after which the sandbox is automatically deleted."
        ),
    )
    metadata: dict[str, str] | None = Field(
        default=None,
        description="Metadata key-value pairs to attach to newly created sandboxes.",
    )

    persistent: bool = Field(
        default=False,
        description=(
            "If True, reuse one sandbox across all calls to this tool instance "
            "and delete it at process exit. Default False creates and deletes a "
            "fresh sandbox per call."
        ),
    )
    sandbox_id: str | None = Field(
        default=None,
        description=(
            "Attach to an existing sandbox by ID or name instead of creating a "
            "new one. The tool will never delete a sandbox it did not create."
        ),
    )
    sandbox_timeout: float = Field(
        default=120.0,
        description=(
            "Timeout in seconds for sandbox create, ensure_running, and delete operations."
        ),
    )

    env_vars: list[EnvVar] = Field(
        default_factory=lambda: [
            EnvVar(
                name="INSTABOX_API_KEY",
                description="API key for InstaBox cloud sandbox service",
                required=True,
            ),
            EnvVar(
                name="INSTABOX_API_URL",
                description="InstaBox API base URL (optional)",
                required=False,
            ),
        ]
    )

    _client: Any | None = PrivateAttr(default=None)
    _persistent_sandbox_id: str | None = PrivateAttr(default=None)
    _resolved_sandbox_id: str | None = PrivateAttr(default=None)
    _lock: threading.Lock = PrivateAttr(default_factory=threading.Lock)
    _cleanup_registered: bool = PrivateAttr(default=False)

    _sdk_cache: ClassVar[dict[str, Any]] = {}
    _DEFAULT_EXEC_TIMEOUT: ClassVar[int] = 60
    _MIN_EXEC_TIMEOUT: ClassVar[int] = 1
    _MAX_EXEC_TIMEOUT: ClassVar[int] = 600

    @model_validator(mode="after")
    def _validate_sandbox_config(self) -> InstaboxBaseTool:
        if self.template is not None and self.snapshot_id is not None:
            raise ValueError(
                "Cannot specify both 'template' and 'snapshot_id'; "
                "provide one or the other."
            )
        return self

    @classmethod
    def _import_sdk(cls) -> dict[str, Any]:
        if cls._sdk_cache:
            return cls._sdk_cache
        try:
            instabox = importlib.import_module("instabox")
        except ImportError as exc:
            raise ImportError(
                "The 'instabox-sdk' package is required for InstaBox sandbox tools. "
                "Install it with: uv add 'crewai-tools[instabox]' "
                "(or pip install 'crewai-tools[instabox]' / "
                "uv add instabox-sdk / pip install instabox-sdk)"
            ) from exc
        cls._sdk_cache = {
            "Client": instabox.Client,
            "ConflictError": instabox.ConflictError,
            "InstaboxError": instabox.InstaboxError,
        }
        return cls._sdk_cache

    def _get_client(self) -> Any:
        with self._lock:
            if self._client is not None:
                return self._client
            sdk = self._import_sdk()
            kwargs: dict[str, Any] = {}
            if self.api_key is not None:
                kwargs["api_key"] = self.api_key.get_secret_value()
            if self.base_url:
                kwargs["base_url"] = self.base_url
            self._client = sdk["Client"](**kwargs)
            return self._client

    def _create_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "wait": False,
        }
        if self.template is not None:
            kwargs["template"] = self.template
        if self.snapshot_id is not None:
            kwargs["snapshot_id"] = self.snapshot_id
        if self.vcpus is not None:
            kwargs["vcpus"] = self.vcpus
        if self.mem_mib is not None:
            kwargs["mem_mib"] = self.mem_mib
        if self.persistent_disk_gib is not None:
            kwargs["persistent_disk_gib"] = self.persistent_disk_gib
        if self.gpu is not None:
            kwargs["gpu"] = self.gpu
        if self.auto_suspend_after_seconds is not None:
            kwargs["auto_suspend_after_seconds"] = self.auto_suspend_after_seconds
        if self.delete_after_seconds is not None:
            kwargs["delete_after_seconds"] = self.delete_after_seconds
        if self.metadata is not None:
            kwargs["metadata"] = dict(self.metadata)
        return kwargs

    def _create_and_wait_sandbox(self, client: Any) -> str:
        """Create a sandbox, wait until ready, and delete it if waiting fails."""
        machine = client.machines.create(**self._create_kwargs())
        machine_id = str(machine.id)
        try:
            started = time.monotonic()
            operation_id = getattr(machine, "operation_id", None)
            if operation_id:
                client.operations.wait(operation_id, timeout=self.sandbox_timeout)
            remaining = max(1.0, self.sandbox_timeout - (time.monotonic() - started))
            client.machines.wait_ready(machine_id, timeout=remaining)
            return machine_id
        except Exception:
            self._release_sandbox(client, machine_id, True)
            raise

    def _acquire_sandbox(self) -> tuple[Any, str, bool]:
        """Return (client, machine_id, should_delete_after_use)."""
        client = self._get_client()

        if self.sandbox_id:
            with self._lock:
                if self._resolved_sandbox_id is None:
                    if self.sandbox_id.startswith("m_"):
                        self._resolved_sandbox_id = self.sandbox_id
                    else:
                        machine = client.machines.get(self.sandbox_id)
                        self._resolved_sandbox_id = str(machine.id)
                return client, self._resolved_sandbox_id, False

        if self.persistent:
            with self._lock:
                if self._persistent_sandbox_id is None:
                    self._persistent_sandbox_id = self._create_and_wait_sandbox(client)
                    if not self._cleanup_registered:
                        atexit.register(self.close)
                        self._cleanup_registered = True
                return client, self._persistent_sandbox_id, False

        machine_id = self._create_and_wait_sandbox(client)
        return client, machine_id, True

    _DELETE_CONFLICT_BACKOFFS: ClassVar[tuple[float, ...]] = (0.5, 1.0, 2.0)

    def _try_delete_once(
        self, client: Any, machine_id: str, conflict_cls: Any
    ) -> tuple[bool, bool]:
        """Attempt one delete; return (succeeded, retryable_operation_conflict)."""
        try:
            client.machines.delete(
                machine_id,
                confirm=machine_id,
                wait=True,
                timeout=self.sandbox_timeout,
            )
            return True, False
        except Exception as exc:
            is_op_conflict = (
                isinstance(conflict_cls, type)
                and issubclass(conflict_cls, BaseException)
                and isinstance(exc, conflict_cls)
                and getattr(exc, "code", None) == "operation_conflict"
            )
            return False, is_op_conflict

    def _delete_machine(self, client: Any, machine_id: str, *, context: str) -> None:
        conflict_cls = self._import_sdk()["ConflictError"]
        delays: tuple[float, ...] = (*self._DELETE_CONFLICT_BACKOFFS, 0.0)
        for attempt, delay in enumerate(delays):
            ok, retryable = self._try_delete_once(client, machine_id, conflict_cls)
            if ok:
                return
            if retryable and attempt < len(self._DELETE_CONFLICT_BACKOFFS):
                time.sleep(delay)
                continue
            logger.warning(
                "Best-effort InstaBox sandbox cleanup failed (%s) for %s; "
                "the sandbox may need manual deletion.",
                context,
                machine_id,
            )
            return

    def _release_sandbox(
        self, client: Any, machine_id: str, should_delete: bool
    ) -> None:
        if not should_delete:
            return
        self._delete_machine(client, machine_id, context="ephemeral use")

    def close(self) -> None:
        """Delete the cached persistent sandbox (if any) and close the HTTP client."""
        with self._lock:
            machine_id = self._persistent_sandbox_id
            self._persistent_sandbox_id = None
            self._resolved_sandbox_id = None
            client = self._client
            self._client = None
        if client is None:
            return
        try:
            if machine_id is not None:
                self._delete_machine(client, machine_id, context="close()")
        finally:
            try:
                client.close()
            except Exception:
                logger.debug(
                    "Best-effort InstaBox client close failed at close().",
                    exc_info=True,
                )

    @property
    def active_sandbox_id(self) -> str | None:
        """The ID or name of the sandbox this tool is currently bound to, if any.

        Returns:
          - the explicitly attached `sandbox_id`, if set at construction;
          - the ID of the lazily-created persistent sandbox, once a call has
            triggered creation;
          - None for ephemeral mode (where no sandbox lives between calls).

        Use this to share one sandbox across multiple tool instances:

            exec_tool = InstaboxExecTool(persistent=True)
            exec_tool.run(command="pip install httpx")
            file_tool = InstaboxFileTool(sandbox_id=exec_tool.active_sandbox_id)
        """
        with self._lock:
            if self._resolved_sandbox_id:
                return self._resolved_sandbox_id
            if self.sandbox_id:
                return self.sandbox_id
            return self._persistent_sandbox_id

    @classmethod
    def _clamp_exec_timeout(cls, timeout: int | None) -> int:
        if timeout is None:
            return cls._DEFAULT_EXEC_TIMEOUT
        return max(cls._MIN_EXEC_TIMEOUT, min(cls._MAX_EXEC_TIMEOUT, int(timeout)))

    @staticmethod
    def _is_machine_not_running(exc: Exception, conflict_cls: Any) -> bool:
        return (
            isinstance(conflict_cls, type)
            and issubclass(conflict_cls, BaseException)
            and isinstance(exc, conflict_cls)
            and getattr(exc, "code", None) == "machine_not_running"
        )

    def _call_with_resume(
        self,
        client: Any,
        machine_id: str,
        fn: Callable[[], _T],
    ) -> _T:
        """Run `fn` against `machine_id`, waking a paused/stopped sandbox once."""
        conflict_cls = self._import_sdk()["ConflictError"]
        try:
            return fn()
        except Exception as exc:
            if not self._is_machine_not_running(exc, conflict_cls):
                raise
            client.machines.ensure_running(
                machine_id,
                timeout=self.sandbox_timeout,
            )
            return fn()

    def _exec_with_resume(
        self,
        client: Any,
        machine_id: str,
        command: str | Sequence[str],
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        stdin: str | bytes | None = None,
        timeout: int | None = None,
    ) -> Any:
        effective_timeout = self._clamp_exec_timeout(timeout)
        return self._call_with_resume(
            client,
            machine_id,
            lambda: client.machines.exec(
                machine_id,
                command,
                cwd=cwd,
                env=env,
                stdin=stdin,
                timeout=effective_timeout,
            ),
        )
