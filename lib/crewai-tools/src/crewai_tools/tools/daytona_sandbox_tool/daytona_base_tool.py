from __future__ import annotations

import atexit
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
import contextvars
import functools
import logging
import math
import os
import threading
import time
from typing import TYPE_CHECKING, Any, ParamSpec, TypeVar
import uuid

from crewai.tools import BaseTool, EnvVar
from crewai.utilities.agent_utils import is_inside_event_loop
from pydantic import ConfigDict, Field, PrivateAttr, field_validator


if TYPE_CHECKING:
    from daytona import DaytonaV2Client
    from daytona.v2 import Sandbox


logger = logging.getLogger(__name__)

P = ParamSpec("P")
R = TypeVar("R")

# How long a command may run if the call sets no timeout. Daytona has no limit of
# its own, so a server started in the foreground would block the crew.
DEFAULT_COMMAND_TIMEOUT = 600

# Daytona deletes a sandbox a day after its start, and earlier after an hour
# without activity (a running command is activity). This also removes sandboxes
# the tool could not delete itself, for example because its process was killed.
_LIFETIME = {"timeout_seconds": 86_400, "on_timeout": "delete"}
_IDLE_TIMEOUT = {"idle_expiry_seconds": 3_600, "on_idle_timeout": "delete"}

# Daytona v2 runs only on Daytona Cloud, at the first URL. The second is the one of
# v0. Another URL is refused: the key of a self-hosted server must not go to Daytona
# Cloud, and a Daytona key must not go to another server.
_DAYTONA_V2_URL = "https://api.daytona.com"
_DAYTONA_CLOUD_URLS = (_DAYTONA_V2_URL, "https://app.daytona.io/api")

# Daytona v0 `create_params` that have another name in v2. The value of `snapshot`
# must be the name of a v2 image.
_RENAMED_CREATE_PARAMS = {"snapshot": "image", "env_vars": "env", "os_user": "user"}

# Daytona v0 `create_params` that v2 does not have, with what replaces them.
_REMOVED_CREATE_PARAMS = {
    "auto_archive_interval": "remove it: v2 does not archive sandboxes",
    "auto_delete_interval": "use 'lifecycle_policy'",
    "ephemeral": "use 'lifecycle_policy'",
    "network_allow_list": "use 'network_policy'",
    "network_block_all": "use 'network_policy'",
    "public": "remove it: v2 makes single ports public, not a sandbox",
}


def outside_event_loop(func: Callable[P, R]) -> Callable[P, R]:
    """Run `func` on a worker thread if the calling thread runs an event loop.

    The synchronous Daytona client refuses to work on such a thread, for example
    when a notebook or async code calls a tool directly.
    """

    @functools.wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        if not is_inside_event_loop():
            return func(*args, **kwargs)
        context = contextvars.copy_context()
        with ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(lambda: context.run(func, *args, **kwargs)).result()

    return wrapper


class DaytonaBaseTool(BaseTool):
    """Shared base for tools that act on a Daytona sandbox.

    Lifecycle modes:
      - persistent=False (default): create a fresh sandbox per `_run` call and
        delete it when the call returns. Safer and stateless — nothing leaks if
        the agent forgets cleanup.
      - persistent=True: lazily create a single sandbox on first use, cache it
        on the instance, and delete it when the program ends. Cheaper across
        many calls and lets files/state carry over.
      - sandbox_id=<existing>: attach to a sandbox the caller already owns.
        Never deleted by the tool.

    Daytona also deletes the sandboxes these tools create after an hour without
    activity, or a day after their start. Set `lifecycle_policy` in
    `create_params` to change that.
    """

    # Errors about `create_params` must not repeat the environment variables in it.
    model_config = ConfigDict(arbitrary_types_allowed=True, hide_input_in_errors=True)

    package_dependencies: list[str] = Field(default_factory=lambda: ["daytona"])

    api_key: str | None = Field(
        default_factory=lambda: os.getenv("DAYTONA_API_KEY"),
        description="Daytona API key. Falls back to DAYTONA_API_KEY env var.",
        json_schema_extra={"required": False},
    )
    api_url: str | None = Field(
        default_factory=lambda: os.getenv("DAYTONA_API_URL"),
        validate_default=True,
        description=(
            "Not supported: Daytona v2 runs only on Daytona Cloud. A URL of "
            "another server, also in DAYTONA_API_URL, is an error."
        ),
        json_schema_extra={"required": False},
    )
    target: str | None = Field(
        default_factory=lambda: os.getenv("DAYTONA_TARGET"),
        description=(
            "Daytona region to create sandboxes in, for example 'us' or 'eu'. "
            "Falls back to DAYTONA_TARGET env var."
        ),
        json_schema_extra={"required": False},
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
            "Attach to an existing sandbox by id or name instead of creating a "
            "new one. The tool will never delete a sandbox it did not create."
        ),
    )
    create_params: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Optional kwargs forwarded to the Daytona v2 create() call when "
            "creating a sandbox (e.g. image, env, labels, lifecycle_policy)."
        ),
    )
    sandbox_timeout: float = Field(
        default=60.0,
        gt=0,
        description=(
            "Timeout in seconds for sandbox create/delete operations. A create "
            "includes the wait for free capacity."
        ),
    )

    env_vars: list[EnvVar] = Field(
        default_factory=lambda: [
            EnvVar(
                name="DAYTONA_API_KEY",
                description="API key for Daytona sandbox service",
                required=False,
            ),
            EnvVar(
                name="DAYTONA_TARGET",
                description="Daytona target region (optional)",
                required=False,
            ),
        ]
    )

    _client: DaytonaV2Client | None = PrivateAttr(default=None)
    _persistent_sandbox: Sandbox | None = PrivateAttr(default=None)
    _lock: threading.Lock = PrivateAttr(default_factory=threading.Lock)
    _cleanup_registered: bool = PrivateAttr(default=False)

    @field_validator("api_url")
    @classmethod
    def _refuse_other_servers(cls, value: str | None) -> str | None:
        if value and value.rstrip("/") not in _DAYTONA_CLOUD_URLS:
            raise ValueError(
                "'api_url' (or DAYTONA_API_URL) names another server, but Daytona "
                "v2 runs only on Daytona Cloud. Remove it to use Daytona Cloud. "
                "For your own Daytona server, stay on a crewai-tools release that "
                "installs daytona 0.x."
            )
        return value

    @field_validator("create_params")
    @classmethod
    def _translate_v0_create_params(
        cls, value: dict[str, Any] | None
    ) -> dict[str, Any] | None:
        """Accept Daytona v0 names where v2 has the same setting."""
        if value is None:
            return None
        if removed := sorted(value.keys() & _REMOVED_CREATE_PARAMS):
            hints = "; ".join(f"'{k}': {_REMOVED_CREATE_PARAMS[k]}" for k in removed)
            raise ValueError(f"Daytona v2 does not have these settings. {hints}.")
        if value.get("language") not in (None, "python"):
            raise ValueError("'language' can only be 'python'.")

        params = {_RENAMED_CREATE_PARAMS.get(k, k): v for k, v in value.items()}
        params.pop("language", None)
        idle_minutes = params.pop("auto_stop_interval", None)
        if idle_minutes is not None:
            # A tool cannot use a stopped sandbox, so v2 deletes it instead.
            idle = {**_IDLE_TIMEOUT, "idle_expiry_seconds": idle_minutes * 60}
            params["lifecycle_policy"] = {
                **(idle if idle_minutes else {"idle_expiry_seconds": -1}),
                **(params.get("lifecycle_policy") or {}),
            }
        return params

    def _get_client(self) -> DaytonaV2Client:
        if self._client is None:
            try:
                from daytona import Daytona, DaytonaConfig
                import daytona.v2  # noqa: F401 - missing in daytona 0.x
            except ImportError as exc:
                raise ImportError(
                    "The Daytona sandbox tools require the 'daytona' package, "
                    "version 2.20 or later. Install it with: "
                    "uv add 'crewai-tools[daytona]'  (or) "
                    "pip install 'crewai-tools[daytona]'"
                ) from exc
            # The SDK takes the server from this variable, which a project's `.env`
            # can set, also after this tool was created.
            url = os.getenv("DAYTONA_V2_API_URL", "").strip().rstrip("/")
            if url not in ("", _DAYTONA_V2_URL):
                raise ValueError(
                    "DAYTONA_V2_API_URL names another server, but Daytona v2 runs "
                    "only on Daytona Cloud. Remove it to use Daytona Cloud."
                )
            self._client = Daytona(DaytonaConfig(api_key=self.api_key)).v2
        return self._client

    def _create_sandbox(self) -> Sandbox:
        """Create a sandbox and wait until it runs.

        Daytona queues a create while it has no free capacity. A sandbox that
        does not start in time is deleted, so it cannot start later, unused.
        """
        client = self._get_client()
        from daytona.v2 import SandboxTerminalStateError

        params = dict(self.create_params or {})
        image = params.pop("image", None)
        policy = params.pop("lifecycle_policy", None) or {}
        if "timeout_seconds" not in policy:
            policy = {**_LIFETIME, **policy}
        if "idle_expiry_seconds" not in policy:
            policy = {**_IDLE_TIMEOUT, **policy}

        budget = math.ceil(self.sandbox_timeout)
        deadline = time.monotonic() + budget
        options: dict[str, Any] = {
            "region": self.target,
            "wait_seconds": budget,
            "create_timeout_seconds": budget,
            # Without it, a second create with the same `name` returns the first
            # sandbox, and this tool would delete one that others still use.
            "idempotency_key": uuid.uuid4().hex,
            **params,
            "lifecycle_policy": policy,
        }
        try:
            sandbox = client.create(image, **options)
        except SandboxTerminalStateError as exc:
            self._delete_sandbox(exc.sandbox_id)
            raise
        try:
            # create() also returns when its wait ends before the sandbox runs.
            if sandbox.state != "started":
                sandbox.wait(timeout=max(1.0, deadline - time.monotonic()))
        except BaseException:
            self._delete_sandbox(sandbox.id)
            raise
        return sandbox

    def _delete_sandbox(self, sandbox_id: str) -> None:
        """Delete a sandbox this tool created, without raising."""
        try:
            self._get_client().delete(sandbox_id, timeout=self.sandbox_timeout)
        except Exception as exc:
            logger.warning(
                "Could not delete Daytona sandbox %s, so it runs until its idle "
                "or lifetime timeout: %s",
                sandbox_id,
                exc,
            )

    def _attach_sandbox(self, id_or_name: str) -> Sandbox:
        """Return the sandbox with this id, or the newest one with this name."""
        client = self._get_client()
        from daytona.v2 import NotFoundError

        try:
            sandbox = client.get(id_or_name)
        except NotFoundError as exc:
            named = client.find_by_name(id_or_name)
            if not named:
                raise ValueError(
                    f"Daytona v2 has no sandbox with the id or name {id_or_name!r}. "
                    "Sandboxes created on Daytona v0 are not available in v2."
                ) from exc
            sandbox = named[0]
        if sandbox.start_pending or sandbox.state in ("queued", "creating", "starting"):
            sandbox.wait(timeout=self.sandbox_timeout)
        return sandbox

    @staticmethod
    def _is_deleted(sandbox: Sandbox) -> bool:
        from daytona.v2 import NotFoundError

        try:
            sandbox.refresh_data()
        except NotFoundError:
            return True
        return sandbox.state in ("destroying", "destroyed", "error")

    def _acquire_sandbox(self) -> tuple[Sandbox, bool]:
        """Return (sandbox, should_delete_after_use)."""
        if self.sandbox_id:
            return self._attach_sandbox(self.sandbox_id), False

        if self.persistent:
            with self._lock:
                sandbox = self._persistent_sandbox
                if sandbox is not None and self._is_deleted(sandbox):
                    logger.warning(
                        "Persistent Daytona sandbox %s reached its idle or lifetime "
                        "timeout. Its files are gone; creating a new sandbox.",
                        sandbox.id,
                    )
                    sandbox = self._persistent_sandbox = None
                if sandbox is None:
                    self._register_exit_cleanup()
                    sandbox = self._persistent_sandbox = self._create_sandbox()
                return sandbox, False

        return self._create_sandbox(), True

    def _release_sandbox(self, sandbox: Sandbox, should_delete: bool) -> None:
        if should_delete:
            self._delete_sandbox(sandbox.id)

    def _run_process(
        self,
        command: str | None = None,
        *,
        argv: list[str] | None = None,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout: int | None = None,
    ) -> dict[str, Any]:
        """Run a shell command, or `argv` without a shell, in the sandbox."""
        sandbox, should_delete = self._acquire_sandbox()
        try:
            response = sandbox.process.run(
                command,
                argv=argv,
                cwd=cwd,
                env=env,
                execution_timeout=(
                    DEFAULT_COMMAND_TIMEOUT if timeout is None else timeout
                ),
            )
            return {
                "exit_code": response.exit_code,
                "result": response.output,
                "reason": response.reason,
            }
        finally:
            self._release_sandbox(sandbox, should_delete)

    def _register_exit_cleanup(self) -> None:
        """Delete the persistent sandbox when the program ends.

        `atexit` is too late: Python has stopped its thread pools by then, so the
        Daytona client refuses requests. The exit hooks of `threading` run earlier,
        the last one registered first, so this one runs before the hook that stops
        the pools, which `concurrent.futures` registers on import (see above).
        """
        if not self._cleanup_registered:
            register = getattr(threading, "_register_atexit", atexit.register)
            register(self._close_at_exit, os.getpid())
            self._cleanup_registered = True

    def _close_at_exit(self, owner_pid: int) -> None:
        # A forked child process inherits the hook, but does not own the sandbox.
        if os.getpid() == owner_pid:
            self.close()

    @outside_event_loop
    def close(self) -> None:
        """Delete the cached persistent sandbox if one exists."""
        with self._lock:
            sandbox = self._persistent_sandbox
            self._persistent_sandbox = None
        if sandbox is not None:
            self._delete_sandbox(sandbox.id)

    @property
    def active_sandbox_id(self) -> str | None:
        """The id of the sandbox this tool is currently bound to, if any.

        Returns:
          - the explicitly attached `sandbox_id`, if set at construction;
          - the id of the lazily-created persistent sandbox, once a call has
            triggered creation;
          - None for ephemeral mode (where no sandbox lives between calls).

        Use this to share one sandbox across multiple tool instances:

            exec_tool = DaytonaExecTool(persistent=True)
            exec_tool.run(command="pip install httpx")
            file_tool = DaytonaFileTool(sandbox_id=exec_tool.active_sandbox_id)
        """
        if self.sandbox_id:
            return self.sandbox_id
        with self._lock:
            sandbox = self._persistent_sandbox
        return sandbox.id if sandbox is not None else None
