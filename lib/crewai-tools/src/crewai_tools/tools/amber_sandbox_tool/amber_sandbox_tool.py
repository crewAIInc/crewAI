"""Run code and work with files inside an Amber microVM."""

from __future__ import annotations

from contextlib import suppress
from importlib.resources import files
from io import BytesIO
from threading import Lock
from typing import TYPE_CHECKING, Literal, cast
from uuid import uuid4
from zipfile import ZipFile

from crewai.tools import BaseTool, EnvVar
from crewai.tools.base_tool import _never_cache_function
from crewai.types.callback import SerializableCallable
from pydantic import BaseModel, Field, PrivateAttr, SecretStr, model_validator


if TYPE_CHECKING:
    from types import TracebackType

    from amber_sdk import AmberClient, Sandbox


_Action = Literal["python", "shell", "read_file", "write_file"]

# The SDK holds a sandbox awake for a detached command. Persist the Python
# namespace on the guest disk and let each interpreter exit so Amber can pause.
_PYTHON_CELL = """\
from io import BytesIO
from pathlib import Path
import sys

directory = Path(sys.argv.pop(1))
sys.path.insert(0, str(directory / "cloudpickle.zip"))
import cloudpickle

state_path = directory / "state"
if state_path.exists():
    with state_path.open("rb") as state:
        namespace = cloudpickle.load(state)
else:
    namespace = {"__name__": "__main__"}
exec(compile(sys.stdin.read(), "<amber cell>", "exec"), namespace)
namespace.pop("__builtins__", None)
saved = BytesIO()
try:
    pickler = cloudpickle.CloudPickler(saved)
    # Functions defined in a cell must see globals assigned by later cells.
    pickler.globals_ref[id(namespace)] = namespace
    pickler.dump(namespace)
except Exception:
    sys.exit("Python state could not be saved. Remove any non-serializable globals and retry.")
pending = directory / "state.next"
pending.write_bytes(saved.getbuffer())
pending.replace(state_path)
"""


def _cloudpickle_archive() -> bytes:
    """Bundle the installed Python sources for a guest with egress disabled."""
    try:
        package = files("cloudpickle")
    except ModuleNotFoundError:
        raise ImportError(
            "Python state requires cloudpickle. Install it with "
            "uv add cloudpickle or pip install 'crewai-tools[amber]'."
        ) from None
    data = BytesIO()
    with ZipFile(data, "w") as archive:
        for source in package.iterdir():
            if source.name.endswith(".py"):
                archive.writestr(f"cloudpickle/{source.name}", source.read_bytes())
    return data.getvalue()


class AmberSandboxToolSchema(BaseModel):
    """Arguments for one operation on the persistent sandbox."""

    action: _Action = Field(description="The sandbox operation to perform.")
    code: str | None = Field(
        default=None, description="Python source for action='python'."
    )
    command: str | None = Field(
        default=None, description="Shell command for action='shell'."
    )
    path: str | None = Field(
        default=None, description="Absolute sandbox path for a file operation."
    )
    content: str | None = Field(
        default=None, description="UTF-8 text for action='write_file'."
    )

    @model_validator(mode="after")
    def validate_action(self) -> AmberSandboxToolSchema:
        """Require the fields used by the requested operation."""
        if self.action == "python" and not (self.code and self.code.strip()):
            raise ValueError("Provide code for action='python'.")
        if self.action == "shell" and not (self.command and self.command.strip()):
            raise ValueError("Provide command for action='shell'.")
        if self.action in ("read_file", "write_file") and (
            not self.path or not self.path.startswith("/") or "\x00" in self.path
        ):
            raise ValueError("File operations require an absolute sandbox path.")
        if self.action == "write_file" and self.content is None:
            raise ValueError("Provide content for action='write_file'.")
        return self


class AmberSandboxTool(BaseTool):
    """Reuse a single Amber sandbox for Python, shell, and file operations."""

    name: str = "Amber Sandbox"
    description: str = (
        "Run Python or shell commands, or read and write UTF-8 files, in an isolated "
        "Amber sandbox. Files and serializable Python variables persist across calls "
        "to this tool instance."
    )
    args_schema: type[BaseModel] = AmberSandboxToolSchema
    cache_function: SerializableCallable = Field(default=_never_cache_function)
    package_dependencies: list[str] = Field(
        default_factory=lambda: ["amber-sandbox", "cloudpickle"]
    )
    env_vars: list[EnvVar] = Field(
        default_factory=lambda: [
            EnvVar(
                name="AMBER_API_KEY",
                description="Amber API key for hosted tools. Local tools can use an existing Amber CLI login.",
                required=True,
            )
        ]
    )

    api_key: SecretStr | None = Field(
        default=None, exclude=True, repr=False, description="Optional Amber API key."
    )
    sandbox_id: str | None = Field(
        default=None,
        description="Attach to an existing sandbox without taking ownership.",
    )
    network: Literal["none", "public"] = Field(
        default="none", description="Outbound network access for a new sandbox."
    )
    size: Literal["mu", "s", "m", "l"] = Field(
        default="mu", description="Compute size for a new sandbox."
    )
    template: str | None = Field(
        default=None, description="Optional Amber template for a new sandbox."
    )
    ttl_seconds: int = Field(
        default=3600,
        strict=True,
        ge=1,
        le=604800,
        description="Lease in seconds for a new sandbox.",
    )
    timeout: float = Field(
        default=60.0,
        strict=True,
        gt=0,
        allow_inf_nan=False,
        description="Command timeout in seconds.",
    )

    _client: AmberClient | None = PrivateAttr(default=None)
    _sandbox: Sandbox | None = PrivateAttr(default=None)
    _owns_sandbox: bool = PrivateAttr(default=False)
    _state_dir: str | None = PrivateAttr(default=None)
    _python_ready: bool = PrivateAttr(default=False)
    _closed: bool = PrivateAttr(default=False)
    _lock: Lock = PrivateAttr(default_factory=Lock)

    def _get_sandbox(self, client_type: type[AmberClient]) -> Sandbox:
        if self._sandbox is None:
            if self._client is None:
                key = (
                    self.api_key.get_secret_value()
                    if self.api_key is not None
                    else None
                )
                self._client = client_type(api_key=key, browser_login=False)
            if self.sandbox_id is None:
                self._sandbox = self._client.create(
                    size=self.size,
                    network=self.network,
                    template=self.template,
                    ttl_seconds=self.ttl_seconds,
                )
                self._owns_sandbox = True
            else:
                self._sandbox = self._client.sandbox_handle(self.sandbox_id)
        return self._sandbox

    def _python_directory(self, sandbox: Sandbox, archive: bytes | None) -> str:
        if self._state_dir is None:
            # mkdir reserves a random guest directory and fails if it already exists.
            directory = f"/tmp/crewai-amber-{uuid4().hex}"  # noqa: S108
            sandbox.exec(
                ["mkdir", "-m", "700", directory],
                timeout=self.timeout,
                check=True,
            )
            self._state_dir = directory
        if archive is not None:
            sandbox.upload_bytes(
                f"{self._state_dir}/cloudpickle.zip", archive, mode=0o600
            )
            self._python_ready = True
        return self._state_dir

    def _run(
        self,
        action: _Action,
        code: str | None = None,
        command: str | None = None,
        path: str | None = None,
        content: str | None = None,
    ) -> dict[str, str | int | bool]:
        args = AmberSandboxToolSchema(
            action=action, code=code, command=command, path=path, content=content
        )
        with self._lock:
            if self._closed:
                raise RuntimeError("This Amber sandbox tool is closed.")
            try:
                from amber_sdk import (
                    AmberAuthError,
                    AmberClient,
                    AmberConfigError,
                    AmberError,
                )
            except ImportError:
                raise ImportError(
                    "AmberSandboxTool requires amber-sandbox. Install it with "
                    "uv add amber-sandbox or pip install 'crewai-tools[amber]'."
                ) from None
            archive = (
                _cloudpickle_archive()
                if args.action == "python" and not self._python_ready
                else None
            )
            try:
                sandbox = self._get_sandbox(AmberClient)
                if args.action == "python":
                    directory = self._python_directory(sandbox, archive)
                    result = sandbox.exec(
                        ["python3", "-c", _PYTHON_CELL, directory],
                        stdin=args.code,
                        timeout=self.timeout,
                    )
                elif args.action == "shell":
                    result = sandbox.exec(
                        ["sh", "-c", cast("str", args.command)], timeout=self.timeout
                    )
                elif args.action == "read_file":
                    data = sandbox.download_bytes(cast("str", args.path))
                    return {"content": data.decode("utf-8", errors="replace")}
                else:
                    copied = sandbox.upload_bytes(
                        cast("str", args.path),
                        cast("str", args.content).encode("utf-8"),
                    )
                    return {"bytes_written": copied.size}
                return {
                    "exit_code": result.returncode,
                    "stdout": result.stdout_text,
                    "stderr": result.stderr_text,
                    "timed_out": result.timed_out,
                }
            except AmberAuthError:
                raise RuntimeError(
                    "Amber authentication failed. Check AMBER_API_KEY or renew your login."
                ) from None
            except AmberConfigError:
                raise RuntimeError(
                    "Amber configuration is invalid. Check your credentials and sandbox ID."
                ) from None
            except AmberError:
                raise RuntimeError(
                    f"The Amber sandbox {args.action} operation failed."
                ) from None

    def close(self) -> None:
        """Clean up private state and delete the sandbox if this tool created it."""
        with self._lock:
            self._closed = True
            try:
                if self._sandbox is not None:
                    from amber_sdk import AmberNotFoundError

                    with suppress(AmberNotFoundError):
                        if self._owns_sandbox:
                            self._sandbox.delete()
                        elif self._state_dir is not None:
                            self._sandbox.exec(
                                ["rm", "-rf", self._state_dir],
                                timeout=self.timeout,
                                check=True,
                            )
                    self._sandbox = None
                if self._client is not None:
                    self._client.close()
                    self._client = None
            except Exception:
                raise RuntimeError(
                    "Amber cleanup could not be confirmed. Call close() again to retry."
                ) from None

    def __enter__(self) -> AmberSandboxTool:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()
