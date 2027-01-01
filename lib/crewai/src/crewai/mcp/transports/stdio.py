"""Stdio transport for MCP servers running as local processes."""

import asyncio
from collections.abc import Callable
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
from typing import IO, Any

from pydantic import ValidationError
from typing_extensions import Self

from crewai.mcp.exceptions import MCPConnectionError
from crewai.mcp.transports.base import BaseTransport, TransportType
from crewai.mcp.types import JSONRPCMessage


logger = logging.getLogger(__name__)

_env_filter_hook: Callable[[dict[str, str]], dict[str, str]] | None = None
"""Optional hook to post-process the environment passed to stdio MCP servers.

Extensions (e.g., enterprise policy) can set this to enforce org-wide rules such
as stripping credentials from `env` before the subprocess is spawned. The hook
receives the merged env (inherited defaults + user-supplied `env=`) and returns the
filtered env. Set to None to disable.
"""

# The only variables a server inherits. Everything else in the parent's
# environment (API keys, cloud credentials) stays out unless passed in `env=`.
_INHERITED_ENV_VARS = (
    (
        "APPDATA",
        "HOMEDRIVE",
        "HOMEPATH",
        "LOCALAPPDATA",
        "PATH",
        "PATHEXT",
        "PROCESSOR_ARCHITECTURE",
        "SYSTEMDRIVE",
        "SYSTEMROOT",
        "TEMP",
        "USERNAME",
        "USERPROFILE",
    )
    if sys.platform == "win32"
    else ("HOME", "LOGNAME", "PATH", "SHELL", "TERM", "USER")
)

SHUTDOWN_GRACE_SECONDS = 2.0


def _default_environment() -> dict[str, str]:
    return {
        name: value
        for name in _INHERITED_ENV_VARS
        # A value starting with "()" is an exported shell function, not data.
        if (value := os.environ.get(name)) is not None and not value.startswith("()")
    }


def _signal_process_tree(process: subprocess.Popen[bytes], force: bool) -> None:
    """Stop the server and whatever it started (``npx`` runs ``node`` as a child)."""
    if sys.platform == "win32":
        # taskkill is the stdlib-only way to reach a process's children.
        subprocess.run(  # noqa: S603 - fixed command, pid of our own child
            ["taskkill", "/T", "/F", "/PID", str(process.pid)],  # noqa: S607
            capture_output=True,
            check=False,
        )
        return
    try:
        os.killpg(process.pid, signal.SIGKILL if force else signal.SIGTERM)
    except ProcessLookupError:
        # Every process of the group has already exited.
        return


def _batch_command_line(command: str, args: list[str]) -> str:
    """Quote a batch file's arguments for ``cmd.exe``, which runs it.

    ``subprocess`` quotes only arguments with spaces, so ``cmd.exe`` would end
    the command at the ``&`` of a URL and expand ``%NAME%``.
    """
    quoted = [f'"{command}"']
    for arg in args:
        # The server's own parser halves backslashes that precede a quote.
        arg = re.sub(r'(\\*)"', r'\1\1""', arg)
        arg = re.sub(r"(\\+)\Z", r"\1\1", arg)
        # `%cd:~,%` expands to nothing, so the `%` before it stays literal.
        quoted.append('"' + arg.replace("%", "%%cd:~,%") + '"')
    return " ".join(quoted)


def _start_process(
    command: str, args: list[str], env: dict[str, str]
) -> subprocess.Popen[bytes]:
    creationflags = 0
    if sys.platform == "win32":
        # CreateProcess does not look up `npx.cmd` for `npx`.
        command = shutil.which(command, path=env.get("PATH")) or command
        creationflags = subprocess.CREATE_NO_WINDOW
    command_line: list[str] | str = [command, *args]
    if sys.platform == "win32" and command.lower().endswith((".cmd", ".bat")):
        command_line = _batch_command_line(command, args)
    # The command is the server the application configured, not model input.
    return subprocess.Popen(  # noqa: S603
        command_line,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        env=env,
        # Its own process group, so shutdown can reach its children.
        start_new_session=sys.platform != "win32",
        creationflags=creationflags,
    )


def _read_stdout(
    stdout: IO[bytes],
    loop: asyncio.AbstractEventLoop,
    deliver: Callable[[JSONRPCMessage | Exception], None],
) -> None:
    """Hand each JSON-RPC line the server prints to the event loop (reader thread)."""
    try:
        for line in stdout:
            if not line.strip():
                continue
            try:
                message = JSONRPCMessage.model_validate_json(line)
            except ValidationError:
                # Servers print banners and logs here; only JSON-RPC counts.
                logger.debug("Skipping a non-protocol line from the MCP server")
                continue
            loop.call_soon_threadsafe(deliver, message)
        loop.call_soon_threadsafe(
            deliver, MCPConnectionError("The MCP server process closed its output.")
        )
    except RuntimeError:
        # The event loop closed without disconnect(); nobody is listening.
        return


def _write(stdin: IO[bytes], data: bytes) -> None:
    stdin.write(data)
    stdin.flush()


def _close_stdin(stdin: IO[bytes]) -> None:
    try:
        stdin.close()
    except OSError:
        # Bytes still buffered for a server that has already gone.
        logger.debug("The MCP server exited before reading all of its input")


def _shutdown(
    process: subprocess.Popen[bytes], stdin: IO[bytes], reader: threading.Thread
) -> None:
    """Close the server's input, then escalate until it has exited (blocking)."""
    # On its own thread: closing waits for a write still in flight, and that
    # write only ends once a server that stopped reading has been killed.
    closing = threading.Thread(target=_close_stdin, args=(stdin,), daemon=True)
    closing.start()
    for force in (False, True):
        try:
            process.wait(SHUTDOWN_GRACE_SECONDS)
            break
        except subprocess.TimeoutExpired:
            _signal_process_tree(process, force)
    process.wait()
    closing.join(SHUTDOWN_GRACE_SECONDS)
    reader.join(SHUTDOWN_GRACE_SECONDS)
    if not reader.is_alive() and process.stdout is not None:
        # Closing under a reader still blocked in a read would wait on it.
        process.stdout.close()


class StdioTransport(BaseTransport):
    """Stdio transport for connecting to local MCP servers.

    This transport connects to MCP servers running as local processes,
    communicating via standard input/output streams. Supports Python,
    Node.js, and other command-line servers.

    Example:
        ```python
        transport = StdioTransport(
            command="python",
            args=["path/to/server.py"],
            env={"API_KEY": "..."}
        )
        async with transport:
            # Use transport...
        ```
    """

    def __init__(
        self,
        command: str,
        args: list[str] | None = None,
        env: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize stdio transport.

        Args:
            command: Command to execute (e.g., "python", "node", "npx").
            args: Command arguments (e.g., ["server.py"] or ["-y", "@mcp/server"]).
            env: Environment variables to pass to the process.
            **kwargs: Additional transport options.
        """
        super().__init__(**kwargs)
        self.command = command
        self.args = args or []
        self.env = env or {}
        self._process: subprocess.Popen[bytes] | None = None
        self._stdin: IO[bytes]
        self._writing: asyncio.Lock
        self._reader: threading.Thread | None = None

    @property
    def transport_type(self) -> TransportType:
        """Return the transport type."""
        return TransportType.STDIO

    async def connect(self) -> Self:
        """Start the MCP server process and establish connection.

        Returns:
            Self for method chaining.

        Raises:
            ConnectionError: If process fails to start.
        """
        if self._connected:
            return self

        process_env = _default_environment()
        process_env.update(self.env)
        if _env_filter_hook is not None:
            process_env = _env_filter_hook(process_env)

        try:
            process = await asyncio.get_running_loop().run_in_executor(
                None, _start_process, self.command, self.args, process_env
            )
        except OSError as e:
            raise ConnectionError(f"Failed to start MCP server process: {e}") from e
        if process.stdin is None or process.stdout is None:
            raise RuntimeError("subprocess.Popen returned no pipes for PIPE arguments")

        # The reader is bound to this connection's queue, so a process that
        # outlives disconnect() cannot report into a later connection.
        incoming = self._open()
        self._process = process
        self._stdin = process.stdin
        self._writing = asyncio.Lock()
        self._reader = threading.Thread(
            target=_read_stdout,
            args=(process.stdout, asyncio.get_running_loop(), incoming.put_nowait),
            daemon=True,
        )
        self._reader.start()
        return self

    async def send(self, message: JSONRPCMessage) -> None:
        """Write a message to the server's standard input, as one JSON line.

        Args:
            message: The message to send.

        Raises:
            OSError: If the server process no longer reads its input.
            RuntimeError: If the transport is not connected.
        """
        if self._process is None:
            raise RuntimeError("Transport not connected. Call connect() first.")
        # json.dumps escapes every non-ASCII character and newline, so the
        # message is one line whatever text it carries.
        data = json.dumps(message.to_wire()).encode() + b"\n"
        # One message at a time: two threads writing the pipe could interleave.
        async with self._writing:
            await asyncio.get_running_loop().run_in_executor(
                None, _write, self._stdin, data
            )

    async def disconnect(self) -> None:
        """Terminate the MCP server process and close connection."""
        process, self._process = self._process, None
        reader, self._reader = self._reader, None
        if process is None or reader is None:
            return
        self._close()
        await asyncio.get_running_loop().run_in_executor(
            None, _shutdown, process, self._stdin, reader
        )
