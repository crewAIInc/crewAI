"""Exercise cancellation with a real local stdio process, without a model call."""

import asyncio
import os
from pathlib import Path
import sys

from crewai.mcp.transports.stdio import StdioTransport
import mcp.client.stdio as sdk
import pytest


@pytest.mark.asyncio
@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process-existence probe")
async def test_task_cancel_waits_for_real_server_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    closing = tmp_path / "closing"
    release = tmp_path / "release"
    pid_path = tmp_path / "pid"
    finished = tmp_path / "finished"
    script = """
import os
from pathlib import Path
import sys
import time
import subprocess
root = Path(sys.argv[1])
(root / 'pid').write_text(str(os.getpid()))
child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])
(root / 'child_pid').write_text(str(child.pid))
try:
    sys.stdin.read()
    (root / 'closing').touch()
    while not (root / 'release').exists():
        time.sleep(0.01)
finally:
    child.terminate()
    child.wait(timeout=5)
(root / 'finished').touch()
"""
    # Hold the graceful-exit phase with a file barrier, not a race against a
    # short sleep. The SDK's real process wait and stream teardown still run.
    monkeypatch.setattr(sdk, "PROCESS_TERMINATION_TIMEOUT", 10)
    transport = StdioTransport(sys.executable, ["-u", "-c", script, str(tmp_path)])

    async def lifecycle() -> None:
        await transport.connect()
        await transport.disconnect()

    async def wait_for_closing() -> None:
        while not closing.exists():  # noqa: ASYNC110 - cross-process file barrier
            await asyncio.sleep(0.01)

    task = asyncio.create_task(lifecycle())
    try:
        await asyncio.wait_for(wait_for_closing(), timeout=5)
        pid = int(pid_path.read_text())
        child_pid = int((tmp_path / "child_pid").read_text())
        assert transport.connected
        task.cancel()
        # Cancellation must not kill the server before it can finish its
        # graceful shutdown (and reap any children it owns).
        await asyncio.sleep(0.1)
        os.kill(pid, 0)
        os.kill(child_pid, 0)
        assert not task.done()
        release.touch()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=5)
        assert finished.exists()
        assert not transport.connected
        for reaped_pid in (pid, child_pid):
            with pytest.raises(ProcessLookupError):
                os.kill(reaped_pid, 0)
    finally:
        # Even a failed assertion must allow the synthetic process to exit.
        release.touch()
        if not task.done():
            try:
                await asyncio.wait_for(task, timeout=5)
            except asyncio.CancelledError:
                pass
        await transport.disconnect()


@pytest.mark.asyncio
@pytest.mark.skipif(sys.platform == "win32", reason="POSIX termination signals")
async def test_task_cancel_waits_for_forced_server_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = """
import os
from pathlib import Path
import signal
import sys
import time
root = Path(sys.argv[1])
signal.alarm(30)
signal.signal(signal.SIGTERM, lambda *_: (root / 'terminated').touch())
(root / 'pid').write_text(str(os.getpid()))
sys.stdin.read()
(root / 'closing').touch()
while True:
    time.sleep(0.01)
"""
    # This server deliberately survives EOF and SIGTERM. Exercise the SDK's
    # real timeout/escalation path, without mocking its process or teardown.
    monkeypatch.setattr(sdk, "PROCESS_TERMINATION_TIMEOUT", 0.5)
    transport = StdioTransport(sys.executable, ["-u", "-c", script, str(tmp_path)])

    async def lifecycle() -> None:
        await transport.connect()
        await transport.disconnect()

    async def wait_for_marker(name: str) -> None:
        while not (tmp_path / name).exists():  # noqa: ASYNC110 - process barrier
            await asyncio.sleep(0.01)

    task = asyncio.create_task(lifecycle())
    try:
        await asyncio.wait_for(wait_for_marker("closing"), timeout=5)
        pid = int((tmp_path / "pid").read_text())
        task.cancel()
        await asyncio.wait_for(wait_for_marker("terminated"), timeout=5)
        # A second cancellation during SIGTERM's grace period must still wait
        # for SIGKILL and process reaping, rather than losing the exit stack.
        task.cancel()
        os.kill(pid, 0)
        assert not task.done()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=5)
        assert not transport.connected
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
    finally:
        if not task.done():
            try:
                await asyncio.wait_for(task, timeout=10)
            except asyncio.CancelledError:
                pass
        await transport.disconnect()
