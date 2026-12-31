"""Regression coverage for signal delivery during an executor submission."""

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import textwrap

import pytest


@pytest.mark.skipif(
    os.name != "posix" or sys.implementation.name != "cpython",
    reason="Exercises a real POSIX signal and CPython executor shutdown lock",
)
@pytest.mark.parametrize("signal_name", ["SIGTERM", "SIGHUP"])
def test_signal_checkpoint_does_not_reenter_executor_lock(
    tmp_path: Path, signal_name: str
) -> None:
    script = textwrap.dedent(
        """
        import asyncio
        from concurrent.futures.thread import _global_shutdown_lock
        import os
        from pathlib import Path
        import signal
        import sys
        import threading

        from crewai import Flow
        from crewai.flow.flow import start
        from crewai.state.checkpoint_config import CheckpointConfig

        location = Path(sys.argv[1])
        signum = getattr(signal, sys.argv[2])

        def original_handler(received, frame):
            assert threading.current_thread() is threading.main_thread()
            assert received == signum
            assert list(location.rglob("*.json")), "checkpoint missing before chaining"
            (location.parent / "chained").write_text(str(received))
            if received == signal.SIGTERM:
                raise SystemExit(128 + received)

        signal.signal(signum, original_handler)

        class SignalFlow(Flow):
            @start()
            async def step(self):
                # Hold the same non-reentrant lock acquired by executor.submit().
                # Deliver the real signal while the main thread owns it.
                with _global_shutdown_lock:
                    os.kill(os.getpid(), signum)
                await asyncio.sleep(0)

        SignalFlow(checkpoint=CheckpointConfig(
            location=str(location), on_events=[sys.argv[2]],
        )).kickoff()
        """
    )
    home = tmp_path / "home"
    home.mkdir()
    location = tmp_path / "checkpoints"
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", script, str(location), signal_name],
        cwd=tmp_path,
        env={
            "HOME": str(home),
            "PATH": os.environ.get("PATH", ""),
            "CREWAI_DISABLE_TELEMETRY": "true",
            "CREWAI_TRACING_ENABLED": "false",
        },
        capture_output=True,
        text=True,
        timeout=15,
    )
    signum = getattr(signal, signal_name)
    expected_exit = 128 + signum if signal_name == "SIGTERM" else 0
    assert result.returncode == expected_exit, result.stdout + result.stderr
    assert (tmp_path / "chained").read_text() == str(signum)
    saved = list(location.rglob("*.json"))
    assert len(saved) == 1
    assert json.loads(saved[0].read_text())["trigger"] == signal_name
