"""What a process was started with, whatever it has set in `os.environ` since."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from crewai_core import startup_env
import pytest


PROBE = """
import json, os
os.environ["ADDED"] = "later"
os.environ["CHANGED"] = "x"
del os.environ["REMOVED"]
from crewai_core.startup_env import startup_environment
print(json.dumps(startup_environment()))
"""


@pytest.mark.parametrize("arguments", [[], ["ADDED=argument", "", "two words"]])
def test_it_is_the_environment_from_before_the_program_changed_it(
    arguments: list[str],
) -> None:
    started_with = {
        **os.environ,
        "CHANGED": "a longer value = with é",
        "REMOVED": "still here",
        "EMPTY": "",
    }

    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", PROBE, *arguments],
        env=started_with,
        capture_output=True,
        text=True,
        check=True,
    )

    seen = json.loads(result.stdout)
    assert "ADDED" not in seen
    assert {name: seen.get(name) for name in ("CHANGED", "REMOVED", "EMPTY")} == {
        "CHANGED": "a longer value = with é",
        "REMOVED": "still here",
        "EMPTY": "",
    }


@pytest.mark.parametrize(
    "entries",
    [[], [b"", b""], [b"celery worker", b"title=x"]],
    ids=["none", "wiped", "title"],
)
def test_without_the_systems_copy_there_is_no_answer(
    monkeypatch: pytest.MonkeyPatch, entries: list[bytes]
) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(startup_env, "_proc_environment", lambda: entries)

    assert startup_env.startup_environment() is None


def test_on_windows_names_are_upper_case_as_in_os_environ(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setitem(
        sys.modules,
        "nt",
        SimpleNamespace(environ={"Path": "C:/bin", "UserProfile": "C:/me"}),
    )

    assert startup_env.startup_environment() == {
        "PATH": "C:/bin",
        "USERPROFILE": "C:/me",
    }


def test_an_unreadable_proc_file_counts_as_no_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse(self: Path) -> bytes:
        raise PermissionError(self)

    monkeypatch.setattr(Path, "read_bytes", refuse)

    assert startup_env._proc_environment() == []


def test_a_python_built_without_ctypes_still_imports_crewai_core() -> None:
    """Such builds exist: ctypes needs libffi when Python is compiled."""
    result = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-c",
            "import sys\n"
            "sys.modules['ctypes'] = None\n"
            "import crewai_core.plus_api\n"
            "print('imported')\n",
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert "imported" in result.stdout, result.stderr


def test_a_system_without_the_call_counts_as_no_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("ctypes.CDLL", lambda name: SimpleNamespace())

    assert startup_env._macos_environment() == []
