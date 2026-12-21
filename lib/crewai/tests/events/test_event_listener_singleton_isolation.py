"""The repo conftest puts the module-level ``EventListener`` back after a test
that drops the singleton.

Without that, the next ``Crew()`` builds a second listener beside the
module-level one and telemetry tests that patch the module-level listener fail
intermittently. Restoring happens in a fixture's teardown, between two tests,
so the check runs two tests in order in a child pytest that loads the real
repo conftest.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[4]

TWO_TESTS = """
from crewai.events import event_listener as listener_module


def test_a_drops_the_singleton():
    listener_module.EventListener._instance = None


def test_b_gets_the_module_level_listener():
    assert listener_module.EventListener() is listener_module.event_listener
"""


def test_a_dropped_listener_singleton_is_restored_for_the_next_test(
    tmp_path: Path,
) -> None:
    (tmp_path / "test_two.py").write_text(TWO_TESTS)

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "conftest",
            "-p",
            "no:randomly",
            "-p",
            "no:cacheprovider",
            "-q",
            "test_two.py",
        ],
        cwd=tmp_path,
        env={"PYTHONPATH": str(REPO_ROOT), "HOME": str(tmp_path), "PATH": ""},
        capture_output=True,
        text=True,
        timeout=50,
    )

    assert (REPO_ROOT / "conftest.py").is_file()
    assert result.returncode == 0, result.stdout + result.stderr
    assert "2 passed" in result.stdout
