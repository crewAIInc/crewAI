"""The environment this process was started with.

`os.environ` also holds what the program has set since, such as a project's `.env`
loaded with `load_dotenv()`. The operating system keeps the original.
"""

from __future__ import annotations

from itertools import takewhile
import os
from pathlib import Path
import sys


def startup_environment() -> dict[str, str] | None:
    """The variables this process was started with, whatever has been set since.

    None when the system's copy cannot be read. A program that renames its process
    (`setproctitle`, as Celery workers do) overwrites that copy, so one without PATH
    does not count.
    """
    if sys.platform == "win32":
        import nt

        # os.environ is a copy of this one, with its names in upper case.
        started_with = {name.upper(): value for name, value in nt.environ.items()}
    else:
        entries = (
            _macos_environment() if sys.platform == "darwin" else _proc_environment()
        )
        started_with = dict(
            os.fsdecode(entry).split("=", 1) for entry in entries if b"=" in entry
        )
    return started_with if "PATH" in started_with else None


def _proc_environment() -> list[bytes]:
    try:
        return Path("/proc/self/environ").read_bytes().split(b"\0")
    except OSError:
        return []


def _macos_environment() -> list[bytes]:
    try:
        import ctypes  # a Python compiled without libffi has none

        sysctl = ctypes.CDLL(None).sysctl
    except (ImportError, OSError, AttributeError):
        return []
    name = (ctypes.c_int * 3)(1, 49, os.getpid())  # CTL_KERN, KERN_PROCARGS2
    size = ctypes.c_size_t()
    if sysctl(name, 3, None, ctypes.byref(size), None, 0) != 0:
        return []
    buffer = ctypes.create_string_buffer(size.value)
    if sysctl(name, 3, buffer, ctypes.byref(size), None, 0) != 0:
        return []
    # The argument count, the program's path, padding, the arguments, the variables,
    # and after an empty string what the kernel adds.
    raw = buffer.raw[: size.value]
    count = int.from_bytes(raw[:4], sys.byteorder)
    entries = raw[4:].partition(b"\0")[2].lstrip(b"\0").split(b"\0")
    return list(takewhile(bool, entries[count:]))
