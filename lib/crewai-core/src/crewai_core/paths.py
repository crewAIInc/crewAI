"""Path management utilities for CrewAI storage and configuration."""

from __future__ import annotations

import contextlib
import os
from pathlib import Path
import sys


def get_project_directory_name() -> str:
    """Return the current project directory name (or ``CREWAI_STORAGE_DIR``).

    A blank ``CREWAI_STORAGE_DIR`` (empty or whitespace-only, e.g. an
    unfilled ``.env`` entry) counts as unset: passing ``""`` to
    ``appdirs.user_data_dir`` collapses storage into the shared data root
    itself, so every project would share one folder (and one
    ``.crewai_user.json``), and ``"  "`` creates a folder literally named
    with spaces.
    """
    configured = os.environ.get("CREWAI_STORAGE_DIR", "").strip()
    return configured or Path.cwd().name or "crewai"


def user_data_dir(appname: str | None = None) -> str:
    """Return this user's application-data folder, or ``appname``'s inside it.

    The rules are appdirs 1.4.4's, which found these folders in earlier
    releases, so saved state stays where those releases put it. On Windows
    ``appname`` is placed under a ``CrewAI`` folder.
    """
    if sys.platform == "win32":
        path = os.path.normpath(_local_app_data())
        return os.path.join(path, "CrewAI", appname) if appname else path
    if sys.platform == "darwin":
        path = os.path.expanduser("~/Library/Application Support/")
    else:
        path = os.getenv("XDG_DATA_HOME", os.path.expanduser("~/.local/share"))
    return os.path.join(path, appname) if appname else path


def user_cache_dir(appname: str) -> str:
    """Return ``appname``'s cache folder for this user, by appdirs 1.4.4's rules."""
    if sys.platform == "win32":
        path = os.path.normpath(_local_app_data())
        return os.path.join(path, appname, appname, "Cache")
    if sys.platform == "darwin":
        path = os.path.expanduser("~/Library/Caches")
    else:
        path = os.getenv("XDG_CACHE_HOME", os.path.expanduser("~/.cache"))
    return os.path.join(path, appname)


def _local_app_data() -> str:
    # The known-folder API, as appdirs called it: no environment variable
    # (LOCALAPPDATA, or platformdirs' WIN_PD_OVERRIDE_*) can move the folder.
    if sys.platform != "win32":  # lets type checkers resolve ctypes.windll
        raise NotImplementedError
    import ctypes

    csidl_local_appdata = 28
    buf = ctypes.create_unicode_buffer(1024)
    hresult = ctypes.windll.shell32.SHGetFolderPathW(
        None, csidl_local_appdata, None, 0, buf
    )
    if hresult != 0 or not buf.value:
        # An empty path would resolve to the working directory, which a
        # project controls; appdirs returned it unchecked.
        raise OSError(
            "Windows could not give the local application-data folder "
            f"(SHGetFolderPathW HRESULT {hresult & 0xFFFFFFFF:#010x})"
        )
    if any(ord(c) > 255 for c in buf.value):
        short = ctypes.create_unicode_buffer(1024)
        if ctypes.windll.kernel32.GetShortPathNameW(buf.value, short, 1024):
            return short.value
    return buf.value


def db_storage_dir() -> Path:
    """Return the folder ``db_storage_path`` uses, without creating it.

    For callers that only read existing storage, such as inspection commands,
    and must not leave a folder behind when nothing was ever stored.
    """
    return Path(user_data_dir(get_project_directory_name()))


def db_storage_path() -> str:
    """Return the path for SQLite database / app-data storage.

    Creates the directory if it does not exist.
    """
    data_dir = db_storage_dir()
    data_dir.mkdir(parents=True, exist_ok=True)
    return str(data_dir)


def account_data_dir() -> Path:
    """The folder ``db_storage_path`` keeps each project's folder in, found for
    this account: from its home in the account database (on Windows, the
    known-folder API), never from ``HOME`` or ``XDG_DATA_HOME``, which a
    project's ``.env`` can set.
    """
    if os.name == "nt":
        return Path(user_data_dir()) / "CrewAI"
    home = Path.home()
    if os.name == "posix":
        with contextlib.suppress(ImportError, KeyError, OSError):
            import pwd

            home = Path(pwd.getpwuid(os.getuid()).pw_dir)
    if sys.platform == "darwin":
        return home / "Library" / "Application Support"
    return home / ".local" / "share"  # XDG_DATA_HOME ignored on purpose
