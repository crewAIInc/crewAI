"""Path management utilities for CrewAI storage and configuration."""

from __future__ import annotations

import os
from pathlib import Path
import sys

import appdirs


def get_project_directory_name() -> str:
    """Return the current project directory name (or ``CREWAI_STORAGE_DIR``)."""
    return os.environ.get("CREWAI_STORAGE_DIR", Path.cwd().name)


def db_storage_dir() -> Path:
    """Return the folder ``db_storage_path`` uses, without creating it.

    For callers that only read existing storage, such as inspection commands,
    and must not leave a folder behind when nothing was ever stored.
    """
    return Path(appdirs.user_data_dir(get_project_directory_name(), "CrewAI"))


def db_storage_path() -> str:
    """Return the path for SQLite database / app-data storage.

    Creates the directory if it does not exist.
    """
    data_dir = db_storage_dir()
    data_dir.mkdir(parents=True, exist_ok=True)
    return str(data_dir)


def account_data_dir(*, require_account_home: bool = False) -> Path:
    """The folder ``db_storage_path`` keeps each project's folder in, found for
    this account: from its home in the account database (on Windows, the
    known-folder API), never from ``HOME`` or ``XDG_DATA_HOME``, which a
    project's ``.env`` can set. With ``require_account_home``, an account lookup
    failure raises ``OSError`` instead of falling back to ``Path.home()``.
    """
    if os.name == "nt":
        return Path(appdirs.user_data_dir()) / "CrewAI"
    if os.name == "posix":
        try:
            import pwd

            home = Path(pwd.getpwuid(os.getuid()).pw_dir)
        except (ImportError, KeyError, OSError) as exc:
            if require_account_home:
                raise OSError(
                    "cannot determine this account's home from the account database"
                ) from exc
            home = Path.home()
    else:
        home = Path.home()
    if sys.platform == "darwin":
        return home / "Library" / "Application Support"
    return home / ".local" / "share"  # XDG_DATA_HOME ignored on purpose
