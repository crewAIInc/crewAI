"""Path management utilities for CrewAI storage and configuration."""

from __future__ import annotations

import contextlib
import os
from pathlib import Path
import sys

import appdirs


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


def account_data_dir() -> Path:
    """The folder ``db_storage_path`` keeps each project's folder in, found for
    this account: from its home in the account database (on Windows, the
    known-folder API), never from ``HOME`` or ``XDG_DATA_HOME``, which a
    project's ``.env`` can set.
    """
    if os.name == "nt":
        return Path(appdirs.user_data_dir()) / "CrewAI"
    home = Path.home()
    if os.name == "posix":
        with contextlib.suppress(ImportError, KeyError, OSError):
            import pwd

            home = Path(pwd.getpwuid(os.getuid()).pw_dir)
    if sys.platform == "darwin":
        return home / "Library" / "Application Support"
    return home / ".local" / "share"  # XDG_DATA_HOME ignored on purpose
