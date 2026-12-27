"""Path-traversal-safe archive extraction shared by CrewAI packages."""

from __future__ import annotations

from pathlib import Path
import tarfile
import zipfile


def safe_extract_tar(tf: tarfile.TarFile, dest: Path) -> None:
    """Path-traversal-safe extraction for Python versions without tar filters.

    Only regular files and directories are extracted. Symlink and hardlink
    members are refused outright: they can redirect a later member's write
    outside ``dest`` in ways a per-member check cannot see (a member written
    through an earlier symlink, or a hardlink that ``tarfile`` re-creates as
    the dangling symlink it names). ``filter="data"`` handles links safely and
    is used whenever the running Python provides it.
    """
    dest_resolved = dest.resolve()
    for member in tf.getmembers():
        if member.issym() or member.islnk():
            raise ValueError(
                f"Blocked link member {member.name!r}: installing skills that "
                "contain links needs Python 3.10.12+, 3.11.4+, or 3.12+"
            )
        if not (member.isfile() or member.isdir()):
            raise ValueError(f"Blocked unsupported tar member: {member.name!r}")
        if not (dest / member.name).resolve().is_relative_to(dest_resolved):
            raise ValueError(f"Blocked path traversal attempt: {member.name!r}")
    tf.extractall(dest)  # noqa: S202 - every member checked above, and no links


def safe_extract_zip(zf: zipfile.ZipFile, dest: Path) -> None:
    """Path-traversal-safe ZIP extraction."""
    dest_resolved = dest.resolve()
    for member in zf.namelist():
        member_path = (dest / member).resolve()
        if not member_path.is_relative_to(dest_resolved):
            raise ValueError(f"Blocked path traversal attempt: {member!r}")
    zf.extractall(dest)  # noqa: S202
