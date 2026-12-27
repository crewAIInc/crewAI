"""Tests for crewai_core.security.safe_archive."""

from __future__ import annotations

import io
from pathlib import Path
import tarfile
import zipfile

from crewai_core.security.safe_archive import safe_extract_tar, safe_extract_zip
import pytest


def test_safe_extract_tar_extracts_regular_files_and_blocks_traversal(
    tmp_path: Path,
) -> None:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        info = tarfile.TarInfo("nested/hello.txt")
        data = b"hello"
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))
    buf.seek(0)

    dest = tmp_path / "ok"
    dest.mkdir()
    with tarfile.open(fileobj=buf, mode="r:gz") as tf:
        safe_extract_tar(tf, dest)
    assert (dest / "nested" / "hello.txt").read_bytes() == b"hello"

    bad_buf = io.BytesIO()
    with tarfile.open(fileobj=bad_buf, mode="w:gz") as tf:
        info = tarfile.TarInfo("../escape.txt")
        info.size = 1
        tf.addfile(info, io.BytesIO(b"x"))
    bad_buf.seek(0)

    bad_dest = tmp_path / "bad"
    bad_dest.mkdir()
    with (
        tarfile.open(fileobj=bad_buf, mode="r:gz") as tf,
        pytest.raises(ValueError, match="path traversal"),
    ):
        safe_extract_tar(tf, bad_dest)
    assert not (tmp_path / "escape.txt").exists()


def test_safe_extract_tar_blocks_symlinks(tmp_path: Path) -> None:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        link = tarfile.TarInfo("link")
        link.type = tarfile.SYMTYPE
        link.linkname = "../target"
        tf.addfile(link)
    buf.seek(0)

    dest = tmp_path / "sym"
    dest.mkdir()
    with (
        tarfile.open(fileobj=buf, mode="r:gz") as tf,
        pytest.raises(ValueError, match="Blocked link member"),
    ):
        safe_extract_tar(tf, dest)


def test_safe_extract_zip_extracts_safe_and_blocks_traversal(tmp_path: Path) -> None:
    ok_buf = io.BytesIO()
    with zipfile.ZipFile(ok_buf, "w") as zf:
        zf.writestr("sub/file.txt", "ok")
    ok_buf.seek(0)

    dest = tmp_path / "zip_ok"
    dest.mkdir()
    with zipfile.ZipFile(ok_buf, "r") as zf:
        safe_extract_zip(zf, dest)
    assert (dest / "sub" / "file.txt").read_text(encoding="utf-8") == "ok"

    bad_buf = io.BytesIO()
    with zipfile.ZipFile(bad_buf, "w") as zf:
        zf.writestr("../escape.txt", "nope")
    bad_buf.seek(0)

    bad_dest = tmp_path / "zip_bad"
    bad_dest.mkdir()
    with (
        zipfile.ZipFile(bad_buf, "r") as zf,
        pytest.raises(ValueError, match="path traversal"),
    ):
        safe_extract_zip(zf, bad_dest)
    assert not (tmp_path / "escape.txt").exists()
